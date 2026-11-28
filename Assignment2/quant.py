"""Own quantization implementation (no compression library used).

Weights : BN folding -> per-output-channel asymmetric uniform quantization with MSE-optimal
          clipping search -> codes stored BIT-PACKED in a uint8 buffer (true b bits/weight in RAM).
Activ.  : per-tensor asymmetric uniform quantization of every layer input; ranges calibrated
          with percentile clipping + EMA. Simulated (fake-quant) at inference; the byte cost
          is computed analytically from the recorded tensor sizes.
Optional: QAT fine-tuning with straight-through estimator (STE).
"""
import torch, torch.nn as nn, torch.nn.functional as F

CLIP_RATIOS = [1.0, 0.99, 0.97, 0.95, 0.92, 0.9, 0.85, 0.8, 0.7]


# ------------------------------------------------------------------ bit packing
def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """codes: flat uint8 tensor with values < 2**bits -> packed uint8 tensor (ceil(n*bits/8) bytes)."""
    sh = torch.arange(bits - 1, -1, -1, device=codes.device)
    b = ((codes.long()[:, None] >> sh) & 1).flatten().to(torch.uint8)
    b = F.pad(b, (0, (-b.numel()) % 8)).view(-1, 8)
    w = (2 ** torch.arange(7, -1, -1, device=codes.device)).to(torch.uint8)
    return (b * w).sum(1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, n: int, bits: int) -> torch.Tensor:
    sh = torch.arange(7, -1, -1, device=packed.device)
    b = ((packed.long()[:, None] >> sh) & 1).flatten()[: n * bits].view(n, bits)
    w = 2 ** torch.arange(bits - 1, -1, -1, device=packed.device)
    return (b * w).sum(1)


# ------------------------------------------------------------------ weight quantizer
def _bf16(t):  # scale / offset are stored in bfloat16 (2 bytes); round before use so the grid matches
    return t.to(torch.bfloat16).float()


@torch.no_grad()
def quantize_weight(w: torch.Tensor, bits: int, clip_search: bool = True):
    """Per-output-channel asymmetric quantization. Returns codes(uint8,[C,K]), scale[C,1], lo[C,1], deq(w-shaped)."""
    W = w.detach().reshape(w.shape[0], -1).float()
    levels = 2 ** bits - 1
    lo0, hi0 = W.min(1, keepdim=True).values, W.max(1, keepdim=True).values
    best_err = torch.full_like(lo0, float("inf"))
    best = None
    for r in (CLIP_RATIOS if clip_search else [1.0]):
        lo = _bf16(lo0 * r); hi = hi0 * r
        scale = _bf16(((hi - lo) / levels).clamp_min(1e-8))
        q = torch.round((W - lo) / scale).clamp(0, levels)
        deq = q * scale + lo
        err = ((deq - W) ** 2).sum(1, keepdim=True)
        if best is None:
            best = [q, scale, lo, deq]; best_err = err
        else:
            m = err < best_err
            best = [torch.where(m, new, old) for new, old in zip((q, scale, lo, deq), best)]
            best_err = torch.where(m, err, best_err)
    q, scale, lo, deq = best
    return q.to(torch.uint8), scale, lo, deq.view_as(w)


# ------------------------------------------------------------------ activation quantizer
class ActQuant(nn.Module):
    def __init__(self, bits=8, pct=0.9999, momentum=0.9):
        super().__init__()
        self.bits, self.pct, self.mom = bits, pct, momentum
        self.register_buffer("lo", torch.zeros(()))
        self.register_buffer("hi", torch.ones(()))
        self.observed = False
        self.calibrating = False
        self.record = None  # list -> appends per-sample element count

    @torch.no_grad()
    def _observe(self, x):
        flat = x.detach().flatten().float()
        if flat.numel() > 200_000:
            flat = flat[torch.randint(0, flat.numel(), (200_000,), device=flat.device)]
        lo_b, hi_b = torch.quantile(flat, torch.tensor([1 - self.pct, self.pct], device=flat.device))
        if not self.observed:
            self.lo.copy_(lo_b); self.hi.copy_(hi_b); self.observed = True
        else:
            self.lo.mul_(self.mom).add_((1 - self.mom) * lo_b)
            self.hi.mul_(self.mom).add_((1 - self.mom) * hi_b)

    def forward(self, x):
        if self.record is not None:
            self.record.append(x[0].numel())
        if self.bits >= 32:
            return x
        if self.calibrating:
            self._observe(x); return x          # observe fp range, pass fp through
        if self.training:
            self._observe(x)                    # QAT: keep EMA ranges fresh
        levels = 2 ** self.bits - 1
        scale = ((self.hi - self.lo) / levels).clamp_min(1e-8)
        xc = torch.minimum(torch.maximum(x, self.lo), self.hi)
        q = torch.round((xc - self.lo) / scale) * scale + self.lo
        return xc + (q - xc).detach()           # STE


# ------------------------------------------------------------------ quantized layer
class QLayer(nn.Module):
    """Wraps a Conv2d/Linear. mode: 'qat' (fp master weight, fake-quant w/ STE) or 'packed' (bit-packed storage)."""
    def __init__(self, layer, w_bits, a_bits, clip_search=True, act_pct=0.9999):
        super().__init__()
        self.is_conv = isinstance(layer, nn.Conv2d)
        if self.is_conv:
            self.cfg = dict(stride=layer.stride, padding=layer.padding,
                            dilation=layer.dilation, groups=layer.groups)
        self.weight = nn.Parameter(layer.weight.data.clone())
        self.bias = nn.Parameter(layer.bias.data.clone()) if layer.bias is not None else None
        self.w_bits, self.clip_search = w_bits, clip_search
        self.shape = tuple(layer.weight.shape)
        self.aq = ActQuant(a_bits, act_pct)
        self.mode = "qat"

    def get_weight(self):
        if self.mode == "qat":
            if self.w_bits >= 32: return self.weight
            deq = quantize_weight(self.weight, self.w_bits, self.clip_search)[3]
            return self.weight + (deq - self.weight).detach()   # STE
        n = 1
        for s in self.shape: n *= s
        q = unpack_bits(self.packed, n, self.w_bits).view(self.shape[0], -1).float()
        return (q * self.scale.float() + self.lo.float()).view(self.shape)

    def forward(self, x):
        x = self.aq(x)
        w = self.get_weight()
        b = self.bias if self.mode == "qat" else (self.bias_h.float() if self.bias_h is not None else None)
        return F.conv2d(x, w, b, **self.cfg) if self.is_conv else F.linear(x, w, b)

    @torch.no_grad()
    def pack(self):
        codes, scale, lo, _ = quantize_weight(self.weight, self.w_bits, self.clip_search)
        self.register_buffer("packed", pack_bits(codes.flatten(), self.w_bits))
        self.register_buffer("scale", scale.to(torch.bfloat16))
        self.register_buffer("lo", lo.to(torch.bfloat16))
        self.register_buffer("bias_h", None if self.bias is None else self.bias.data.half())
        del self.weight; del self.bias
        self.weight = None; self.bias = None
        self.mode = "packed"


# ------------------------------------------------------------------ model surgery
@torch.no_grad()
def fold_bn(model: nn.Module):
    """Fold every (Conv2d, BatchNorm2d) pair inside nn.Sequential into the conv; BN -> Identity."""
    for m in model.modules():
        if not isinstance(m, nn.Sequential): continue
        names = list(m._modules.keys())
        for i in range(len(names) - 1):
            c, bn = m._modules[names[i]], m._modules[names[i + 1]]
            if isinstance(c, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                c.weight.data *= s.view(-1, 1, 1, 1)
                b0 = c.bias.data if c.bias is not None else torch.zeros_like(bn.running_mean)
                c.bias = nn.Parameter((b0 - bn.running_mean) * s + bn.bias)
                m._modules[names[i + 1]] = nn.Identity()
    return model


def quantize_model(model, w_bits=4, a_bits=8, dw_bits=None, edge_bits=8, clip_search=True, act_pct=0.9999):
    """Replace all Conv2d/Linear by QLayer. Policy: first conv + classifier use `edge_bits` (weights) and
    8-bit activations; depthwise convs use `dw_bits` (default = w_bits); everything else `w_bits`."""
    dw_bits = w_bits if dw_bits is None else dw_bits
    leaves = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    first, last = leaves[0][0], leaves[-1][0]
    for name, m in leaves:
        if name in (first, last):
            wb, ab = edge_bits, 8
        elif isinstance(m, nn.Conv2d) and m.groups == m.in_channels and m.groups > 1:
            wb, ab = dw_bits, a_bits
        else:
            wb, ab = w_bits, a_bits
        parent = model
        *path, leaf = name.split(".")
        for p in path: parent = getattr(parent, p)
        setattr(parent, leaf, QLayer(m, wb, ab, clip_search, act_pct))
    return model


def qlayers(model):
    return [m for m in model.modules() if isinstance(m, QLayer)]


@torch.no_grad()
def calibrate(model, loader, device, batches=20):
    model.eval()
    aqs = [q.aq for q in qlayers(model)]
    for a in aqs: a.calibrating, a.observed = True, False
    for i, (x, _) in enumerate(loader):
        if i >= batches: break
        model(x.to(device))
    for a in aqs: a.calibrating = False


def pack_model(model):
    for q in qlayers(model): q.pack()
    return model


# ------------------------------------------------------------------ size / ratio accounting
@torch.no_grad()
def compression_report(model_q, fp_model, device):
    """Weight / activation / total compression, with ALL metadata counted.
    Baseline = original FP32 model (conv/linear/BN params + BN buffers)."""
    from common import model_bytes
    base_total = model_bytes(fp_model)
    base_w = sum(m.weight.numel() * 4 for m in fp_model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
    ql = qlayers(model_q)
    packed = sum(q.packed.numel() for q in ql)
    scale_lo = sum((q.scale.numel() + q.lo.numel()) * 2 for q in ql)
    bias = sum(q.bias_h.numel() * 2 for q in ql if q.bias_h is not None)
    aq_meta = sum(8 for _ in ql)  # lo, hi as 2 x fp32 per activation quantizer
    total = model_bytes(model_q)

    # activations: record per-sample element counts of every quantized layer input (batch size 1)
    recs = []
    for q in ql: q.aq.record = []
    model_q.eval(); model_q(torch.zeros(1, 3, 32, 32, device=device))
    numels = [q.aq.record[0] for q in ql]
    for q in ql: q.aq.record = None
    fp_act = sum(n * 4 for n in numels)
    q_act = sum(n * q.aq.bits / 8 for n, q in zip(numels, ql)) + aq_meta
    peak_fp = max(n * 4 for n in numels)
    peak_q = max(n * q.aq.bits / 8 for n, q in zip(numels, ql))
    return dict(
        fp32_model_mb=base_total / 2**20, compressed_model_mb=total / 2**20,
        model_compression_ratio=base_total / total,
        weight_compression_ratio=base_w / (packed + scale_lo),
        weight_compression_ratio_no_meta=base_w / packed,
        activation_compression_ratio=fp_act / q_act,
        activation_peak_ratio=peak_fp / peak_q,
        bytes_packed_weights=packed, bytes_scale_offset=scale_lo, bytes_bias=bias, bytes_act_meta=aq_meta,
        act_fp32_kb=fp_act / 1024, act_quant_kb=q_act / 1024,
    )
