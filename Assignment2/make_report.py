"""Builds report.pdf from baseline_results.json, baseline_curves.png and results.jsonl.
Put a screenshot of your W&B Parallel Coordinates panel at wandb_parallel.png before running."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

GITHUB = os.environ.get("GITHUB_URL", "TODO: paste your GitHub repo link here")
base = json.load(open("baseline_results.json"))
runs = [json.loads(l) for l in open("results.jsonl")]
S = getSampleStyleSheet(); N, H1, H2 = S["Normal"], S["Heading1"], S["Heading2"]
P = lambda t, s=N: Paragraph(t, s)

def tbl(rows, widths=None):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey), ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                           ("FONTSIZE", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t

def parallel_png(path="parallel_local.png"):
    keys = ["act_bits", "weight_bits", "model_compression_ratio", "compressed_model_mb", "quantized_acc"]
    import numpy as np
    d = np.array([[r[k] for k in keys] for r in runs], float)
    lo, hi = d.min(0), d.max(0); n = (d - lo) / np.where(hi - lo == 0, 1, hi - lo)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for row, r in zip(n, runs): ax.plot(range(len(keys)), row, marker="o", alpha=.7)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, fontsize=7); ax.set_yticks([])
    for i in range(len(keys)): ax.axvline(i, color="k", lw=.5)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return path

best_acc = max(runs, key=lambda r: r["quantized_acc"])
ok = [r for r in runs if r["quantized_acc"] >= base["final_test_acc"] - 1.0]
best = max(ok or runs, key=lambda r: r["model_compression_ratio"])  # best ratio within 1% of baseline accuracy

st = []
st += [P("CS6886W Assignment 2 - MobileNet-v2 on CIFAR-10: Training and Compression", S["Title"]),
       P(f"GitHub: {GITHUB}"), Spacer(1, 8)]
st += [P("Summary of required numbers", H1), tbl([
    ["Item", "Value"],
    ["Accuracy without compression (top-1)", f"{base['final_test_acc']:.2f}%"],
    ["Best compression config (acc within 1% of baseline)", f"W{best['weight_bits']} / A{best['act_bits']} / DW{best['dw_bits'] or best['weight_bits']} / QAT {best['qat_epochs']} ep"],
    ["  accuracy", f"{best['quantized_acc']:.2f}%"],
    ["  best model compression ratio (in-memory)", f"{best['model_compression_ratio']:.2f}x"],
    ["  best weight compression ratio (incl. metadata)", f"{best['weight_compression_ratio']:.2f}x"],
    ["  best activation compression ratio", f"{best['activation_compression_ratio']:.2f}x"],
    ["  final model size", f"{best['compressed_model_mb']:.3f} MB (FP32: {best['fp32_model_mb']:.3f} MB)"],
    ["  storage overheads (scale+offset / bias / act ranges)", f"{best['bytes_scale_offset']/1024:.1f} KB / {best['bytes_bias']/1024:.1f} KB / {best['bytes_act_meta']} B"],
], [9 * cm, 8 * cm])]

st += [PageBreak(), P("Question 1 - Baseline training", H1),
       P("(a) Data", H2),
       P("CIFAR-10, 50k train / 10k test. Train transforms: RandomCrop(32, padding=4), RandomHorizontalFlip, ToTensor, "
         "Normalize(mean=(0.4914,0.4822,0.4465), std=(0.2470,0.2435,0.2616)). Test: ToTensor + Normalize only."),
       P("(b) Model and training", H2),
       P(f"torchvision MobileNet-v2, width multiplier {base['args']['width_mult']}, dropout {base['args']['dropout']}, BatchNorm (default eps=1e-5, momentum=0.1), "
         "trained from scratch. For 32x32 inputs the stem stride and the first down-sampling block stride were changed from 2 to 1. "
         f"Optimizer SGD (momentum 0.9, Nesterov), peak LR {base['args']['lr']} with OneCycle schedule (15% warm-up, cosine decay), weight decay {base['args']['wd']} "
         f"(not applied to BN/bias), label smoothing {base['args']['label_smoothing']}, {base['args']['epochs']} epochs, batch size {base['args']['batch_size']}, "
         f"mixed precision, seed {base['args']['seed']}."),
       P("(c) Result", H2), P(f"Final-epoch test top-1 accuracy: <b>{base['final_test_acc']:.2f}%</b> (no checkpoint selection on the test set)."),
       Image("baseline_curves.png", 16 * cm, 6.4 * cm),
       P("Failure modes: TODO - write 2-3 sentences after inspecting your curves / confusion matrix "
         "(typical: cat/dog and truck/automobile confusions; small train-test gap indicates mild over-fitting; early-epoch loss spikes at the LR peak).")]

st += [PageBreak(), P("Question 2 - Compression method", H1),
       P("(a) Design", H2),
       P("<b>Weights.</b> BatchNorm is folded into the preceding convolution (removes all BN parameters/buffers). Each Conv/Linear weight tensor is then quantized "
         "<i>per output channel</i> with asymmetric uniform quantization to b bits: w ~ q*s + z, q in [0, 2^b-1]. Per-channel ranges matter for MobileNet because depthwise "
         "filters have widely different ranges. For each channel the clipping range is chosen from 9 shrink ratios (1.0 ... 0.7) by minimum MSE. "
         "Codes are <b>bit-packed</b> into a uint8 buffer (ceil(n*b/8) bytes), so the in-memory size really shrinks for any b (2,3,4,5,6,8), not just byte-aligned widths; "
         "weights are un-packed layer-by-layer at inference time."),
       P("<b>Activations.</b> Every layer input is quantized per-tensor, asymmetric, b_a bits. Ranges (lo, hi) are the 0.01/99.99 percentiles collected on 20 un-augmented training batches "
         "(EMA-averaged). Quantization is simulated (quantize-dequantize) during inference; the activation memory is computed analytically from the recorded tensor sizes (see Q4)."),
       P("<b>Optional QAT.</b> Short fine-tuning with straight-through estimators for weights and activations (SGD, lr 0.005, cosine) recovers accuracy at 2-4 bits."),
       P("(b) Where it is applied", H2),
       P("All 52 convolutions and the classifier Linear layer are quantized (pointwise, depthwise, expansion, projection). Exceptions / special policy: the first convolution and the "
         "classifier keep 8-bit weights and 8-bit input activations (tiny parameter count, high sensitivity); depthwise convs can use a separate bit-width (dw_bits). "
         "BN layers disappear (folded). ReLU6, dropout and residual additions are unchanged."),
       P("(c) Storage overheads (all counted in the sizes reported)", H2),
       P("Per output channel: scale (bfloat16, 2 B) + offset (bfloat16, 2 B). Bias after BN folding: fp16 (2 B per channel). Per activation quantizer: lo, hi as two fp32 (8 B). "
         "Bit-packing padding: at most 1 byte per tensor. Overhead is relatively larger for depthwise layers (4 B of metadata per 9 weights), which is why dw_bits is a separate knob.")]

st += [PageBreak(), P("Question 3 - Results of the sweep", H1),
       tbl([["W bits", "A bits", "DW bits", "QAT ep", "Acc %", "Model x", "Weights x", "Act x", "Size MB"]] +
           [[r["weight_bits"], r["act_bits"], r["dw_bits"] or r["weight_bits"], r["qat_epochs"], f"{r['quantized_acc']:.2f}",
             f"{r['model_compression_ratio']:.2f}", f"{r['weight_compression_ratio']:.2f}",
             f"{r['activation_compression_ratio']:.2f}", f"{r['compressed_model_mb']:.3f}"] for r in runs]),
       Spacer(1, 8), P("W&B Parallel Coordinates chart", H2)]
if os.path.exists("wandb_parallel.png"): st.append(Image("wandb_parallel.png", 16 * cm, 7 * cm, kind="proportional"))
else:
    st += [P("TODO: save a screenshot of your W&B panel as wandb_parallel.png and re-run make_report.py. Local fallback plot below."),
           Image(parallel_png(), 16 * cm, 7 * cm)]

st += [PageBreak(), P("Question 4 - Compression analysis (best configuration)", H1),
       tbl([["Quantity", "Value"],
            ["(a) Weight compression ratio (incl. scales/offsets)", f"{best['weight_compression_ratio']:.2f}x  (without metadata: {best['weight_compression_ratio_no_meta']:.2f}x)"],
            ["(b) Activation compression ratio", f"{best['activation_compression_ratio']:.2f}x   (peak-layer: {best['activation_peak_ratio']:.2f}x)"],
            ["(c) Total model compression ratio", f"{best['model_compression_ratio']:.2f}x"],
            ["(d) Final approximated model size", f"{best['compressed_model_mb']:.3f} MB  (baseline {best['fp32_model_mb']:.3f} MB)"]],
           [9 * cm, 8 * cm]),
       Spacer(1, 6),
       P(f"<b>How activations were measured:</b> a forward hook records the number of elements of the input tensor of every quantized layer for one sample (batch 1). "
         f"FP32 activation memory = 4 B x sum of elements = {best['act_fp32_kb']:.1f} KB; quantized = sum(elements x bits / 8) + 8 B/layer of range metadata = {best['act_quant_kb']:.1f} KB. "
         "The peak-layer ratio compares the largest single activation tensor. Weight ratio = FP32 conv/linear weight bytes / (packed codes + scale + offset bytes). "
         "Model ratio = FP32 model bytes (incl. BN) / bytes of all parameters and buffers of the compressed model (torch tensor nbytes, i.e. RAM, not disk)."),
       Spacer(1, 6), P("Question 5 - Reproducibility", H1),
       P(f"Repository: {GITHUB}. Exact commands, environment and seed (42) are in README.md.")]

SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm).build(st)
print("wrote report.pdf")
