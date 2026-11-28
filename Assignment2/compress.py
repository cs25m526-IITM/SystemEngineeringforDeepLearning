"""Q2/Q3/Q4: compress the trained MobileNet-v2 (weights + activations) and evaluate."""
import argparse, json, os, copy
import torch, torch.nn as nn
from common import set_seed, get_loaders, build_model, evaluate
import quant as Q


def run(cfg, loaders=None, use_wandb=True, fp_state="baseline.pt"):
    set_seed(cfg.get("seed", 42))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_l, test_l, cal_l = loaders or get_loaders(batch_size=128)
    fp = build_model().to(dev); fp.load_state_dict(torch.load(fp_state, map_location=dev)); fp.eval()
    fp_acc = evaluate(fp, test_l, dev)

    m = copy.deepcopy(fp)
    Q.fold_bn(m)
    Q.quantize_model(m, cfg["weight_bits"], cfg["act_bits"], cfg.get("dw_bits"),
                     cfg.get("edge_bits", 8), cfg.get("clip_search", True), cfg.get("act_pct", 0.9999))
    m.to(dev)
    Q.calibrate(m, cal_l, dev)

    ep = cfg.get("qat_epochs", 0)
    if ep > 0:  # short QAT fine-tune with STE
        opt = torch.optim.SGD(m.parameters(), lr=cfg.get("qat_lr", 0.005), momentum=0.9, weight_decay=0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep * len(train_l))
        crit = nn.CrossEntropyLoss()
        for e in range(ep):
            m.train()
            for x, y in train_l:
                x, y = x.to(dev), y.to(dev)
                loss = crit(m(x), y)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            print(f"  QAT epoch {e+1}/{ep} loss {loss.item():.3f}")
        Q.calibrate(m, cal_l, dev)  # re-estimate activation ranges on the final weights

    Q.pack_model(m)
    m.eval()
    acc = evaluate(m, test_l, dev)
    rep = Q.compression_report(m, fp, dev)
    res = dict(cfg, baseline_acc=fp_acc, quantized_acc=acc, **rep)
    print(json.dumps(res, indent=1))
    if use_wandb:
        import wandb
        wandb.init(project="cs6886w-a2-mobilenetv2", config=cfg, reinit=True)
        wandb.log({"weight_quant_bits": cfg["weight_bits"], "activation_quant_bits": cfg["act_bits"],
                   "compression_ratio": rep["model_compression_ratio"],
                   "model_size_mb": rep["compressed_model_mb"], "quantized_acc": acc,
                   **{k: v for k, v in rep.items()}})
        wandb.finish()
    with open("results.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weight_bits", type=int, default=4)
    p.add_argument("--act_bits", type=int, default=8)
    p.add_argument("--dw_bits", type=int, default=None, help="depthwise conv weight bits (default=weight_bits)")
    p.add_argument("--edge_bits", type=int, default=8, help="first conv / classifier weight bits")
    p.add_argument("--qat_epochs", type=int, default=0)
    p.add_argument("--qat_lr", type=float, default=0.005)
    p.add_argument("--no_clip_search", action="store_true")
    p.add_argument("--act_pct", type=float, default=0.9999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", default="baseline.pt")
    p.add_argument("--no_wandb", action="store_true")
    a = p.parse_args()
    cfg = dict(weight_bits=a.weight_bits, act_bits=a.act_bits, dw_bits=a.dw_bits, edge_bits=a.edge_bits,
               qat_epochs=a.qat_epochs, qat_lr=a.qat_lr, clip_search=not a.no_clip_search,
               act_pct=a.act_pct, seed=a.seed)
    run(cfg, use_wandb=not a.no_wandb, fp_state=a.ckpt)
