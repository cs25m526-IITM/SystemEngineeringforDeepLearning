"""Q1: train the uncompressed MobileNet-v2 baseline on CIFAR-10."""
import argparse, json, time
import torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import set_seed, get_loaders, build_model, evaluate

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch_size", type=int, default=128)
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--width_mult", type=float, default=1.0)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--label_smoothing", type=float, default=0.1)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", default="baseline.pt")
a = p.parse_args()

set_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
train_l, test_l, _ = get_loaders(batch_size=a.batch_size)
model = build_model(a.width_mult, a.dropout).to(dev).to(memory_format=torch.channels_last)
crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
decay = [p_ for n, p_ in model.named_parameters() if p_.ndim > 1]
no_decay = [p_ for n, p_ in model.named_parameters() if p_.ndim <= 1]  # BN + bias: no WD
opt = torch.optim.SGD([{"params": decay, "weight_decay": a.wd},
                       {"params": no_decay, "weight_decay": 0}],
                      lr=a.lr, momentum=0.9, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(
    opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=len(train_l), pct_start=0.15)
scaler = torch.amp.GradScaler(enabled=dev == "cuda")

hist = {"train_loss": [], "train_acc": [], "test_acc": []}
best = 0.0
for ep in range(a.epochs):
    model.train(); t0 = time.time(); tl = tc = n = 0
    for x, y in train_l:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = model(x); loss = crit(out, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tl += loss.item() * y.numel(); tc += (out.argmax(1) == y).sum().item(); n += y.numel()
    acc = evaluate(model, test_l, dev)
    hist["train_loss"].append(tl / n); hist["train_acc"].append(100 * tc / n); hist["test_acc"].append(acc)
    if acc > best:
        best = acc; torch.save(model.state_dict(), a.out)
    print(f"ep {ep+1}/{a.epochs} loss {tl/n:.4f} train {100*tc/n:.2f} test {acc:.2f} ({time.time()-t0:.0f}s)")

# final-epoch weights are what we report (no test-set checkpoint selection)
torch.save(model.state_dict(), a.out)
res = {"final_test_acc": hist["test_acc"][-1], "best_epoch_test_acc": best, "args": vars(a), **hist}
json.dump(res, open("baseline_results.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(hist["train_loss"]); ax[0].set_title("Train loss"); ax[0].set_xlabel("epoch")
ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["test_acc"], label="test")
ax[1].set_title("Accuracy (%)"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig("baseline_curves.png", dpi=150)
print("Final test top-1:", hist["test_acc"][-1])
