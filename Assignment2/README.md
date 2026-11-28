# CS6886W Assignment 2 - MobileNet-v2 on CIFAR-10 + custom compression

All compression code is written from scratch (`quant.py`); no compression library/API is used.
Only `torchvision.models.mobilenet_v2` is used as the network definition.

## Environment
Python 3.10+, `pip install -r requirements.txt` (torch>=2.3, torchvision>=0.18, wandb, matplotlib, reportlab).
Seed: 42 everywhere (`--seed`). Single GPU recommended (CPU works but is slow).

## Layout
| file | purpose |
|---|---|
| `common.py` | seeding, CIFAR-10 transforms/loaders, model builder, eval, in-memory size |
| `train.py` | Q1 baseline training -> `baseline.pt`, `baseline_results.json`, `baseline_curves.png` |
| `quant.py` | BN folding, per-channel weight quantizer, bit-packing, activation quantizer, QAT, size accounting |
| `compress.py` | Q2: one compression run (PTQ or PTQ+QAT), logs to W&B |
| `sweep.py` | Q3: 17 configs -> 17 W&B runs + `results.jsonl` |
| `make_report.py` | builds `report.pdf` from the results |

## Reproduce
```bash
pip install -r requirements.txt
wandb login                                   # once

python train.py --epochs 100 --seed 42        # Q1 baseline (~94-95% expected)
python compress.py --weight_bits 4 --act_bits 8   # single run (add --qat_epochs 5 for QAT)
python sweep.py                               # Q3/Q4 full sweep (>= 8 runs)
# W&B UI -> project cs6886w-a2-mobilenetv2 -> Add panel -> Parallel coordinates
#   columns: activation_quant_bits, weight_quant_bits, compression_ratio, model_size_mb, quantized_acc
# save a screenshot as wandb_parallel.png, then:
GITHUB_URL=https://github.com/<you>/<repo> python make_report.py   # -> report.pdf
```
Use `--no_wandb` on `compress.py` / `sweep.py` to run offline.

## How sizes are measured
Model size = bytes of every parameter + buffer tensor in the compressed `nn.Module` (RAM, not disk).
Weights are stored bit-packed; scales/offsets (bf16), biases (fp16) and activation ranges (2 x fp32) are all included.
Activation memory = sum over layer inputs of (elements x bits/8), measured with batch size 1.
