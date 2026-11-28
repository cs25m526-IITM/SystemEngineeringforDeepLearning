"""Q3: run >= 8 compression configs; each is one W&B run (use these for the Parallel Coordinates panel)."""
import argparse
from common import get_loaders
from compress import run

CONFIGS = [  # (weight_bits, act_bits, dw_bits, qat_epochs)
    (8, 8, 8, 0), (8, 6, 8, 0), (6, 8, 8, 0), (6, 6, 8, 0), (5, 8, 8, 0), (4, 8, 8, 0),
    (4, 6, 8, 0), (4, 4, 8, 0), (4, 8, 4, 0), (3, 8, 8, 0), (3, 6, 8, 0), (2, 8, 8, 0),
    (4, 8, 8, 5), (4, 6, 8, 5), (3, 8, 8, 5), (3, 6, 8, 5), (2, 8, 8, 10),
]
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--no_wandb", action="store_true"); a = p.parse_args()
    loaders = get_loaders(batch_size=128)
    for w, ab, dw, qe in CONFIGS:
        print(f"=== W{w} A{ab} DW{dw} QAT{qe}")
        run(dict(weight_bits=w, act_bits=ab, dw_bits=dw, qat_epochs=qe), loaders, use_wandb=not a.no_wandb)
