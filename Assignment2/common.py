"""Shared utilities: seeding, CIFAR-10 data, MobileNet-v2 builder, evaluation, size accounting."""
import random
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torchvision.models import mobilenet_v2

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_loaders(data_dir="./data", batch_size=128, workers=4):
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
    tr = torchvision.datasets.CIFAR10(data_dir, True, train_tf, download=True)
    te = torchvision.datasets.CIFAR10(data_dir, False, test_tf, download=True)
    # un-augmented train set, used only for activation-range calibration
    cal = torchvision.datasets.CIFAR10(data_dir, True, test_tf, download=True)
    mk = lambda d, sh, bs: torch.utils.data.DataLoader(
        d, batch_size=bs, shuffle=sh, num_workers=workers, pin_memory=True)
    return mk(tr, True, batch_size), mk(te, False, 500), mk(cal, True, 256)


def build_model(width_mult=1.0, dropout=0.2, num_classes=10):
    """torchvision MobileNet-v2 adapted to 32x32 inputs (stem stride 2->1, first
    down-sampling block stride 2->1) so the feature map is not collapsed too early."""
    m = mobilenet_v2(weights=None, num_classes=num_classes,
                     width_mult=width_mult, dropout=dropout)
    m.features[0][0].stride = (1, 1)
    m.features[2].conv[1][0].stride = (1, 1)
    return m


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def model_bytes(model: nn.Module) -> int:
    """In-memory size = bytes of every parameter and buffer tensor the model holds."""
    return (sum(p.numel() * p.element_size() for p in model.parameters()) +
            sum(b.numel() * b.element_size() for b in model.buffers()))
