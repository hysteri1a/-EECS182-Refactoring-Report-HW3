# data.py
"""Dataloader utilities (local). Provides a fast synthetic loader and a placeholder CIFAR loader."""

from typing import Dict
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

def make_synthetic_dataset(num_samples: int, input_dim: int, num_classes: int, seed: int = 0):
    """Create a simple synthetic dataset (TensorDataset) for quick experiments."""
    rng = torch.Generator()
    rng.manual_seed(seed)
    X = torch.randn(num_samples, input_dim, generator=rng)
    y = torch.randint(0, num_classes, (num_samples,), generator=rng)
    return TensorDataset(X, y)

def get_dataloaders(cfg, use_cifar: bool = False) -> Dict[str, DataLoader]:
    """
    Return {'train': loader, 'val': loader}. Default uses synthetic data.
    To use real CIFAR, set use_cifar=True and implement data loading below.
    """
    if use_cifar:
        # Placeholder: implement CIFAR load logic here if you have local CIFAR files.
        raise NotImplementedError("CIFAR loading not implemented in this template. Use synthetic data or implement local loader.")
    else:
        n_train = 1024
        n_val = 256
        train_ds = make_synthetic_dataset(n_train, cfg.input_dim, cfg.output_dim, seed=cfg.seed)
        val_ds = make_synthetic_dataset(n_val, cfg.input_dim, cfg.output_dim, seed=cfg.seed + 1)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
        return {"train": train_loader, "val": val_loader}
