# utils.py
"""Utilities: seeding, logging, checkpointing, numeric error helpers."""
import os
import random
import logging
from typing import Any, Dict, Union
import numpy as np
import torch

def set_seed(seed: int) -> None:
    """Set Python/NumPy/PyTorch RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logger if unset and return a module logger."""
    logger = logging.getLogger()
    if not logger.handlers:
        ch = logging.StreamHandler()
        fmt = "%(asctime)s %(name)s %(levelname)s: %(message)s"
        ch.setFormatter(logging.Formatter(fmt))
        logger.addHandler(ch)
    logger.setLevel(level)
    return logging.getLogger(__name__)

def save_checkpoint(state: Dict[str, Any], path: str) -> None:
    """Save a PyTorch checkpoint dict to disk, creating dirs as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)

def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    """Load a PyTorch checkpoint dict."""
    return torch.load(path, map_location=map_location)

# Numeric helpers often used in notebooks (abs/rel errors)
def abs_error(pred: Union[np.ndarray, "torch.Tensor"], target: Union[np.ndarray, "torch.Tensor"]) -> float:
    """Mean absolute error; accepts torch tensors or numpy arrays."""
    if hasattr(pred, "detach"):
        pred = pred.detach().cpu().numpy()
    if hasattr(target, "detach"):
        target = target.detach().cpu().numpy()
    return float(np.mean(np.abs(pred - target)))

def rel_error(pred: Union[np.ndarray, "torch.Tensor"], target: Union[np.ndarray, "torch.Tensor"], eps: float = 1e-8) -> float:
    """Relative error: max |pred - target| / max(eps, |target|)."""
    if hasattr(pred, "detach"):
        pred = pred.detach().cpu().numpy()
    if hasattr(target, "detach"):
        target = target.detach().cpu().numpy()
    diff = np.abs(pred - target)
    denom = np.maximum(eps, np.abs(target))
    return float(np.max(diff / denom))
