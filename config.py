# config.py
"""Experiment configuration (local-only)."""
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List

@dataclass
class Config:
    # Data
    batch_size: int = 64
    num_workers: int = 0

    # Model
    input_dim: int = 3 * 32 * 32  # default flattened CIFAR-like
    hidden_dim: int = 100
    output_dim: int = 10
    dropout: float = 0.5
    use_batchnorm: bool = True

    # Training
    lr: float = 1e-3
    weight_decay: float = 1e-5
    num_epochs: int = 10
    seed: int = 0
    device: str = "cuda"  # "cpu" or "cuda"

    # Sweeps / experiments
    weight_scales: Optional[List[float]] = None
    dropout_choices: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
