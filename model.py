# model.py
"""PyTorch models used in the notebook experiments: BNDropModel and TwoLayerNet."""

import torch
import torch.nn as nn
from typing import Optional

class BNDropModel(nn.Module):
    """MLP: Linear -> (BatchNorm) -> ReLU -> Dropout -> Linear"""
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.5, use_batchnorm: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim) if use_batchnorm else None
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        if self.bn1 is not None:
            x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TwoLayerNet(nn.Module):
    """Two-layer net with Gaussian init scaled by weight_scale, optional batchnorm/dropout."""
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, weight_scale: float = 1e-2, use_batchnorm: bool = False, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=weight_scale)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=weight_scale)
        nn.init.zeros_(self.fc2.bias)
        self.use_batchnorm = use_batchnorm
        self.bn = nn.BatchNorm1d(hidden_dim) if use_batchnorm else None
        self.relu = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        if self.bn is not None:
            h = self.bn(h)
        h = self.relu(h)
        if self.dropout_layer is not None:
            h = self.dropout_layer(h)
        out = self.fc2(h)
        return out
