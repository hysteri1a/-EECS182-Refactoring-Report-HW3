# train.py
"""Training/evaluation loop and helpers. Returns histories akin to the notebook's variables."""

import time
from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from config import Config
from utils import set_seed, configure_logging, save_checkpoint, load_checkpoint
from data import get_dataloaders
from model import BNDropModel, TwoLayerNet

logger = configure_logging()

def build_model(cfg: Config, two_layer: bool = False, weight_scale: float = 1e-2) -> nn.Module:
    if two_layer:
        return TwoLayerNet(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, weight_scale=weight_scale, use_batchnorm=cfg.use_batchnorm, dropout=cfg.dropout)
    else:
        return BNDropModel(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, dropout=cfg.dropout, use_batchnorm=cfg.use_batchnorm)

def build_optimizer(model: nn.Module, cfg: Config, optim_name: str = "adam"):
    if optim_name.lower() in ("adam", "adamw"):
        return Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        return SGD(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=0.9)

def train_epoch(model: nn.Module, loader, optimizer, criterion, device: str) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        n += X.size(0)
    return total_loss / max(1, n)

def eval_epoch(model: nn.Module, loader, criterion, device: str) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            total += X.size(0)
            total_loss += loss.item() * X.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc

def run_training(cfg: Config, checkpoint_path: Optional[str] = None, two_layer: bool = False, weight_scale: float = 1e-2):
    """Run training, return a dict containing histories and final model+optimizer."""
    set_seed(cfg.seed)
    device = cfg.device if (cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    logger.info("Using device: %s", device)

    loaders = get_dataloaders(cfg)
    model = build_model(cfg, two_layer=two_layer, weight_scale=weight_scale).to(device)
    optimizer = build_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss()

    if checkpoint_path:
        try:
            ckpt = load_checkpoint(checkpoint_path)
            model.load_state_dict(ckpt.get("model_state", {}))
            optimizer.load_state_dict(ckpt.get("optimizer_state", {}))
            logger.info("Loaded checkpoint %s", checkpoint_path)
        except Exception as e:
            logger.warning("Could not load checkpoint %s: %s", checkpoint_path, e)

    best_val = float("inf")
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, loaders["train"], optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, loaders["val"], criterion, device)
        elapsed = time.time() - t0
        logger.info("Epoch %d: train_loss=%.6f val_loss=%.6f val_acc=%.4f (%.1fs)", epoch, train_loss, val_loss, val_acc, elapsed)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "cfg": cfg.to_dict()}, "checkpoints/best.pt")
            logger.info("Saved best checkpoint (val_loss=%.6f) to checkpoints/best.pt", val_loss)

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "model": model,
        "optimizer": optimizer
    }
