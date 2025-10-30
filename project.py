# Part 1: setup (replace original seed/logging/hyperparams cell)
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
from config import Config
from utils import set_seed, configure_logging


cfg = Config()         # or Config(input_dim=..., hidden_dim=..., ...)
set_seed(cfg.seed)
logger = configure_logging()
logger.info("Config: %s", cfg.to_dict())

# Part 2: data loaders (synthetic by default; set use_local_arrays=True if you have local arrays)
from data import get_dataloaders

loaders = get_dataloaders(cfg)  # {'train': DataLoader, 'val': DataLoader}
logger.info("Train loader batches: approximate batch_size=%d", cfg.batch_size)

# Part 3: a quick data sanity check (inspect shapes / labels)
import torch

X_batch, y_batch = next(iter(loaders["train"]))
logger.info("X batch shape: %s, y batch shape: %s", tuple(X_batch.shape), tuple(y_batch.shape))
# If images: reshape / show one sample (example for flattened inputs)
# e.g. for CIFAR-like 3x32x32 flattened:
# img = X_batch[0].view(3,32,32).permute(1,2,0).numpy()
# plt.imshow((img - img.min())/(img.max()-img.min())); plt.show()

# Part 4: build PyTorch models (Two-layer or BN-Drop MLP)
from model import TwoLayerNet, BNDropModel

# Two-layer tf-style (teacher/demo) model:
two_layer_model = TwoLayerNet(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, weight_scale=1e-2, use_batchnorm=cfg.use_batchnorm, dropout=cfg.dropout)
# Or the small MLP with BN+Dropout for larger demos:
bn_drop_model = BNDropModel(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, dropout=cfg.dropout, use_batchnorm=cfg.use_batchnorm)

# Move to device if you want:
device = "cuda" if (cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
two_layer_model.to(device)
bn_drop_model.to(device)

# Part 5: call NumPy batchnorm forward/backward for numeric checks
import numpy as np
from bn_experiments import numpy_batchnorm_forward, numpy_batchnorm_backward

# Example: create toy X, gamma, beta, bn_param
X = np.random.randn(10, cfg.hidden_dim)
gamma = np.ones(cfg.hidden_dim)
beta = np.zeros(cfg.hidden_dim)
bn_param = {"mode": "train", "eps": 1e-5, "momentum": 0.9, "running_mean": np.zeros(cfg.hidden_dim), "running_var": np.zeros(cfg.hidden_dim)}

out, cache = numpy_batchnorm_forward(X, gamma, beta, bn_param)
# compute some upstream gradient and call backward:
dout = np.random.randn(*out.shape)
dx, dgamma, dbeta = numpy_batchnorm_backward(dout, cache)
logger.info("numpy BN forward/backward done. |dx|=%.6f |dgamma|=%.6f |dbeta|=%.6f", np.linalg.norm(dx), np.linalg.norm(dgamma), np.linalg.norm(dbeta))

# Part 6: explicit parameters for two-layer NumPy model
from bn_experiments import TwoLayerNum

two_num = TwoLayerNum(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, weight_scale=1e-2, use_batchnorm=True)
# maps to original notebook names:
W1 = two_num.params["W1"]
b1 = two_num.params["b1"]
W2 = two_num.params["W2"]
b2 = two_num.params["b2"]
gamma = two_num.params.get("gamma", None)
beta = two_num.params.get("beta", None)
bn_param = two_num.bn_param
logger.info("Initialized two-layer numpy params: W1.shape=%s W2.shape=%s", W1.shape, W2.shape)


# Part 7: run NumPy solver (for numeric teaching experiments)
from bn_experiments import NumpySolver

# Convert a torch DataLoader batch dataset to numpy arrays if needed:
def loader_to_numpy_arrays(loader, max_samples=None):
    Xs, ys = [], []
    total = 0
    for X, y in loader:
        Xs.append(X.numpy())
        ys.append(y.numpy())
        total += X.shape[0]
        if max_samples and total >= max_samples:
            break
    X_arr = np.concatenate(Xs, axis=0)
    y_arr = np.concatenate(ys, axis=0)
    if max_samples:
        X_arr = X_arr[:max_samples]
        y_arr = y_arr[:max_samples]
    return X_arr, y_arr

import numpy as np
X_train, y_train = loader_to_numpy_arrays(loaders["train"], max_samples=1024)
X_val, y_val = loader_to_numpy_arrays(loaders["val"], max_samples=256)
data_dict = {"X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val}

optim_config = {"learning_rate": 1e-3, "batch_size": 200}
solver = NumpySolver(two_num, data_dict, optim_config, num_epochs=5, batch_size=200, verbose=True)
hist = solver.train()
# Access histories:
train_accs = solver.train_acc_history
val_accs = solver.val_acc_history
logger.info("Numpy solver done. final val_acc=%.4f", val_accs[-1])


# Part 8: run PyTorch training (use train.run_training wrapper)
from train import run_training

# Quick run using TwoLayerNet PyTorch model (two_layer=True) or BNDropModel:
cfg.num_epochs = 5
res = run_training(cfg, two_layer=True, weight_scale=1e-2)  # returns histories and final model
# res keys: 'train_losses','val_losses','train_accs','val_accs','model','optimizer'
logger.info("PyTorch training finished. best val loss last epoch=%.6f", res["val_losses"][-1])


# Part 9: run hyperparameter sweep (NumPy or PyTorch variants)
# NumPy sweep (uses run_numpy_sweep)
from bn_experiments import run_numpy_sweep
weight_scales = [1e-3, 1e-2, 1e-1]
dropout_choices = [0.0, 0.25, 0.5]  # Note: numpy version ignores dropout (use PyTorch for dropout effects)

optim_config = {"learning_rate": 1e-3, "batch_size": 200}
sweep_results = run_numpy_sweep(cfg, data_dict, weight_scales, dropout_choices, optim_config, num_epochs=3)
# Access example: sweep_results[(1e-2, 0.0)]['solver'].val_acc_history

# PyTorch sweep (manual loop)
from train import run_training
sweep_results_pt = {}
for ws in weight_scales:
    for do in dropout_choices:
        cfg.dropout = do
        res = run_training(cfg, two_layer=True, weight_scale=ws)
        sweep_results_pt[(ws, do)] = res


# Part 10: plot training histories (matplotlib)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Example: plot PyTorch training/val losses
plt.plot(res["train_losses"], label="train_loss")
plt.plot(res["val_losses"], label="val_loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.savefig('loss_curve.png')   # 用保存代替 show

# Plot sweep results (example for numpy sweep)
for (ws, do), info in sweep_results.items():
    val_hist = info["solver"].val_acc_history
    plt.plot(val_hist, label=f"ws={ws},do={do}")
plt.xlabel("epoch"); plt.ylabel("val_acc"); plt.legend();
plt.savefig('loss_curve2.png')   # 用保存代替 show


# Part 11: save / load checkpoint (PyTorch)
from utils import save_checkpoint, load_checkpoint

# Save best checkpoint (if you used run_training that already saved, you can also explicitly save)
save_checkpoint({"model_state": res["model"].state_dict(), "optimizer_state": res["optimizer"].state_dict(), "cfg": cfg.to_dict()}, "checkpoints/my_saved.pt")
ckpt = load_checkpoint("checkpoints/my_saved.pt")
logger.info("Loaded checkpoint keys: %s", list(ckpt.keys()))


# Part 12: manual smoke-step (one update) to check gradients/backprop
from train import build_model, build_optimizer
import torch.nn as nn

# Build small model and optimizer
cfg_small = Config(input_dim=32, hidden_dim=16, output_dim=4, batch_size=8)
model = build_model(cfg_small, two_layer=True, weight_scale=1e-2).to("cpu")
optimizer = build_optimizer(model, cfg_small)
criterion = nn.CrossEntropyLoss()

# Get one small batch from loaders
Xb, yb = next(iter(get_dataloaders(cfg_small)["train"]))
# forward/backward
model.train()
optimizer.zero_grad()
logits = model(Xb)
loss0 = criterion(logits, yb).item()
loss = criterion(model(Xb), yb)
loss.backward()
optimizer.step()
loss1 = criterion(model(Xb), yb).item()
logger.info("Smoke-step loss before=%.6f after=%.6f", loss0, loss1)


