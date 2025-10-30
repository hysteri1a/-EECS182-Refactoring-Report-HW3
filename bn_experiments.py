# bn_experiments.py
"""
Pure-NumPy BatchNorm forward/backward + simple NumPy two-layer network + simple solver.
This supports the notebook's educational gradient checks and the original W1/W2/gamma/beta style variables.

Functions/classes:
- numpy_batchnorm_forward / numpy_batchnorm_backward
- TwoLayerNum (params dict with 'W1','b1','W2','b2','gamma','beta' if bn enabled)
- NumpySolver (SGD)
- run_numpy_sweep: grid sweep helper
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)

def numpy_batchnorm_forward(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, bn_param: Dict[str, Any]) -> Tuple[np.ndarray, Tuple]:
    """Forward pass for batch normalization (train mode)."""
    mode = bn_param.get("mode", "train")
    eps = bn_param.get("eps", 1e-5)
    momentum = bn_param.get("momentum", 0.9)
    N, D = x.shape
    running_mean = bn_param.get("running_mean", np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get("running_var", np.zeros(D, dtype=x.dtype))

    if mode == "train":
        mu = np.mean(x, axis=0)
        var = np.var(x, axis=0)
        xhat = (x - mu) / np.sqrt(var + eps)
        out = gamma * xhat + beta

        running_mean = momentum * running_mean + (1 - momentum) * mu
        running_var = momentum * running_var + (1 - momentum) * var

        cache = (x, xhat, mu, var, gamma, beta, eps)
    elif mode == "test":
        xhat = (x - running_mean) / np.sqrt(running_var + eps)
        out = gamma * xhat + beta
        cache = None
    else:
        raise ValueError("Invalid forward batchnorm mode: {}".format(mode))

    bn_param["running_mean"] = running_mean
    bn_param["running_var"] = running_var
    return out, cache

def numpy_batchnorm_backward(dout: np.ndarray, cache: Tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward pass for batch normalization. Returns dx, dgamma, dbeta"""
    x, xhat, mu, var, gamma, beta, eps = cache
    N, D = x.shape
    dbeta = np.sum(dout, axis=0)
    dgamma = np.sum(dout * xhat, axis=0)
    dxhat = dout * gamma
    dvar = np.sum(dxhat * (x - mu) * -0.5 * (var + eps) ** (-1.5), axis=0)
    dmu = np.sum(dxhat * -1.0 / np.sqrt(var + eps), axis=0) + dvar * np.sum(-2.0 * (x - mu), axis=0) / N
    dx = dxhat / np.sqrt(var + eps) + dvar * 2.0 * (x - mu) / N + dmu / N
    return dx, dgamma, dbeta

class TwoLayerNum:
    """
    Numpy two-layer net:
    - params: dict with 'W1','b1','W2','b2', and if use_batchnorm True -> 'gamma','beta'
    - Provides loss(X,y) returning (loss, grads) or scores if y is None
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, weight_scale: float = 1e-2, use_batchnorm: bool = False):
        self.params = {}
        self.params["W1"] = np.random.randn(input_dim, hidden_dim) * weight_scale
        self.params["b1"] = np.zeros(hidden_dim)
        self.params["W2"] = np.random.randn(hidden_dim, num_classes) * weight_scale
        self.params["b2"] = np.zeros(num_classes)
        self.use_batchnorm = use_batchnorm
        if use_batchnorm:
            self.params["gamma"] = np.ones(hidden_dim)
            self.params["beta"] = np.zeros(hidden_dim)
        self.bn_param = {"mode": "train", "eps": 1e-5, "momentum": 0.9, "running_mean": np.zeros(hidden_dim), "running_var": np.zeros(hidden_dim)}

    def loss(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        W1, b1, W2, b2 = self.params["W1"], self.params["b1"], self.params["W2"], self.params["b2"]
        out1 = X.dot(W1) + b1  # shape (N,H)
        cache_bn = None
        if self.use_batchnorm:
            out1, cache_bn = numpy_batchnorm_forward(out1, self.params["gamma"], self.params["beta"], self.bn_param)
        relu_out = np.maximum(0, out1)
        scores = relu_out.dot(W2) + b2

        if y is None:
            return scores
        # softmax loss
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        N = X.shape[0]
        loss = -np.sum(np.log(probs[np.arange(N), y])) / N

        grads = {}
        dscores = probs.copy()
        dscores[np.arange(N), y] -= 1
        dscores /= N
        grads["W2"] = relu_out.T.dot(dscores)
        grads["b2"] = np.sum(dscores, axis=0)
        dhidden = dscores.dot(W2.T)
        dhidden[relu_out <= 0] = 0
        if self.use_batchnorm:
            dx1, dgamma, dbeta = numpy_batchnorm_backward(dhidden, cache_bn)
            grads["gamma"] = dgamma
            grads["beta"] = dbeta
        else:
            dx1 = dhidden
        grads["W1"] = X.T.dot(dx1)
        grads["b1"] = np.sum(dx1, axis=0)
        return loss, grads

class NumpySolver:
    """SGD-based solver for TwoLayerNum with simple history recording."""
    def __init__(self, model: TwoLayerNum, data: Dict[str, Any], optim_config: Dict[str, Any], num_epochs: int = 10, batch_size: int = 200, verbose: bool = True):
        self.model = model
        self.data = data  # expects dict with 'X_train','y_train','X_val','y_val'
        self.optim_config = optim_config
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.verbose = verbose
        self.loss_history = []
        self.train_acc_history = []
        self.val_acc_history = []

    def step(self):
        X, y = self.data["X_train"], self.data["y_train"]
        N = X.shape[0]
        indices = np.arange(N)
        np.random.shuffle(indices)
        lr = self.optim_config.get("learning_rate", 1e-3)
        for i in range(0, N, self.batch_size):
            batch_idx = indices[i:i+self.batch_size]
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]
            loss, grads = self.model.loss(X_batch, y_batch)
            self.loss_history.append(loss)
            # SGD update
            self.model.params["W1"] -= lr * grads["W1"]
            self.model.params["b1"] -= lr * grads["b1"]
            self.model.params["W2"] -= lr * grads["W2"]
            self.model.params["b2"] -= lr * grads["b2"]
            if self.model.use_batchnorm:
                self.model.params["gamma"] -= lr * grads["gamma"]
                self.model.params["beta"] -= lr * grads["beta"]

    def check_accuracy(self, X, y):
        scores = self.model.loss(X)
        preds = np.argmax(scores, axis=1)
        acc = np.mean(preds == y)
        return acc

    def train(self):
        for epoch in range(self.num_epochs):
            self.step()
            train_acc = self.check_accuracy(self.data["X_train"], self.data["y_train"])
            val_acc = self.check_accuracy(self.data["X_val"], self.data["y_val"])
            self.train_acc_history.append(train_acc)
            self.val_acc_history.append(val_acc)
            if self.verbose:
                logger.info("Epoch %d: train_acc=%.4f val_acc=%.4f", epoch+1, train_acc, val_acc)
        return {
            "loss_history": self.loss_history,
            "train_acc_history": self.train_acc_history,
            "val_acc_history": self.val_acc_history
        }

def run_numpy_sweep(cfg, data_dict, weight_scales, dropout_choices, optim_config, num_epochs=10):
    """
    Run experiments sweeping weight_scales and dropout choices with TwoLayerNum.
    Returns dict mapping (weight_scale, dropout) -> solver results.
    Note: dropout in pure numpy version is not implemented (left for PyTorch experiments).
    """
    results = {}
    for ws in weight_scales:
        for do in dropout_choices:
            model = TwoLayerNum(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, weight_scale=ws, use_batchnorm=cfg.use_batchnorm)
            solver = NumpySolver(model, data_dict, optim_config, num_epochs=num_epochs, batch_size=optim_config.get("batch_size", 200), verbose=True)
            hist = solver.train()
            results[(ws, do)] = {"solver": solver, "history": hist}
    return results
