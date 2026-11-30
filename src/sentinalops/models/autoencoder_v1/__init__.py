"""autoencoder_v1: a PyTorch MLP autoencoder trained on calm ticks; score = reconstruction error. FROZEN.

Architecture: input -> 16 -> 8 -> 16 -> input (ReLU; the 8-unit bottleneck is about a quarter of the
34 inputs). Trained on standardised **calm** ticks only (label 0) with Adam and MSE, batch 512, at
most 30 epochs, early stopping (patience 3) on the newest 15% of those rows. CPU only.

Training uses torch. The fitted weights are stored as NumPy arrays and inference runs in NumPy, so
the pickle holds no torch objects and serving does not load torch at all.
"""

from __future__ import annotations

import os

import numpy as np

from sentinalops.models.common.detector_recipe_v1 import DetectorRecipe

LAYERS = [16, 8, 16]
DEFAULTS = {"epochs": 30, "batch": 512, "lr": 1e-3, "patience": 3, "val_fraction": 0.15}


def _threads() -> int:
    v = os.environ.get("OMP_NUM_THREADS", "").strip()
    return int(v) if v.isdigit() and int(v) > 0 else max(1, (os.cpu_count() or 2) - 1)


class AutoEncoder:
    def __init__(self, seed: int, **kw) -> None:
        self.seed, self.cfg = seed, {**DEFAULTS, **kw}
        self.weights: list[np.ndarray] = []  # W1, b1, W2, b2, ... (numpy, inference-only)

    def fit(self, X: np.ndarray) -> AutoEncoder:
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(_threads())
        self.mean, self.std = X.mean(axis=0), X.std(axis=0)
        self.std[self.std == 0] = 1.0
        Z = ((X - self.mean) / self.std).astype(np.float32)
        n_val = max(1, int(len(Z) * self.cfg["val_fraction"]))
        train, val = torch.from_numpy(Z[:-n_val]), torch.from_numpy(Z[-n_val:])  # newest rows validate
        dims = [Z.shape[1], *LAYERS, Z.shape[1]]
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(dims, dims[1:], strict=False)):
            layers.append(nn.Linear(a, b))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        net = nn.Sequential(*layers)
        opt = torch.optim.Adam(net.parameters(), lr=self.cfg["lr"])
        loss_fn, best, bad, history, best_state = nn.MSELoss(), float("inf"), 0, [], None
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(self.cfg["epochs"]):
            net.train()
            for idx in torch.randperm(len(train), generator=gen).split(self.cfg["batch"]):
                opt.zero_grad()
                loss = loss_fn(net(train[idx]), train[idx])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(loss_fn(net(val), val))
            history.append(v)
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = [p.detach().numpy().copy() for p in net.parameters()]
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    break
        params = best_state or [p.detach().numpy().copy() for p in net.parameters()]
        self.weights = [w.astype(np.float64) for w in params]
        self.fit_info = {"epochs_run": len(history), "loss_history": [round(h, 6) for h in history],
                         "best_val_loss": round(best, 6)}
        return self

    def _forward(self, Z: np.ndarray) -> np.ndarray:
        h = Z
        n_layers = len(self.weights) // 2
        for i in range(n_layers):
            W, b = self.weights[2 * i], self.weights[2 * i + 1]
            h = h @ W.T + b
            if i < n_layers - 1:
                h = np.maximum(h, 0.0)
        return h

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        return np.mean((self._forward(Z) - Z) ** 2, axis=1)


class _Recipe(DetectorRecipe):
    name, calm_only = "autoencoder_v1", True

    def make(self, cfg, seed, params):
        return AutoEncoder(seed, **params)


recipe = _Recipe()
