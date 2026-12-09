"""PyTorch MLP classifier and the training loop (CPU only)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MLPClassifier(nn.Module):
    """Feed-forward network: input -> 64 -> 32 -> 2 logits, ReLU + dropout."""

    def __init__(self, input_dim: int, hidden1: int = 64, hidden2: int = 32,
                 dropout: float = 0.2, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_loader(X, y, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X), torch.from_numpy(y)
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(X_train, y_train, X_val, y_val, *, input_dim: int,
                epochs: int = 60, lr: float = 1e-3, weight_decay: float = 1e-4,
                patience: int = 10, seed: int = 42):
    """Train with Adam + cross-entropy; early-stop on validation loss.

    Returns ``(model, history)`` where history has per-epoch train/val loss
    and val accuracy. The best-by-val-loss state is restored before return.
    """
    torch.manual_seed(seed)
    model = MLPClassifier(input_dim)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(X_train, y_train)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, bad_epochs = float("inf"), None, 0

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(xb)
        history["train_loss"].append(total_loss / len(X_train))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_acc = (val_logits.argmax(1) == y_val_t).float().mean().item()
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["epochs_run"] = len(history["train_loss"])
    history["best_val_loss"] = best_loss
    return model, history


def predict(model: nn.Module, X) -> "np.ndarray":
    """Return predicted class labels for a NumPy feature array."""
    import numpy as np

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
    return logits.argmax(1).numpy()
