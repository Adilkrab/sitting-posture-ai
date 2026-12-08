"""Training loop with early stopping on validation loss."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..models.mlp import MLP


def _loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle and len(ds) > batch_size)


def class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(float)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.as_tensor(w, dtype=torch.float32)


def train_mlp(X_train, y_train, X_val, y_val, num_classes: int, cfg: dict, verbose: bool = True):
    """Train an MLP; returns (best model, history)."""
    mcfg = cfg["mlp"]
    model = MLP(X_train.shape[1], num_classes, mcfg["hidden_dims"], mcfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(np.asarray(y_train), num_classes))
    tl = _loader(X_train, y_train, mcfg["batch_size"], True)
    vl = _loader(X_val, y_val, 1024, False)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(mcfg["epochs"]):
        model.train()
        total = 0.0
        for xb, yb in tl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        history["train_loss"].append(total / len(tl.dataset))

        model.eval()
        vloss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in vl:
                out = model(xb)
                vloss += loss_fn(out, yb).item() * len(yb)
                correct += (out.argmax(1) == yb).sum().item()
        vloss /= len(vl.dataset)
        history["val_loss"].append(vloss)
        history["val_acc"].append(correct / len(vl.dataset))
        if verbose:
            print(f"epoch {epoch + 1:3d}  train {history['train_loss'][-1]:.4f}  "
                  f"val {vloss:.4f}  acc {history['val_acc'][-1]:.3f}")

        if vloss < best_loss - 1e-4:
            best_loss, bad_epochs = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= mcfg["patience"]:
                if verbose:
                    print(f"early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict(model: MLP, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = torch.softmax(model(torch.as_tensor(X, dtype=torch.float32)), dim=1).numpy()
    return probs.argmax(1), probs
