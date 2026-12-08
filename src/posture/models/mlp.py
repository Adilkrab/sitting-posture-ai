"""MLP classifier shared by Model A and Model B (only the input features differ)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dims=(128, 64), dropout: float = 0.3):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)
        self.config = dict(input_dim=input_dim, num_classes=num_classes,
                           hidden_dims=list(hidden_dims), dropout=dropout)

    def forward(self, x):
        return self.net(x)


def save(model: MLP, path: str | Path, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), **meta}, path)


def load(path: str | Path) -> tuple[MLP, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
