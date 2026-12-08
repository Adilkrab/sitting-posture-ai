"""Evaluation: accuracy, per-class metrics, robustness per condition, efficiency."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    ids = list(range(len(labels)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ids, average="macro", zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=ids, target_names=labels,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def accuracy_by_group(df: pd.DataFrame, y_true, y_pred, column: str) -> dict[str, float]:
    """E.g. column='lighting' -> accuracy under bright vs dim (robustness)."""
    correct = pd.Series(np.asarray(y_true) == np.asarray(y_pred), index=df.index)
    return correct.groupby(df[column]).mean().round(4).to_dict()


def measure_latency(fn, n: int = 100, warmup: int = 10) -> dict[str, float]:
    """Time a zero-argument callable (e.g. full per-frame inference). Returns ms stats."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"mean_ms": float(t.mean()), "p95_ms": float(np.percentile(t, 95)),
            "fps": float(1000 / t.mean())}


def plot_confusion(cm, labels: list[str], title: str, path: str | Path) -> None:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels,
                yticklabels=labels, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
