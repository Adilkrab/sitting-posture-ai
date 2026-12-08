"""Side-by-side comparison of Model A and Model B result files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def load_results(results_dir: str | Path, names=("A", "B")) -> dict[str, dict]:
    return {n: json.loads((Path(results_dir) / f"model_{n}.json").read_text()) for n in names}


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = {}
    for name, r in results.items():
        row = {
            "test_accuracy": r["test"]["accuracy"],
            "test_macro_f1": r["test"]["macro_f1"],
            "params": r["efficiency"]["params"],
            "feature_dim": r["efficiency"]["feature_dim"],
            "latency_mean_ms": r["efficiency"]["latency"]["mean_ms"],
            "fps": r["efficiency"]["latency"]["fps"],
        }
        if r.get("lopo"):
            row["lopo_mean_acc"] = r["lopo"]["mean_accuracy"]
            row["lopo_std_acc"] = r["lopo"]["std_accuracy"]
        for col, accs in r.get("robustness", {}).items():
            for k, v in accs.items():
                row[f"acc_{col}_{k}"] = v
        rows[f"Model {name}"] = row
    return pd.DataFrame(rows)


def plot_robustness(results: dict[str, dict], path: str | Path) -> None:
    records = []
    for name, r in results.items():
        for col, accs in r.get("robustness", {}).items():
            for k, v in accs.items():
                records.append({"model": f"Model {name}", "condition": f"{col}={k}", "accuracy": v})
    if not records:
        return
    df = pd.DataFrame(records).pivot(index="condition", columns="model", values="accuracy")
    ax = df.plot.bar(figsize=(9, 5), rot=30, ylim=(0, 1))
    ax.set_ylabel("Accuracy")
    ax.set_title("Robustness across recording conditions")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
