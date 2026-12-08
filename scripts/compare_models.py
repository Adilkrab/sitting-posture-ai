"""Compare Model A vs Model B (run evaluate.py for both first)."""
import argparse
from pathlib import Path

from posture.config import load_config
from posture.evaluation.compare import comparison_table, load_results, plot_robustness

p = argparse.ArgumentParser()
p.add_argument("--config")
cfg = load_config(p.parse_args().config)

results = load_results(cfg["paths"]["results"])
table = comparison_table(results)
print(table.to_string())
out = Path(cfg["paths"]["results"]) / "comparison.csv"
table.to_csv(out)
try:
    (Path(cfg["paths"]["results"]) / "comparison.md").write_text(table.to_markdown())
except ImportError:  # to_markdown needs the optional `tabulate` package
    pass
plot_robustness(results, Path(cfg["paths"]["figures"]) / "robustness_comparison.png")
print("Wrote", out)
