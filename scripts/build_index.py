"""Scan data/raw and write data/interim/index.csv."""
import argparse
from pathlib import Path

from posture.config import load_config
from posture.data.dataset import build_index, summarize

p = argparse.ArgumentParser()
p.add_argument("--config")
cfg = load_config(p.parse_args().config)

index = build_index(cfg["paths"]["raw"], cfg["labels"])
if index.empty:
    raise SystemExit(f"No images found under {cfg['paths']['raw']}")
Path(cfg["paths"]["index"]).parent.mkdir(parents=True, exist_ok=True)
index.to_csv(cfg["paths"]["index"], index=False)
print(f"{len(index)} images, {index.participant.nunique()} participants")
print(summarize(index))
print(index.groupby("condition").size().rename("images"))
