"""Participant-based train/val/test split (written once, reused by every later stage)."""
import argparse
from pathlib import Path

import pandas as pd

from posture.config import load_config
from posture.features.engineering import participant_split

p = argparse.ArgumentParser()
p.add_argument("--config")
cfg = load_config(p.parse_args().config)

df = pd.read_csv(cfg["paths"]["mediapipe_features"])
split = participant_split(df, cfg["split"]["test_size"], cfg["split"]["val_size"], cfg["seed"])
df["split"] = ""
for name, idx in split.items():
    df.loc[df.index[idx], "split"] = name

out = Path(cfg["paths"]["processed"]) / "split.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df[["path", "participant", "split"]].to_csv(out, index=False)
for name in ("train", "val", "test"):
    part = df[df.split == name]
    print(f"{name:5s}: {len(part):5d} images, participants {sorted(part.participant.unique())}")
