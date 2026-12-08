"""Optional: fine-tune MobileNetV3 on TRAIN participants only, select on VAL participants."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from posture.config import load_config, set_seed
from posture.features.mobilenet_features import finetune

p = argparse.ArgumentParser()
p.add_argument("--config")
cfg = load_config(p.parse_args().config)
set_seed(cfg["seed"])

df = pd.read_csv(cfg["paths"]["mediapipe_features"]).merge(
    pd.read_csv(Path(cfg["paths"]["processed"]) / "split.csv")[["path", "split"]], on="path")
net = finetune(df[df.split == "train"], df[df.split == "val"], len(cfg["labels"]), cfg)
out = Path(cfg["paths"]["models"]) / "mobilenet_finetuned.pt"
out.parent.mkdir(parents=True, exist_ok=True)
torch.save(net.state_dict(), out)
print("Saved", out)
