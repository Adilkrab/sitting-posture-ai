"""Extract MobileNetV3 embeddings (fine-tuned weights are used if models/mobilenet_finetuned.pt exists)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from posture.config import load_config
from posture.features.mobilenet_features import Embedder, build_backbone, extract_dataset

p = argparse.ArgumentParser()
p.add_argument("--config")
cfg = load_config(p.parse_args().config)
mcfg = cfg["mobilenet"]

df = pd.read_csv(cfg["paths"]["mediapipe_features"])  # same images as Model A
ft = Path(cfg["paths"]["models"]) / "mobilenet_finetuned.pt"
if ft.exists():
    net = build_backbone(mcfg["variant"], len(cfg["labels"]))
    net.load_state_dict(torch.load(ft, map_location="cpu"))
    print("Using fine-tuned backbone", ft)
else:
    net = build_backbone(mcfg["variant"])
    print("Using ImageNet backbone (no fine-tuning)")

emb = extract_dataset(df, Embedder(net, image_size=mcfg["image_size"]), mcfg["batch_size"])
np.savez_compressed(cfg["paths"]["mobilenet_embeddings"], paths=df["path"].to_numpy(), embeddings=emb)
print("Wrote", cfg["paths"]["mobilenet_embeddings"], emb.shape)
