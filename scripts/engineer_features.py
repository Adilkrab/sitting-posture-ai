"""Normalisation, PCA and fusion -> data/processed/model_{A,B}.npz + fitted pipelines in models/."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from posture.config import load_config
from posture.features.engineering import FeaturePipeline
from posture.features.mediapipe_features import feature_names

p = argparse.ArgumentParser()
p.add_argument("--models", default="AB", help="Which feature sets to build: A, B or AB")
p.add_argument("--config")
a = p.parse_args()
cfg = load_config(a.config)
proc, models_dir = Path(cfg["paths"]["processed"]), Path(cfg["paths"]["models"])
models_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(cfg["paths"]["mediapipe_features"]).merge(
    pd.read_csv(proc / "split.csv")[["path", "split"]], on="path")
mp_cols = feature_names(cfg["features"]["use_raw_landmarks"])
mp_all = df[mp_cols].to_numpy(dtype=np.float32)

cnn_all = None
if "B" in a.models:
    z = np.load(cfg["paths"]["mobilenet_embeddings"], allow_pickle=True)
    lookup = dict(zip(z["paths"], z["embeddings"]))
    cnn_all = np.stack([lookup[pth] for pth in df["path"]])

for name in a.models:
    pipe = FeaturePipeline(cfg["features"]["scaler"], cfg["features"]["pca_variance"], use_cnn=name == "B")
    tr = (df.split == "train").to_numpy()
    pipe.fit(mp_all[tr], cnn_all[tr] if pipe.use_cnn else None)
    out = {}
    for s in ("train", "val", "test"):
        m = (df.split == s).to_numpy()
        out[f"X_{s}"] = pipe.transform(mp_all[m], cnn_all[m] if pipe.use_cnn else None)
        out[f"y_{s}"] = df.loc[m, "label_id"].to_numpy()
        out[f"rows_{s}"] = np.flatnonzero(m)
    np.savez_compressed(proc / f"model_{name}.npz", **out)
    joblib.dump(pipe, models_dir / f"pipeline_{name}.joblib")
    extra = f" (MediaPipe {len(mp_cols)} + PCA {pipe.n_cnn_components})" if pipe.use_cnn else ""
    print(f"Model {name}: feature dim {out['X_train'].shape[1]}{extra}")
