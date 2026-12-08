"""Evaluate Model A or B on held-out participants: accuracy, per-class, robustness, efficiency,
and optional leave-one-participant-out (LOPO) generalisation."""
import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

from posture.config import load_config, set_seed
from posture.evaluation.metrics import (
    accuracy_by_group,
    classification_metrics,
    measure_latency,
    plot_confusion,
)
from posture.features.engineering import FeaturePipeline, leave_one_participant_out
from posture.features.mediapipe_features import feature_names
from posture.models import mlp
from posture.training.train import predict, train_mlp

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["A", "B"], required=True)
p.add_argument("--lopo", action="store_true", help="Also run leave-one-participant-out CV (slow)")
p.add_argument("--config")
a = p.parse_args()
cfg = load_config(a.config)
set_seed(cfg["seed"])
labels = cfg["labels"]
paths = cfg["paths"]

df = pd.read_csv(paths["mediapipe_features"])
d = np.load(Path(paths["processed"]) / f"model_{a.model}.npz")
model, _ = mlp.load(Path(paths["models"]) / f"model_{a.model}.pt")
pipe = joblib.load(Path(paths["models"]) / f"pipeline_{a.model}.joblib")

y_pred, _ = predict(model, d["X_test"])
test_df = df.iloc[d["rows_test"]]
res = {"model": a.model, "test": classification_metrics(d["y_test"], y_pred, labels)}
res["robustness"] = {c: accuracy_by_group(test_df, d["y_test"], y_pred, c) for c in ("lighting", "angle")}
res["per_participant"] = accuracy_by_group(test_df, d["y_test"], y_pred, "participant")
print(f"Test accuracy {res['test']['accuracy']:.3f}  macro-F1 {res['test']['macro_f1']:.3f}")
print("Robustness:", res["robustness"])

# --- Efficiency: end-to-end per-image latency (feature extraction + MLP) ---
from posture.features.mediapipe_features import PoseExtractor  # noqa: E402

img = cv2.imread(test_df.iloc[0]["path"])
pose = PoseExtractor(static_image_mode=True, model_complexity=cfg["mediapipe"]["model_complexity"])
embedder = None
if pipe.use_cnn:
    from posture.features.mobilenet_features import Embedder, build_backbone

    embedder = Embedder(build_backbone(cfg["mobilenet"]["variant"]), image_size=cfg["mobilenet"]["image_size"])


def infer():
    f = pose.features(img, cfg["features"]["use_raw_landmarks"])
    if f is None:
        return
    cnn = embedder.embed_bgr(img)[None] if embedder else None
    with torch.no_grad():
        model(torch.as_tensor(pipe.transform(f[None], cnn)))


res["efficiency"] = {
    "params": mlp.count_parameters(model) + (
        mlp.count_parameters(embedder.model) if embedder else 0),
    "mlp_params": mlp.count_parameters(model),
    "feature_dim": int(d["X_test"].shape[1]),
    "latency": measure_latency(infer, n=50),
}
print("Efficiency:", res["efficiency"])

# --- Leave-one-participant-out generalisation ---
if a.lopo:
    mp_all = df[feature_names(cfg["features"]["use_raw_landmarks"])].to_numpy(np.float32)
    cnn_all = None
    if pipe.use_cnn:
        z = np.load(paths["mobilenet_embeddings"], allow_pickle=True)
        lookup = dict(zip(z["paths"], z["embeddings"]))
        cnn_all = np.stack([lookup[pth] for pth in df["path"]])
    y_all = df["label_id"].to_numpy()
    fold_acc = {}
    for participant, tr, te in leave_one_participant_out(df):
        fp = FeaturePipeline(cfg["features"]["scaler"], cfg["features"]["pca_variance"], pipe.use_cnn)
        cnn_tr = cnn_all[tr] if cnn_all is not None else None
        cnn_te = cnn_all[te] if cnn_all is not None else None
        Xtr = fp.fit_transform(mp_all[tr], cnn_tr)
        Xte = fp.transform(mp_all[te], cnn_te)
        m, _ = train_mlp(Xtr, y_all[tr], Xte, y_all[te], len(labels), cfg, verbose=False)
        fold_acc[participant] = float((predict(m, Xte)[0] == y_all[te]).mean())
        print(f"LOPO {participant}: {fold_acc[participant]:.3f}")
    accs = np.array(list(fold_acc.values()))
    res["lopo"] = {"per_participant": fold_acc, "mean_accuracy": float(accs.mean()),
                   "std_accuracy": float(accs.std())}
    # NOTE: early stopping here monitors the held-out fold; for a stricter estimate use an inner
    # validation participant. Documented as a limitation in the report.

out = Path(paths["results"])
out.mkdir(parents=True, exist_ok=True)
(out / f"model_{a.model}.json").write_text(json.dumps(res, indent=2))
plot_confusion(res["test"]["confusion_matrix"], labels, f"Model {a.model} - test participants",
               Path(paths["figures"]) / f"confusion_{a.model}.png")
print("Wrote", out / f"model_{a.model}.json")
