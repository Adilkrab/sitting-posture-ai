"""Shared training and held-out evaluation for the two existing MLPs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from model_B import model_b
from model_B.predict_b import PosturePredictor, fe


def train(name, fit, folder, check=False):
    """Validate train and validation inputs before optionally fitting an MLP.
    With check=True, report shapes and parameters without writing a bundle.
    Otherwise store the weights, transformer and history in a fresh directory.
    The historical test split never enters this function."""
    tf.config.experimental.enable_op_determinism()
    config = json.loads((fe.LAB / f"models/model_{name}/model_{name}_config.json").read_text())
    source = fe.OUT_DIR / f"set_{name}_transformer.joblib"
    t = joblib.load(source)
    if t["set"] != name or t["classes"] != fe.CLASSES or tuple(t["mediapipe"]["columns"]) != fe.GEOMETRIC:
        raise ValueError("Prepared transformer does not match the selected model and class order")
    arrays = []
    people = set()
    for split, size in [("train", 1812), ("val", 132)]:
        data = pd.read_csv(fe.OUT_DIR / f"set_{name}_{split}.csv")
        if len(data) != size or not data.split.eq(split).all() or people.intersection(data.participant_id):
            raise ValueError("Invalid participant split")
        people.update(data.participant_id)
        features = data[t["features"]].to_numpy("float32")
        if not np.isfinite(features).all() or not data.label.isin(fe.CLASSES).all():
            raise ValueError(f"Invalid numeric features or unknown class in {split}")
        arrays.extend([features, data.label.map(fe.CLASSES.index).values])
    if check:
        print(name, [x.shape for x in arrays], config["params"])
        return
    folder.mkdir(parents=True, exist_ok=False)
    model, history = fit(*arrays, config["params"], seed=config["seed"])
    checkpoint = folder / f"model_{name}_mlp.keras"
    model.save(checkpoint)
    transformer = folder / "transformer.joblib"
    shutil.copyfile(source, transformer)
    config.update(input_dim=len(t["features"]), best_epoch=int(np.argmin(history["val_loss"]))+1,
                  n_params=model.count_params(), hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                       for p in (checkpoint, transformer)})
    if name == "B":
        config["pca_variance"] = float(t["mobilenet"]["pca"].explained_variance_ratio_.sum())
    (folder / f"model_{name}_config.json").write_text(json.dumps(config, indent=2))
    pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
    model_b.plot_history(history, folder / "training_curves.png", name)
    print("Saved", folder)


def evaluate(name, bundle):
    """Score original test images with the frozen bundle and write anonymized results."""
    predictor = PosturePredictor(name, use_mediapipe=False, bundle=bundle)
    t = predictor.transformer
    info, mp, pre = fe.load_data()
    test = info.loc[info.split == "test"]
    x = fe.apply_mediapipe(t["mediapipe"], mp.loc[test.image_id])
    if name == "B":
        vectors = pre.loc[test.image_id, t["mobilenet"]["columns"]].values
        x = np.hstack([x, fe.apply_mobilenet(t["mobilenet"], vectors)])
    probs = predictor.model(x.astype("float32"), training=False).numpy()
    y = test.label.map(fe.CLASSES.index).values
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(4))
    result = model_b.metrics_dict(y, pred)
    result.update(report=classification_report(y, pred, labels=range(4), target_names=fe.CLASSES,
                                                output_dict=True, zero_division=0),
                  confusion_matrix=cm.tolist(), hashes=predictor.config["hashes"])
    out = bundle if bundle else fe.LAB / f"outputs/model_{name}"
    out.mkdir(exist_ok=True, parents=True)
    (out / "evaluation_test.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(cm, index=fe.CLASSES, columns=fe.CLASSES).to_csv(out / "confusion_matrix_test.csv")
    model_b.plot_confusion(cm, out / "confusion_matrix_test.png", f"Model {name} held-out test")
    if (out / "training_history.csv").exists():
        history = pd.read_csv(out / "training_history.csv")
        model_b.plot_history(history, out / "training_curves.png", name)
    # Keep participant names and image paths out of shared results.
    rows = pd.DataFrame({"true": test.label.values, "predicted": np.take(fe.CLASSES, pred)})
    rows[[f"p_{c}" for c in fe.CLASSES]] = probs
    rows.to_csv(out / "predictions_test.csv", index=False)
    print(name, len(test), result["accuracy"], result["f1_macro"], out)


def main(name, fit):
    """Dispatch training or evaluation for the requested model."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--out", type=Path, default=fe.LAB / f"models/retrained/model_{name}")
    training.add_argument("--check", action="store_true", help="Verify inputs without fitting")
    sub.add_parser("evaluate").add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(name, fit, args.out, args.check)
    else:
        evaluate(name, args.bundle)
