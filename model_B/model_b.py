"""
Model B: MediaPipe (Method 1) + MobileNetV3 (Method 2) + MLP
=============================================================

Input  : Set B from feature_engineering/ (66 scaled MediaPipe features + 95 MobileNetV3 PCA components = 161)
Output : 4 classes -> good, side_lean, slouching, slumping

Steps (run all with `python model_B/model_b.py all`):
  1. tune      random hyper-parameter search, scored with leave-participants-out CV inside the TRAIN split.
               The scaler / PCA are re-fitted inside every fold, so the held-out fold never leaks into them.
  2. train     final MLP trained on the 8 train participants, early-stopped on the 2 val participants.
  3. evaluate  image-based test on the 2 unseen test participants (touched once, at the end):
               accuracy, precision, recall, F1, confusion matrix, per-participant accuracy,
               inference speed, prediction stability under small feature noise.
  Video-based testing / real-time prediction lives in model_B/predict_b.py.

Overfitting prevention: dropout, L2 weight decay, Gaussian input noise, batch norm, early stopping,
balanced class weights, and hyper-parameters chosen by cross-validation on unseen participants.

Reusable for Model A: every function takes `set_name`, so `python model_B/model_b.py all --set A`
trains the identical MLP recipe on Set A, for a fair comparison.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

# TensorFlow must be imported BEFORE scikit-learn: the other order deadlocks on macOS (OpenMP clash)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "feature_engineering"))
import feature_engineering as fe  # noqa: E402

CLASSES = fe.CLASSES
SEED = 42

DEFAULT_PARAMS = {"hidden_units": [128, 64], "dropout": 0.3, "l2": 1e-3, "lr": 1e-3,
                  "input_noise": 0.1, "batch_norm": True, "batch_size": 32}

SEARCH_SPACE = {
    "hidden_units": [[64], [128], [256], [64, 32], [128, 64], [256, 128], [256, 128, 64]],
    "dropout": [0.2, 0.3, 0.4, 0.5],
    "l2": [1e-4, 1e-3, 3e-3, 1e-2],
    "lr": [3e-4, 1e-3, 3e-3],
    "input_noise": [0.0, 0.1, 0.2, 0.3],
    "batch_norm": [True, False],
    "batch_size": [16, 32, 64],
}
MAX_EPOCHS = 300
PATIENCE = 25


def model_dir(set_name):
    return LAB / "models" / f"model_{set_name}"


def out_dir(set_name):
    return LAB / "outputs" / f"model_{set_name}"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def load_split(set_name, split):
    """X, y (0..3), participant ids, image ids for one split of Set A/B."""
    df = pd.read_csv(fe.OUT_DIR / f"set_{set_name}_{split}.csv")
    features = [c for c in df.columns if c not in fe.INFO_COLS]
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    return df[features].values.astype("float32"), y, df["participant_id"].values, df["image_id"].values


def cv_folds(set_name="B", n_splits=4):
    """
    Leave-participants-out folds inside the TRAIN participants only (val/test are never used).
    Scaler / PCA are re-fitted on each fold's training people with the same recipe as the saved Set B
    transformer, so the held-out people never influence the transformation.
    """
    info, mp, pre, ft = fe.load_data()
    saved = joblib.load(fe.MODEL_DIR / f"set_{set_name}_transformer.joblib")
    mobilenet, pca_var = None, None
    if set_name == "B":
        mobilenet = pre if saved["mobilenet_kind"] == "pretrained" else ft
        pca = saved["mobilenet"]["pca"]
        pca_var = pca.n_components if pca is not None else None

    train_info = info[info["split"] == "train"].reset_index(drop=True)
    people = train_info["participant_id"].values
    folds = []
    for tr_idx, va_idx in GroupKFold(n_splits=n_splits).split(train_info, groups=people):
        fold = train_info.copy()
        fold["split"] = "train"
        fold.loc[va_idx, "split"] = "val"
        data, _ = fe.build_set(fold, mp, mobilenet, pca_var)
        feats = [c for c in data.columns if c not in fe.INFO_COLS]
        y = data["label"].map({c: i for i, c in enumerate(CLASSES)}).values
        tr, va = (data["split"] == "train").values, (data["split"] == "val").values
        folds.append({"X_tr": data.loc[tr, feats].values.astype("float32"), "y_tr": y[tr],
                      "X_va": data.loc[va, feats].values.astype("float32"), "y_va": y[va],
                      "val_people": sorted(set(data.loc[va, "participant_id"]))})
    return folds


# --------------------------------------------------------------------------
# 2. Model
# --------------------------------------------------------------------------
def build_mlp(input_dim, n_classes=len(CLASSES), hidden_units=(128, 64), dropout=0.3, l2=1e-3,
              lr=1e-3, input_noise=0.1, batch_norm=True, **_):
    inp = keras.Input((input_dim,), name="features")
    x = layers.GaussianNoise(input_noise)(inp) if input_noise > 0 else inp   # only active in training
    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    model = keras.Model(inp, out, name="posture_mlp")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED, verbose=0):
    """Train with balanced class weights + early stopping on val loss (best weights restored)."""
    set_seed(seed)
    model = build_mlp(X_tr.shape[1], **params)
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    history = model.fit(
        X_tr, y_tr, validation_data=(X_va, y_va), epochs=MAX_EPOCHS, batch_size=params["batch_size"],
        class_weight=dict(enumerate(weights)), verbose=verbose,
        callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=10, min_lr=1e-5)])
    return model, history.history


def predict_proba(model, X):
    return model.predict(np.asarray(X, dtype="float32"), verbose=0, batch_size=256)


def macro_f1(model, X, y):
    return f1_score(y, predict_proba(model, X).argmax(1), average="macro")


# --------------------------------------------------------------------------
# 3. Hyper-parameter tuning
# --------------------------------------------------------------------------
def sample_params(rng):
    return {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}


def tune(set_name="B", n_trials=40, n_splits=4, seed=SEED):
    """Random search; each trial = mean macro-F1 over leave-participants-out folds of the train split."""
    folds = cv_folds(set_name, n_splits)
    print(f"Tuning Set {set_name}: {n_trials} trials x {len(folds)} folds "
          f"(held-out people per fold: {[f['val_people'] for f in folds]})")
    rng = np.random.default_rng(seed)
    trials, seen = [DEFAULT_PARAMS], {json.dumps(DEFAULT_PARAMS, sort_keys=True)}
    while len(trials) < n_trials:
        p = sample_params(rng)
        key = json.dumps(p, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(p)

    rows = []
    for i, params in enumerate(trials):
        t0 = time.time()
        scores, epochs = [], []
        for f in folds:
            model, hist = fit_mlp(f["X_tr"], f["y_tr"], f["X_va"], f["y_va"], params)
            scores.append(macro_f1(model, f["X_va"], f["y_va"]))
            epochs.append(int(np.argmin(hist["val_loss"])) + 1)
            keras.backend.clear_session()
        rows.append({"trial": i, **{k: json.dumps(v) if isinstance(v, list) else v for k, v in params.items()},
                     "cv_macro_f1_mean": round(float(np.mean(scores)), 4),
                     "cv_macro_f1_std": round(float(np.std(scores)), 4),
                     "fold_scores": json.dumps([round(s, 4) for s in scores]),
                     "mean_best_epoch": float(np.mean(epochs)), "seconds": round(time.time() - t0, 1)})
        print(f"[{i + 1:2d}/{len(trials)}] CV F1 {rows[-1]['cv_macro_f1_mean']:.4f} "
              f"± {rows[-1]['cv_macro_f1_std']:.4f}  {params}")

    results = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)
    out_dir(set_name).mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir(set_name) / "tuning_results.csv", index=False)
    best = trials[int(results.iloc[0]["trial"])]
    with open(out_dir(set_name) / "best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    print("Best params:", best)
    return best, results


# --------------------------------------------------------------------------
# 4. Final training
# --------------------------------------------------------------------------
def load_best_params(set_name="B"):
    path = out_dir(set_name) / "best_params.json"
    return json.load(open(path)) if path.exists() else dict(DEFAULT_PARAMS)


def train(set_name="B", params=None, n_seed_check=5):
    params = params or load_best_params(set_name)
    X_tr, y_tr, _, _ = load_split(set_name, "train")
    X_va, y_va, _, _ = load_split(set_name, "val")

    # seed check: how much does the val score move with the random initialisation alone?
    seed_scores = []
    for s in range(n_seed_check):
        m, _ = fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED + s)
        seed_scores.append(round(float(macro_f1(m, X_va, y_va)), 4))
        keras.backend.clear_session()

    model, history = fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED, verbose=0)
    val_pred = predict_proba(model, X_va).argmax(1)

    mdir = model_dir(set_name)
    mdir.mkdir(parents=True, exist_ok=True)
    model.save(mdir / f"model_{set_name}_mlp.keras")
    config = {
        "model": f"Model {set_name}: " + ("MediaPipe + MobileNetV3 + MLP" if set_name == "B" else "MediaPipe + MLP"),
        "feature_set": set_name, "input_dim": int(X_tr.shape[1]), "classes": CLASSES,
        "transformer": str((fe.MODEL_DIR / f"set_{set_name}_transformer.joblib").relative_to(LAB)),
        "params": params, "epochs_trained": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "val_accuracy": round(float(accuracy_score(y_va, val_pred)), 4),
        "val_macro_f1": round(float(f1_score(y_va, val_pred, average="macro")), 4),
        "val_macro_f1_over_seeds": seed_scores,
        "n_params": int(model.count_params()), "tensorflow_version": tf.__version__,
    }
    with open(mdir / f"model_{set_name}_config.json", "w") as f:
        json.dump(config, f, indent=2)
    odir = out_dir(set_name)
    odir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(odir / "training_history.csv", index_label="epoch")
    plot_history(history, odir / "training_curves.png", set_name)
    print(f"Saved {mdir / f'model_{set_name}_mlp.keras'}: val acc {config['val_accuracy']}, "
          f"val macro-F1 {config['val_macro_f1']} (seeds: {seed_scores})")
    return model, config


def load_model(set_name="B"):
    return keras.models.load_model(model_dir(set_name) / f"model_{set_name}_mlp.keras")


# --------------------------------------------------------------------------
# 5. Image-based evaluation (test split, unseen participants)
# --------------------------------------------------------------------------
def metrics_dict(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    yb, pb = (np.asarray(y) != 0), (np.asarray(pred) != 0)      # good vs any bad posture
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f, 4),
            "precision_weighted": round(pw, 4), "recall_weighted": round(rw, 4), "f1_weighted": round(fw, 4),
            "binary_good_vs_bad_accuracy": round(accuracy_score(yb, pb), 4)}


def inference_speed(model, input_dim, n=200):
    """Latency of the MLP alone for one frame (what the app pays per frame on top of feature extraction)."""
    x = np.random.default_rng(0).normal(size=(1, input_dim)).astype("float32")
    fn = tf.function(lambda t: model(t, training=False))
    fn(x)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(x).numpy()
    single = (time.perf_counter() - t0) / n * 1000
    xb = np.repeat(x, 256, axis=0)
    fn(xb)
    t0 = time.perf_counter()
    for _ in range(20):
        fn(xb).numpy()
    batch = (time.perf_counter() - t0) / (20 * 256) * 1000
    return {"mlp_ms_per_frame_batch1": round(single, 3), "mlp_ms_per_image_batch256": round(batch, 4)}


def noise_stability(model, X, sigmas=(0.05, 0.1, 0.2), n_repeats=20, seed=SEED):
    """
    Prediction stability on images: add small Gaussian noise to the (standardised) features, like
    the jitter between consecutive webcam frames, and measure how often the predicted class stays the same.
    """
    rng = np.random.default_rng(seed)
    base = predict_proba(model, X).argmax(1)
    out = {}
    for s in sigmas:
        same = [(predict_proba(model, X + rng.normal(0, s, X.shape).astype("float32")).argmax(1) == base).mean()
                for _ in range(n_repeats)]
        out[f"agreement_sigma_{s}"] = round(float(np.mean(same)), 4)
    return out


def evaluate(set_name="B", split="test"):
    model = load_model(set_name)
    X, y, people, ids = load_split(set_name, split)
    probs = predict_proba(model, X)
    pred = probs.argmax(1)

    result = {"model": f"Model {set_name}", "split": split, "n_images": int(len(y)),
              "participants": sorted(set(people)), **metrics_dict(y, pred),
              "per_class": classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0),
              "confusion_matrix": confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist(),
              "per_participant": {p: metrics_dict(y[people == p], pred[people == p]) for p in sorted(set(people))},
              "speed": inference_speed(model, X.shape[1]),
              "stability": noise_stability(model, X),
              "n_params": int(model.count_params()),
              "model_file_kb": round((model_dir(set_name) / f"model_{set_name}_mlp.keras").stat().st_size / 1024, 1)}

    odir = out_dir(set_name)
    odir.mkdir(parents=True, exist_ok=True)
    with open(odir / f"evaluation_{split}.json", "w") as f:
        json.dump(result, f, indent=2)
    preds = pd.DataFrame({"image_id": ids, "participant_id": people, "true": [CLASSES[i] for i in y],
                          "pred": [CLASSES[i] for i in pred], "correct": y == pred})
    for i, c in enumerate(CLASSES):
        preds[f"p_{c}"] = probs[:, i].round(4)
    preds.to_csv(odir / f"predictions_{split}.csv", index=False)
    plot_confusion(result["confusion_matrix"], odir / f"confusion_matrix_{split}.png", f"Model {set_name} ({split})")

    print(f"Model {set_name} on {split} ({len(y)} images, people {result['participants']}):")
    print(f"  accuracy {result['accuracy']}  precision {result['precision_macro']}  "
          f"recall {result['recall_macro']}  macro-F1 {result['f1_macro']}")
    print(classification_report(y, pred, target_names=CLASSES, zero_division=0))
    print("  per participant:", {p: v["accuracy"] for p, v in result["per_participant"].items()})
    print("  speed:", result["speed"], " stability:", result["stability"])
    return result


# --------------------------------------------------------------------------
# 6. Figures
# --------------------------------------------------------------------------
def plot_history(history, path, set_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history["loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title(f"Model {set_name} loss")
    ax[1].plot(history["accuracy"], label="train")
    ax[1].plot(history["val_accuracy"], label="val")
    ax[1].set_title(f"Model {set_name} accuracy")
    best = int(np.argmin(history["val_loss"]))
    for a in ax:
        a.axvline(best, ls=":", color="grey", lw=0.8)
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["tune", "train", "evaluate", "all"])
    ap.add_argument("--set", default="B", choices=["A", "B"], help="feature set (B = Model B)")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    if not (fe.MODEL_DIR / f"set_{a.set}_transformer.joblib").exists():
        sys.exit("Missing saved scaler/PCA. Run: python feature_engineering/feature_engineering.py")
    if a.step in ("tune", "all"):
        tune(a.set, a.trials)
    if a.step in ("train", "all"):
        train(a.set)
    if a.step in ("evaluate", "all"):
        evaluate(a.set, a.split)


if __name__ == "__main__":
    main()
