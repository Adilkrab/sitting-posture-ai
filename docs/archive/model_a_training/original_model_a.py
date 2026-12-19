"""
Model A: MediaPipe (Method 1) + MLP
===================================

Input  : Set A from feature_engineering/ (66 standardised MediaPipe geometric features + landmarks)
Output : 4 classes -> good, side_lean, slouching, slumping

Steps (run all with `python model_A/model_a.py all`):
  1. tune   random hyper-parameter search, scored with leave-participants-out CV inside the TRAIN split.
            The median imputation / scaler are re-fitted inside every fold, so the held-out fold never leaks into them.
  2. train  final MLP trained on the 8 train participants, early-stopped on the 2 val participants.
  The test participants are not used here (evaluation and comparison are separate steps).

Same split, CV folds, search space and training settings as model_B/model_b.py, so only the input features differ.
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

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "feature_engineering"))
import feature_engineering as fe  # noqa: E402

SET_NAME = "A"
CLASSES = fe.CLASSES                 # ['good', 'side_lean', 'slouching', 'slumping']
SEED = 42

MODEL_DIR = LAB / "models" / "model_A"
OUT_DIR = LAB / "outputs" / "model_A"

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
N_TRIALS = 40
N_FOLDS = 4
MAX_EPOCHS = 300
PATIENCE = 25
N_SEED_CHECK = 5


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def load_split(split):
    """X, y (0..3), participant ids for one split of Set A (already scaled by feature engineering)."""
    return fe.load_set(SET_NAME, split)


def cv_folds(n_splits=N_FOLDS):
    """
    Leave-participants-out folds inside the TRAIN participants only (val/test are never used).
    Set A is rebuilt for every fold, so the medians / scaler are fitted on that fold's training people only.
    """
    info, mp, _, _ = fe.load_data()
    train_info = info[info["split"] == "train"].reset_index(drop=True)
    people = train_info["participant_id"].values

    folds = []
    for _, va_idx in GroupKFold(n_splits=n_splits).split(train_info, groups=people):
        fold = train_info.copy()
        fold["split"] = "train"
        fold.loc[va_idx, "split"] = "val"
        data, _ = fe.build_set(fold, mp)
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
    inp = keras.Input((input_dim,), name="mediapipe_features")
    x = layers.GaussianNoise(input_noise)(inp) if input_noise > 0 else inp   # only active in training
    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        x = layers.Dropout(dropout, name=f"dropout_{i}")(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inp, out, name="model_A_mlp")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED, verbose=0):
    """Train with balanced class weights + early stopping on val loss (best weights restored)."""
    set_seed(seed)
    model = build_mlp(X_tr.shape[1], **params)
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    history = model.fit(
        X_tr, y_tr, validation_data=(X_va, y_va), epochs=MAX_EPOCHS,
        batch_size=params["batch_size"], class_weight=dict(enumerate(weights)), verbose=verbose,
        callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=10, min_lr=1e-5)])
    return model, history.history


def macro_f1(model, X, y):
    pred = model.predict(X, verbose=0, batch_size=256).argmax(1)
    return f1_score(y, pred, average="macro")


# --------------------------------------------------------------------------
# 3. Hyper-parameter tuning
# --------------------------------------------------------------------------
def sample_params(rng):
    return {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}


def tune(n_trials=N_TRIALS, n_splits=N_FOLDS, seed=SEED):
    """Random search; each trial = mean macro-F1 over leave-participants-out folds of the train split."""
    folds = cv_folds(n_splits)
    print(f"Tuning Model A: {n_trials} trials x {len(folds)} folds "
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
        scores, best_epochs = [], []
        for f in folds:
            model, hist = fit_mlp(f["X_tr"], f["y_tr"], f["X_va"], f["y_va"], params)
            scores.append(macro_f1(model, f["X_va"], f["y_va"]))
            best_epochs.append(int(np.argmin(hist["val_loss"])) + 1)
            keras.backend.clear_session()
        rows.append({"trial": i,
                     **{k: json.dumps(v) if isinstance(v, list) else v for k, v in params.items()},
                     "cv_macro_f1_mean": round(float(np.mean(scores)), 4),
                     "cv_macro_f1_std": round(float(np.std(scores)), 4),
                     "fold_scores": json.dumps([round(s, 4) for s in scores]),
                     "mean_best_epoch": float(np.mean(best_epochs)),
                     "seconds": round(time.time() - t0, 1)})
        print(f"[{i + 1:2d}/{len(trials)}] CV F1 {rows[-1]['cv_macro_f1_mean']:.4f} "
              f"± {rows[-1]['cv_macro_f1_std']:.4f}  {params}")

    results = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_DIR / "tuning_results.csv", index=False)
    best = trials[int(results.iloc[0]["trial"])]
    with open(OUT_DIR / "best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    print("Best params:", best)
    return best, results


# --------------------------------------------------------------------------
# 4. Final training
# --------------------------------------------------------------------------
def load_best_params():
    path = OUT_DIR / "best_params.json"
    if not path.exists():
        print("No best_params.json found (run `tune` first); using DEFAULT_PARAMS.")
        return dict(DEFAULT_PARAMS)
    return json.load(open(path))


def train(params=None, n_seed_check=N_SEED_CHECK):
    params = params or load_best_params()
    X_tr, y_tr, _ = load_split("train")
    X_va, y_va, _ = load_split("val")

    # seed check: how much does the val score move with the random initialisation alone?
    seed_scores = []
    for s in range(n_seed_check):
        m, _ = fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED + s)
        seed_scores.append(round(float(macro_f1(m, X_va, y_va)), 4))
        keras.backend.clear_session()

    model, history = fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED)
    val_pred = model.predict(X_va, verbose=0).argmax(1)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "model_A_mlp.keras")
    config = {
        "model": "Model A: MediaPipe + MLP",
        "feature_set": SET_NAME, "input_dim": int(X_tr.shape[1]), "classes": CLASSES,
        "transformer": str((fe.MODEL_DIR / "set_A_transformer.joblib").relative_to(LAB)),
        "params": params, "epochs_trained": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "val_accuracy": round(float(accuracy_score(y_va, val_pred)), 4),
        "val_macro_f1": round(float(f1_score(y_va, val_pred, average="macro")), 4),
        "val_macro_f1_over_seeds": seed_scores,
        "n_params": int(model.count_params()), "tensorflow_version": tf.__version__,
    }
    with open(MODEL_DIR / "model_A_config.json", "w") as f:
        json.dump(config, f, indent=2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(OUT_DIR / "training_history.csv", index_label="epoch")
    plot_history(history, OUT_DIR / "training_curves.png")
    print(f"Saved {MODEL_DIR / 'model_A_mlp.keras'}: val acc {config['val_accuracy']}, "
          f"val macro-F1 {config['val_macro_f1']} (seeds: {seed_scores})")
    return model, config


def load_model():
    return keras.models.load_model(MODEL_DIR / "model_A_mlp.keras")


# --------------------------------------------------------------------------
# 5. Figures
# --------------------------------------------------------------------------
def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history["loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Model A loss")
    ax[1].plot(history["accuracy"], label="train")
    ax[1].plot(history["val_accuracy"], label="val")
    ax[1].set_title("Model A accuracy")
    best = int(np.argmin(history["val_loss"]))
    for a in ax:
        a.axvline(best, ls=":", color="grey", lw=0.8)
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["tune", "train", "all"])
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    a = ap.parse_args()
    if not (fe.OUT_DIR / "set_A_train.csv").exists():
        sys.exit("Missing Set A. Run: python feature_engineering/feature_engineering.py")
    if a.step in ("tune", "all"):
        tune(a.trials)
    if a.step in ("train", "all"):
        train()


if __name__ == "__main__":
    main()
