"""Model B MLP. Train from the prepared features or evaluate the released checkpoint."""
import random
import sys
from pathlib import Path

# Load TensorFlow before sklearn to avoid OpenMP conflicts on macOS.
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# isort: split
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "feature_engineering"))
import feature_engineering as fe  # noqa: E402

CLASSES = fe.CLASSES
N_CLASSES = len(CLASSES)
SEED = 42
MAX_EPOCHS = 300
PATIENCE = 25


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_mlp(input_dim, n_classes=N_CLASSES, hidden_units=(128, 64), dropout=0.3, l2=1e-3,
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




def metrics_dict(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    yb, pb = (np.asarray(y) != 0), (np.asarray(pred) != 0)      # good vs any bad posture
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f, 4),
            "precision_weighted": round(pw, 4), "recall_weighted": round(rw, 4), "f1_weighted": round(fw, 4),
            "binary_good_vs_bad_accuracy": round(accuracy_score(yb, pb), 4)}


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
if __name__ == "__main__":
    from model_B.workflow import main
    main("B", fit_mlp)
