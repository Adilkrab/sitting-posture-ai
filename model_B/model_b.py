"""Model B MLP. Train from the prepared features or evaluate the released checkpoint."""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "feature_engineering"))

# Import the shared TensorFlow implementation before sklearn on macOS.
import posture_mlp  # noqa: E402

# isort: split
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, precision_recall_fscore_support  # noqa: E402

import feature_engineering as fe  # noqa: E402

CLASSES = fe.CLASSES
N_CLASSES = len(CLASSES)
SEED = posture_mlp.SEED
MAX_EPOCHS = posture_mlp.MAX_EPOCHS
PATIENCE = posture_mlp.PATIENCE
set_seed = posture_mlp.set_seed


def build_mlp(input_dim, n_classes=N_CLASSES, hidden_units=(128, 64), dropout=0.3, l2=1e-3,
              lr=1e-3, input_noise=0.1, batch_norm=True, **kwargs):
    """Build Model B for prepared inputs. The released model uses 155 columns."""
    return posture_mlp.build_mlp(
        "B", input_dim, n_classes, hidden_units=hidden_units, dropout=dropout, l2=l2,
        lr=lr, input_noise=input_noise, batch_norm=batch_norm, **kwargs
    )


def fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED, verbose=0):
    """Fit Model B and return its best validation-loss checkpoint and training history."""
    return posture_mlp.fit_mlp(build_mlp, X_tr, y_tr, X_va, y_va, params, seed, verbose)


def metrics_dict(y, pred):
    """Report macro and weighted scores and binary good-versus-bad accuracy."""
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    yb, pb = (np.asarray(y) != 0), (np.asarray(pred) != 0)      # good vs any bad posture
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f, 4),
            "precision_weighted": round(pw, 4), "recall_weighted": round(rw, 4), "f1_weighted": round(fw, 4),
            "binary_good_vs_bad_accuracy": round(accuracy_score(yb, pb), 4)}


def plot_history(history, path, set_name):
    """Plot training and validation curves with the minimum validation loss marked."""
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
    """Plot counts with true classes on rows and predicted classes on columns."""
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
