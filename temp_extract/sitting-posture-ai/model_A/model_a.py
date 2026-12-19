"""Model A MLP. Train from the prepared features or evaluate the released checkpoint."""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "feature_engineering"))

# Import the shared TensorFlow implementation before sklearn on macOS.
import posture_mlp  # noqa: E402

# isort: split
import feature_engineering as fe  # noqa: E402

CLASSES = fe.CLASSES
N_CLASSES = len(CLASSES)
SEED = posture_mlp.SEED
MAX_EPOCHS = posture_mlp.MAX_EPOCHS
PATIENCE = posture_mlp.PATIENCE
set_seed = posture_mlp.set_seed


def build_mlp(input_dim, n_classes=N_CLASSES, hidden_units=(128, 64), dropout=0.3, l2=1e-3,
              lr=1e-3, input_noise=0.1, batch_norm=True, **kwargs):
    """Build Model A for prepared inputs. The released model uses 21 columns."""
    return posture_mlp.build_mlp(
        "A", input_dim, n_classes, hidden_units=hidden_units, dropout=dropout, l2=l2,
        lr=lr, input_noise=input_noise, batch_norm=batch_norm, **kwargs
    )


def fit_mlp(X_tr, y_tr, X_va, y_va, params, seed=SEED, verbose=0):
    """Fit Model A and return its best validation-loss checkpoint and training history."""
    return posture_mlp.fit_mlp(build_mlp, X_tr, y_tr, X_va, y_va, params, seed, verbose)


if __name__ == "__main__":
    from model_B.workflow import main
    main("A", fit_mlp)
