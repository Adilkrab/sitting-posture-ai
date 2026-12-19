"""Shared Keras network and training schedule for both E4 classifiers."""
import random

from tensorflow import keras
from tensorflow.keras import layers, regularizers

# isort: split
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
MAX_EPOCHS = 300
PATIENCE = 25


def set_seed(seed: int = SEED) -> None:
    """Reset Python, NumPy and Keras RNGs before building the network."""
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_mlp(
    variant: str, input_dim: int, n_classes: int, hidden_units: tuple[int, ...] | list[int] = (128, 64),
    dropout: float = 0.3, l2: float = 1e-3, lr: float = 1e-3, input_noise: float = 0.1,
    batch_norm: bool = True, **_
) -> keras.Model:
    """Build the shared dense classifier with the original release layer names.

    Hidden widths and regularization come from the selected JSON configuration.
    The browser exporter depends on A's explicit input, activation and dropout names.
    """
    if variant not in ("A", "B"):
        raise ValueError(f"Unknown model {variant}")
    pose_only = variant == "A"
    inp = keras.Input((input_dim,), name="mediapipe_features" if pose_only else "features")
    x = layers.GaussianNoise(input_noise)(inp) if input_noise > 0 else inp   # only active in training
    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}" if pose_only else None)(x)
        x = layers.Dropout(dropout, name=f"dropout_{i}" if pose_only else None)(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inp, out, name="model_A_mlp" if pose_only else "posture_mlp")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def fit_mlp(builder, X_tr, y_tr, X_va, y_va, params, seed=SEED, verbose=0):
    """Train with balanced class weights + early stopping on val loss (best weights restored)."""
    set_seed(seed)
    model = builder(X_tr.shape[1], **params)
    weights = compute_class_weight("balanced", classes=np.arange(model.output_shape[-1]), y=y_tr)
    history = model.fit(
        X_tr, y_tr, validation_data=(X_va, y_va), epochs=MAX_EPOCHS,
        batch_size=params["batch_size"], class_weight=dict(enumerate(weights)), verbose=verbose,
        callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=10, min_lr=1e-5)])
    return model, history.history
