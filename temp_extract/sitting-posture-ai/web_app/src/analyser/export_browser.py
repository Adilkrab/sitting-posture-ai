"""Export trusted E4 artifacts for browser inference. Run from any directory."""

import json
from pathlib import Path

from model_a import CLASSES, FEATURES, MODEL_DIR, load_transformer, verify_bundle


def main():
    """Export the saved medians, scaler and both dense layers for browser inference."""
    verify_bundle()
    from keras.models import load_model  # noqa: I001 (TensorFlow first)
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    transformer = load_transformer()
    scaler = transformer["scaler"]
    if (
        not isinstance(scaler, StandardScaler)
        or not scaler.with_mean
        or not scaler.with_std
    ):
        raise ValueError("Unexpected transformer")
    model = load_model(MODEL_DIR / "model_A_mlp.keras", compile=False, safe_mode=True)
    architecture = [(type(layer).__name__, layer.name) for layer in model.layers]
    if architecture != [
        ("InputLayer", "mediapipe_features"), ("GaussianNoise", "gaussian_noise"),
        ("Dense", "dense_0"), ("Activation", "relu_0"), ("Dropout", "dropout_0"),
        ("Dense", "probs"),
    ]:
        raise ValueError("Unexpected checkpoint architecture")
    medians = np.array([transformer["medians"][name] for name in FEATURES])
    hidden_weights, hidden_bias = model.get_layer("dense_0").get_weights()
    output_weights, output_bias = model.get_layer("probs").get_weights()
    bundle = dict(
        features=list(FEATURES), classes=list(CLASSES), medians=medians.tolist(),
        mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
        hiddenWeights=hidden_weights.tolist(), hiddenBias=hidden_bias.tolist(),
        outputWeights=output_weights.tolist(), outputBias=output_bias.tolist(),
    )
    path = Path(__file__).with_name("model-a-browser.json")
    path.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
