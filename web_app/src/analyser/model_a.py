"""Run the released E4 Model A checkpoint on its training-time geometric features."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
CLASSES = ("good", "side_lean", "slouching", "slumping")
FEATURES = (
    "shoulder_width_norm", "shoulder_midpoint_x", "shoulder_midpoint_y",
    "nose_to_shoulder_y", "eye_to_shoulder_y", "ear_to_shoulder_y",
    "nose_to_shoulder_z", "eye_to_shoulder_width_ratio",
    "ear_to_shoulder_width_ratio", "nose_x_offset", "abs_nose_x_offset",
    "eye_x_offset", "shoulder_y_asymmetry", "shoulder_tilt_deg",
    "abs_shoulder_tilt_deg", "head_roll_deg", "abs_head_roll_deg",
    "neck_lean_deg", "abs_neck_lean_deg", "face_vertical_span", "head_pitch_ratio",
)


def verify_bundle():
    """Verify model identity, class order and artifact hashes before loading a trusted checkpoint."""
    config = json.loads((MODEL_DIR / "model_A_config.json").read_text(encoding="utf-8"))
    if (
        config["experiment"] != "E4" or config["mode"] != "geometric"
        or config["input_dim"] != len(FEATURES) or tuple(config["classes"]) != CLASSES
    ):
        raise ValueError("Expected the released E4 Model A geometric checkpoint.")
    for filename in ("transformer.joblib", "model_A_mlp.keras"):
        digest = hashlib.sha256((MODEL_DIR / filename).read_bytes()).hexdigest()
        if digest != config["hashes"][filename]:
            raise ValueError(f"{filename} does not match model_A_config.json.")


def load_transformer():
    """Verify the ordered schema of a trusted pose transform. Joblib uses pickle."""
    import joblib

    bundle = joblib.load(MODEL_DIR / "transformer.joblib")
    transformer = bundle["mediapipe"]
    if (
        bundle["set"] != "A" or bundle["experiment"] != "E4"
        or tuple(bundle["classes"]) != CLASSES or tuple(bundle["features"]) != FEATURES
        or transformer["mode"] != "geometric" or tuple(transformer["columns"]) != FEATURES
    ):
        raise ValueError("The transformer’s feature or class order does not match the released model.")
    return transformer


def predict_csv(path):
    """Classify a CSV of raw geometric features using the packaged Model A transform and MLP."""
    verify_bundle()
    # Load TensorFlow before sklearn, as in the supplied training scripts.
    from tensorflow import keras  # noqa: I001 (TensorFlow first)
    import numpy as np
    import pandas as pd

    raw = pd.read_csv(path)
    missing = [column for column in FEATURES if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(missing)}")
    if raw.empty:
        raise ValueError("The feature CSV has no data rows.")
    features = raw.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise")
    features = features.replace([np.inf, -np.inf], np.nan)
    # No detected pose should not be classified as a median/default posture.
    detected = features.notna().any(axis=1)
    results = [{"class": None, "probabilities": None} for _ in range(len(features))]
    if not detected.any():
        return results

    transformer = load_transformer()
    features = features.loc[detected].fillna(transformer["medians"])
    if features.isna().any().any():
        raise ValueError("The saved medians could not fill all missing features.")
    scaler = transformer["scaler"]
    scaler_input = features if hasattr(scaler, "feature_names_in_") else features.to_numpy()
    inputs = scaler.transform(scaler_input).astype("float32")

    model = keras.models.load_model(MODEL_DIR / "model_A_mlp.keras", compile=False, safe_mode=True)
    if model.input_shape[-1] != len(FEATURES) or model.output_shape[-1] != len(CLASSES):
        raise ValueError("The checkpoint has unexpected input or output dimensions.")
    probabilities = model(inputs, training=False).numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("The checkpoint returned non-finite class probabilities.")
    for index, row in zip(np.flatnonzero(detected.to_numpy()), probabilities, strict=True):
        results[index] = {
            "class": CLASSES[int(row.argmax())],
            "probabilities": dict(zip(CLASSES, map(float, row), strict=True)),
        }
    return results


def main():
    """Dispatch bundle verification, feature listing or CSV classification."""
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("columns", help="Print the required CSV header.")
    command.add_parser("verify", help="Check the released artifact hashes without loading the transformer.")
    predict = command.add_parser("predict", help="Classify rows of raw geometric features.")
    predict.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "columns":
            csv.writer(sys.stdout).writerow(FEATURES)
        elif args.command == "verify":
            verify_bundle()
            print("E4 Model A artifact hashes match.")
        else:
            print(json.dumps(predict_csv(args.csv), indent=2))
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Model A: {error}\n")


if __name__ == "__main__":
    main()
