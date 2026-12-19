"""Check both released bundles against independently prepared test features."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import predict_b  # noqa: E402  (imports TensorFlow first)

fe = predict_b.fe


def main(set_name="B", split="test"):
    """Compare offline and live feature predictions on the same held-out image IDs."""
    pred = predict_b.PosturePredictor(set_name, use_mediapipe=False)
    data = pd.read_csv(fe.OUT_DIR / f"set_{set_name}_{split}.csv")
    feats = [c for c in data.columns if c not in fe.INFO_COLS]
    offline = pred.predict_processed(data[feats].values)

    mp = pd.read_csv(fe.MEDIAPIPE_CSV).set_index("image_id")
    mnv = pd.read_csv(fe.MOBILENET_PRE_CSV).set_index("image_id")
    mnv_cols = [c for c in mnv.columns if c.startswith("mnv3")]
    live = np.stack([pred.predict_features(mp.loc[i].to_dict(),
                                           mnv.loc[i, mnv_cols].values if set_name == "B" else None)
                     for i in data["image_id"]])

    diff = np.abs(live - offline).max()
    same = (live.argmax(1) == offline.argmax(1)).mean()
    print(f"{len(data)} {split} images: max prob difference {diff:.2e}, same label {same:.1%}")
    assert diff < 1e-4 and same == 1.0, "live path does not match offline predictions"

    print("OK")


if __name__ == "__main__":
    for name in "AB":
        print("Model", name)
        main(name)
