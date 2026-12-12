"""
Checks that the real-time path gives the same answer as the offline evaluation.

For every test image it takes the RAW MediaPipe features (mediapipe_features.csv) and the RAW
576-d MobileNetV3 vector (mobilenet_pretrained_features.csv), runs them through
ModelBPredictor.predict_features() (the code the webcam app uses after feature extraction),
and compares with the predictions on the pre-processed set_B_test.csv rows.
Also times the MobileNetV3 extractor + MLP on a dummy frame. MediaPipe is not needed.

    python model_B/check_live_path.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict_b  # noqa: E402  (imports TensorFlow first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

fe = predict_b.fe


def main(set_name="B", split="test"):
    pred = predict_b.ModelBPredictor(set_name, use_mediapipe=False)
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

    if set_name == "B":
        frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        pred.mobilenet_vector(frame)
        t0 = time.perf_counter()
        for _ in range(30):
            vec = pred.mobilenet_vector(frame)
        t1 = time.perf_counter()
        row = mp.iloc[0].to_dict()
        for _ in range(30):
            pred._mlp(pred.transform(row, vec)).numpy()
        t2 = time.perf_counter()
        print(f"MobileNetV3 extractor: {(t1 - t0) / 30 * 1000:.1f} ms/frame, "
              f"scaler+PCA+MLP: {(t2 - t1) / 30 * 1000:.2f} ms/frame (+ MediaPipe, not measured here)")
    print("OK")


if __name__ == "__main__":
    main(*sys.argv[1:])
