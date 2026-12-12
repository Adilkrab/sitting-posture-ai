"""
Model B prediction: reusable functions for the real-time app (Jesse), video-based testing
and the final model comparison (Weiming).

    import sys; sys.path.insert(0, "model_B")
    import predict_b

    predictor = predict_b.ModelBPredictor()          # loads MLP + scaler/PCA + MediaPipe + MobileNetV3
    smoother = predict_b.TemporalSmoother(alpha=0.3)

    result = predictor.predict_frame(frame_bgr)       # one OpenCV frame
    if result["person_found"]:
        label, probs = smoother.update(result["probs"])
    else:
        smoother.missed()

    report = predict_b.evaluate_video("clip.mp4", true_label="slouching", predictor=predictor)

Pipeline for one frame (identical to training):
    frame -> MediaPipe features  -> fe.transform_live (train medians, scaler)            -> 66
          -> MobileNetV3-Small 576-d (pretrained ImageNet) -> scaler -> PCA 90% variance -> 95
          -> concatenate (161) -> MLP -> 4 class probabilities

Needs: tensorflow, opencv, scikit-learn and mediapipe>=0.10.9,<0.10.15 (Python 3.10-3.12) for frames.
predict_features() works without MediaPipe.
"""

import argparse
import json
import sys
import time
from pathlib import Path

# TensorFlow before scikit-learn (the other order deadlocks on macOS)
import tensorflow as tf
from tensorflow import keras

import cv2
import joblib
import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parent.parent
for p in (LAB, LAB / "feature_engineering", LAB / "mediapipe_group"):
    sys.path.insert(0, str(p))
import feature_engineering as fe  # noqa: E402

CLASSES = fe.CLASSES


class ModelBPredictor:
    """Frame / feature -> posture probabilities. Load once, call every frame."""

    def __init__(self, set_name="B", model_path=None, extractor_path=None, use_mediapipe=True):
        self.set_name = set_name
        mdir = LAB / "models" / f"model_{set_name}"
        model_path = Path(model_path or mdir / f"model_{set_name}_mlp.keras")
        self.config = json.load(open(model_path.with_name(f"model_{set_name}_config.json")))
        self.model = keras.models.load_model(model_path)
        self._mlp = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)
        if set_name not in fe._loaded:      # same saved scaler/PCA that fe.transform_live() uses
            fe._loaded[set_name] = joblib.load(fe.MODEL_DIR / f"set_{set_name}_transformer.joblib")
        self.transformer = fe._loaded[set_name]

        self.extractor = None
        if set_name == "B":
            self.extractor = self._load_extractor(extractor_path)

        self.pose = None
        if use_mediapipe:
            import mediapipe_preprocessing as mpp
            self.mpp = mpp
            self.pose = mpp.create_pose_detector(static_image_mode=False)   # tracking mode for video
        self._mlp(np.zeros((1, self.config["input_dim"]), "float32"))     # warm-up

    def _load_extractor(self, extractor_path):
        import posture_mobilenet as pm
        self.pm = pm
        kind = self.transformer.get("mobilenet_kind", "pretrained")
        path = Path(extractor_path or LAB / "models" / f"mnv3_{kind}_extractor.keras")
        if path.exists():
            model = pm.load_extractor(str(path))
        elif kind == "pretrained":
            # frozen ImageNet MobileNetV3-Small + avg pooling: rebuilt exactly, no training involved
            model = pm.build_pretrained_extractor()
        else:
            raise FileNotFoundError(f"Fine-tuned extractor not found: {path} (get it from the MobileNet team)")
        fn = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
        fn(np.zeros((1, pm.IMG_SIZE, pm.IMG_SIZE, 3), "float32"))           # warm-up
        return fn

    # ---- features -> prediction (no MediaPipe needed) -------------------
    def transform(self, mediapipe_features, mobilenet_vector=None):
        return fe.transform_live(self.set_name, mediapipe_features, mobilenet_vector)

    def predict_features(self, mediapipe_features, mobilenet_vector=None):
        """Raw MediaPipe feature dict (+ raw 576-d MobileNet vector for Set B) -> probabilities (4,)."""
        return self._mlp(self.transform(mediapipe_features, mobilenet_vector)).numpy()[0]

    def predict_processed(self, X):
        """Already-transformed rows (e.g. set_B_test.csv features) -> probabilities (n, 4)."""
        return self.model.predict(np.asarray(X, "float32"), verbose=0, batch_size=256)

    # ---- frame -> prediction --------------------------------------------
    def mobilenet_vector(self, frame_bgr):
        return self.extractor(self.pm.preprocess_bgr(frame_bgr)[None, ...]).numpy()[0]

    def predict_frame(self, frame_bgr):
        """
        Returns dict: person_found, label, confidence, probs, timings_ms, pose_landmarks.
        label/probs are None when MediaPipe finds no person (the model is never guessed in that case).
        """
        if self.pose is None:
            raise RuntimeError("Created with use_mediapipe=False; use predict_features() instead")
        t0 = time.perf_counter()
        feats, meta = self.mpp.extract_features_from_image(frame_bgr, pose=self.pose)
        t1 = time.perf_counter()
        out = {"person_found": feats is not None, "label": None, "confidence": None, "probs": None,
               "pose_landmarks": meta.get("pose_landmarks"),
               "timings_ms": {"mediapipe": (t1 - t0) * 1000}}
        if feats is None:
            out["timings_ms"]["total"] = (t1 - t0) * 1000
            return out
        vec = self.mobilenet_vector(frame_bgr) if self.set_name == "B" else None
        t2 = time.perf_counter()
        probs = self._mlp(self.transform(feats, vec)).numpy()[0]
        t3 = time.perf_counter()
        out.update(label=CLASSES[int(probs.argmax())], confidence=float(probs.max()), probs=probs)
        out["timings_ms"].update(mobilenet=(t2 - t1) * 1000, transform_mlp=(t3 - t2) * 1000, total=(t3 - t0) * 1000)
        return out

    def close(self):
        if self.pose is not None:
            self.pose.close()


class TemporalSmoother:
    """
    Exponential moving average over class probabilities, so the label does not flicker frame to frame.
    alpha = weight of the newest frame (lower = smoother but slower to react).
    After `reset_after` frames without a person the history is cleared.
    """

    def __init__(self, alpha=0.3, reset_after=15):
        self.alpha, self.reset_after = alpha, reset_after
        self.state, self.n_missed = None, 0

    def update(self, probs):
        probs = np.asarray(probs, dtype=float)
        self.state = probs if self.state is None else self.alpha * probs + (1 - self.alpha) * self.state
        self.n_missed = 0
        return CLASSES[int(self.state.argmax())], self.state

    def missed(self):
        self.n_missed += 1
        if self.n_missed >= self.reset_after:
            self.state = None
        return None if self.state is None else CLASSES[int(self.state.argmax())]


def _flip_rate(labels):
    labels = [x for x in labels if x is not None]
    if len(labels) < 2:
        return None
    return round(float(np.mean([a != b for a, b in zip(labels[:-1], labels[1:])])), 4)


def _reaction_time(df, col, fps):
    """Seconds after each true posture change until `col` first shows the new posture (NaN if never)."""
    lags, truth = [], df["true"].tolist()
    for k in range(1, len(df)):
        if truth[k] != truth[k - 1]:
            seg = df.iloc[k:][df["true"].iloc[k:] == truth[k]]
            seg = seg.iloc[:(seg["frame"].diff().fillna(1) != 1).values.argmax() or len(seg)]
            hit = seg.index[seg[col] == truth[k]]
            lags.append((df.loc[hit[0], "frame"] - df.loc[k, "frame"]) / fps if len(hit) else np.nan)
    return round(float(np.nanmean(lags)), 3) if lags and not np.all(np.isnan(lags)) else None


def evaluate_video(video_path, true_label=None, predictor=None, alpha=0.3, every_n=1, max_frames=None,
                   save_csv=None):
    """
    Video-based test: per-frame prediction, temporal smoothing, speed and stability.
      true_label : one posture held for the whole clip, or None. If <clip>.labels.csv exists
                   (columns frame,label) it gives a label per frame instead (clips that change posture).
      flip_rate  : share of consecutive frames whose predicted label changes (lower = more stable).
      reaction_s : seconds after a true posture change until the prediction shows it (labelled clips).
    """
    predictor = predictor or ModelBPredictor()
    smoother = TemporalSmoother(alpha)
    labels_csv = Path(video_path).with_suffix(".labels.csv")
    frame_truth = (pd.read_csv(labels_csv).set_index("frame")["label"].to_dict()
                   if labels_csv.exists() else None)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, i = [], -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % every_n:
            continue
        if max_frames and len(rows) >= max_frames:
            break
        r = predictor.predict_frame(frame)
        smooth = smoother.update(r["probs"])[0] if r["person_found"] else smoother.missed()
        rows.append({"frame": i, "time_s": round(i / fps_video, 3),
                     "true": frame_truth.get(i) if frame_truth else true_label,
                     "person_found": r["person_found"], "raw": r["label"], "smoothed": smooth,
                     "confidence": r["confidence"],
                     **{f"ms_{k}": round(v, 2) for k, v in r["timings_ms"].items()}})
    cap.release()
    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(save_csv, index=False)
    if df.empty:
        return {"video": str(video_path), "n_frames": 0}

    det = df[df["person_found"]]
    report = {
        "video": str(video_path), "true_label": "per-frame" if frame_truth else true_label,
        "n_frames": len(df), "detection_rate": round(float(df["person_found"].mean()), 4),
        "flip_rate_raw": _flip_rate(det["raw"].tolist()),
        "flip_rate_smoothed": _flip_rate(det["smoothed"].tolist()),
        "label_share_raw": det["raw"].value_counts(normalize=True).round(4).to_dict(),
        "mean_confidence": round(float(det["confidence"].mean()), 4) if len(det) else None,
        "ms_per_frame": {c[3:]: round(float(df[c].mean()), 2) for c in df.columns if c.startswith("ms_")},
    }
    report["pipeline_fps"] = round(1000 / report["ms_per_frame"]["total"], 1)
    lab = det[det["true"].notna()]
    if len(lab):
        report["accuracy_raw"] = round(float((lab["raw"] == lab["true"]).mean()), 4)
        report["accuracy_smoothed"] = round(float((lab["smoothed"] == lab["true"]).mean()), 4)
    if frame_truth:
        report["reaction_s_raw"] = _reaction_time(det.reset_index(drop=True), "raw", fps_video)
        report["reaction_s_smoothed"] = _reaction_time(det.reset_index(drop=True), "smoothed", fps_video)
    return report


def evaluate_videos(manifest_csv, out_dir=None, **kw):
    """manifest_csv columns: video_path, label (empty = per-frame labels file / unknown), optional condition."""
    out_dir = Path(out_dir or LAB / "outputs" / "model_B" / "video_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = kw.pop("predictor", None) or ModelBPredictor()
    reports = []
    for _, row in pd.read_csv(manifest_csv).iterrows():
        label = row.get("label")
        label = label if isinstance(label, str) and label else None
        rep = evaluate_video(row["video_path"], label, predictor,
                             save_csv=out_dir / f"{Path(row['video_path']).stem}_frames.csv", **kw)
        flat = {"clip": Path(row["video_path"]).stem, "condition": row.get("condition")}
        flat |= {k: v for k, v in rep.items() if not isinstance(v, dict) and k != "video"}
        flat |= {f"ms_{k}": v for k, v in rep.get("ms_per_frame", {}).items()}
        reports.append(flat)
        print(flat)
    df = pd.DataFrame(reports)
    df.to_csv(out_dir / "video_results.csv", index=False)
    return df


def run_webcam(camera=0, alpha=0.3):
    """Minimal live demo / sanity check (the full app with recommendations is built separately)."""
    predictor, smoother = ModelBPredictor(), TemporalSmoother(alpha)
    cap = cv2.VideoCapture(camera)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = predictor.predict_frame(frame)
            if r["person_found"]:
                label, probs = smoother.update(r["probs"])
                frame = predictor.mpp.draw_pose_overlay(frame, r["pose_landmarks"])
                text = f"{label} ({probs.max():.2f})  {1000 / r['timings_ms']['total']:.0f} FPS"
            else:
                smoother.missed()
                text = "no person detected"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Model B (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        predictor.close()


def main():
    ap = argparse.ArgumentParser(description="Model B predictions")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("image")
    s.add_argument("paths", nargs="+")
    s = sub.add_parser("video")
    s.add_argument("path")
    s.add_argument("--label", choices=CLASSES)
    s.add_argument("--alpha", type=float, default=0.3)
    s = sub.add_parser("videos", help="CSV with columns video_path,label")
    s.add_argument("manifest")
    s = sub.add_parser("webcam")
    s.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()

    if a.cmd == "image":
        predictor = ModelBPredictor()
        predictor.pose = predictor.mpp.create_pose_detector(static_image_mode=True)   # single photos
        for p in a.paths:
            r = predictor.predict_frame(cv2.imread(p))
            print(p, r["label"], None if r["probs"] is None else dict(zip(CLASSES, r["probs"].round(3))))
    elif a.cmd == "video":
        print(json.dumps(evaluate_video(a.path, a.label, alpha=a.alpha), indent=2))
    elif a.cmd == "videos":
        evaluate_videos(a.manifest)
    else:
        run_webcam(a.camera)


if __name__ == "__main__":
    main()
