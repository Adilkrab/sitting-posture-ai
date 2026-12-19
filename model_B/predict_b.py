"""Shared Model A and B image, video and webcam prediction. Model B is the default."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

# TensorFlow before scikit-learn (the other order deadlocks on macOS)
import tensorflow as tf
from tensorflow import keras

# isort: split

import cv2
import joblib
import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parent.parent
for p in (LAB, LAB / "feature_engineering", LAB / "mediapipe_group"):
    sys.path.insert(0, str(p))
import feature_engineering as fe  # noqa: E402
from model_B.video_io import atomic_csv, select_videos  # noqa: E402

CLASSES = fe.CLASSES


class PosturePredictor:
    """Frame / feature -> posture probabilities. Load once, call every frame."""

    def __init__(self, set_name="B", use_mediapipe=True, *, bundle=None):
        self.set_name = set_name
        folder = Path(bundle) if bundle else LAB / "models" / f"model_{set_name}"
        self.config = json.loads((folder / f"model_{set_name}_config.json").read_text())
        model_path = folder / f"model_{set_name}_mlp.keras"
        transformer_path = folder / "transformer.joblib"
        for path in (model_path, transformer_path):
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.config["hashes"][path.name]:
                raise ValueError(f"Model bundle mismatch: {path.name}")
        t = self.transformer = joblib.load(transformer_path)
        if (self.config["experiment"] != "E4" or self.config["model"] != set_name or t["set"] != set_name or
                t["classes"] != CLASSES or self.config["classes"] != CLASSES or
                t["experiment"] != self.config["experiment"] or
                tuple(t["mediapipe"]["columns"]) != fe.GEOMETRIC or
                ("mobilenet" in t) != (set_name == "B")):
            raise ValueError("Wrong model, class order or geometric transformer")
        expected = list(fe.GEOMETRIC)
        if set_name == "B":
            if t["mobilenet_kind"] != "pretrained":
                raise ValueError("Model B requires the pretrained extractor")
            expected += fe.mobilenet_names(t["mobilenet"])
        if t["features"] != expected or len(expected) != self.config["input_dim"]:
            raise ValueError("Unexpected feature order or width")
        self.model = keras.models.load_model(model_path, compile=False)
        if self.model.input_shape[-1] != self.config["input_dim"]:
            raise ValueError("Model input dimension mismatch")
        self._mlp = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)

        self.extractor = None
        if set_name == "B" and use_mediapipe:
            self.extractor = self._load_extractor()

        self.pose = None
        if use_mediapipe:
            import mediapipe_preprocessing as mpp
            self.mpp = mpp
            self.pose = mpp.create_pose_detector(static_image_mode=False)   # tracking mode for video
        self._mlp(np.zeros((1, self.config["input_dim"]), "float32"))     # warm-up

    def _load_extractor(self):
        import posture_mobilenet as pm
        self.pm = pm
        model = pm.build_pretrained_extractor()
        fn = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
        fn(np.zeros((1, pm.IMG_SIZE, pm.IMG_SIZE, 3), "float32"))           # warm-up
        return fn

    # ---- features -> prediction (no MediaPipe needed) -------------------
    def transform(self, mediapipe_features, mobilenet_vector=None):
        """Prepare a single frame using the saved feature order and training statistics."""
        return fe.transform_live(self.set_name, mediapipe_features, mobilenet_vector, transformer=self.transformer)

    def predict_features(self, mediapipe_features, mobilenet_vector=None):
        """Raw MediaPipe feature dict (+ raw 576-d MobileNet vector for Set B) -> probabilities (4,)."""
        return self._mlp(self.transform(mediapipe_features, mobilenet_vector)).numpy()[0]

    def predict_processed(self, X):
        """Already-transformed rows (e.g. set_B_test.csv features) -> probabilities (n, 4)."""
        return self.model.predict(np.asarray(X, "float32"), verbose=0, batch_size=256)

    # ---- frame -> prediction --------------------------------------------
    def mobilenet_vector(self, frame_bgr):
        """Return the frozen 576-value Model B embedding for a BGR frame."""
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
        t2 = time.perf_counter() if self.set_name == "B" else t1
        probs = self._mlp(self.transform(feats, vec)).numpy()[0]
        t3 = time.perf_counter()
        out.update(label=CLASSES[int(probs.argmax())], confidence=float(probs.max()), probs=probs)
        out["timings_ms"].update(mobilenet=(t2 - t1) * 1000, transform_mlp=(t3 - t2) * 1000, total=(t3 - t0) * 1000)
        return out

    def close(self):
        """Release the MediaPipe detector if this predictor has a pose session."""
        if self.pose is not None:
            self.pose.close()


# Compatibility for scripts written against the original Model B interface.
ModelBPredictor = PosturePredictor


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
        """Blend probabilities with prior detections and return the winning label and smoothed vector."""
        probs = np.asarray(probs, dtype=float)
        self.state = probs if self.state is None else self.alpha * probs + (1 - self.alpha) * self.state
        self.n_missed = 0
        return CLASSES[int(self.state.argmax())], self.state

    def missed(self):
        """Return the previous label until consecutive misses clear the smoothing history."""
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
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if true_label is not None and true_label not in CLASSES:
        raise ValueError(f"Invalid video label: {true_label}")
    if not isinstance(every_n, int) or every_n < 1:
        raise ValueError("every_n must be a positive integer")
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames must be a positive integer")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be greater than 0 and at most 1")
    smoother = TemporalSmoother(alpha)
    labels_csv = video_path.with_suffix(".labels.csv")
    frame_truth = None
    if labels_csv.exists():
        labels = pd.read_csv(labels_csv)
        if (not {"frame", "label"}.issubset(labels.columns) or labels.empty
                or not labels.label.isin(CLASSES).all()):
            raise ValueError(f"Invalid per-frame label CSV: {labels_csv}")
        frames = pd.to_numeric(labels.frame, errors="raise")
        if (not np.isfinite(frames).all() or (frames < 0).any()
                or (frames % 1 != 0).any() or frames.duplicated().any()):
            raise ValueError(f"Invalid or duplicate frame numbers: {labels_csv}")
        frame_truth = labels.assign(frame=frames.astype(int)).set_index("frame")["label"].to_dict()
    owned_predictor = predictor is None
    cap = cv2.VideoCapture(str(video_path))
    rows, i = [], -1
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps_video) or fps_video <= 0:
            fps_video = 30.0
        predictor = PosturePredictor() if owned_predictor else predictor
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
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
        if not rows:
            raise RuntimeError(f"No decodable video frames: {video_path}")
    finally:
        try:
            cap.release()
        finally:
            if owned_predictor and predictor is not None:
                predictor.close()
    df = pd.DataFrame(rows)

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
    total_ms = report["ms_per_frame"]["total"]
    report["pipeline_fps"] = round(1000 / total_ms, 1) if total_ms > 0 else None
    lab = det[det["true"].notna()]
    if len(lab):
        report["accuracy_raw"] = round(float((lab["raw"] == lab["true"]).mean()), 4)
        report["accuracy_smoothed"] = round(float((lab["smoothed"] == lab["true"]).mean()), 4)
    if frame_truth:
        report["reaction_s_raw"] = _reaction_time(det.reset_index(drop=True), "raw", fps_video)
        report["reaction_s_smoothed"] = _reaction_time(det.reset_index(drop=True), "smoothed", fps_video)
    if save_csv:
        atomic_csv(df, save_csv)
    return report


def evaluate_videos(manifest_csv, out_dir=None, *, clips=None, **kw):
    """manifest_csv columns: video_path, label (empty = per-frame labels file / unknown), optional condition."""
    # Preflight the selected entries before loading models or writing results.
    manifest = select_videos(manifest_csv, clips)
    out_dir = Path(out_dir or LAB / "outputs" / "model_B" / "video_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = kw.pop("predictor", None)
    owned_predictor = predictor is None
    reports = []
    try:
        if owned_predictor:
            predictor = PosturePredictor()
        for _, row in manifest.iterrows():
            label = row["label"] or None
            rep = evaluate_video(row["video_path"], label, predictor,
                                 save_csv=out_dir / f"{Path(row['video_path']).stem}_frames.csv", **kw)
            flat = {"clip": Path(row["video_path"]).stem, "condition": row.get("condition")}
            flat |= {k: v for k, v in rep.items() if not isinstance(v, dict) and k != "video"}
            flat |= {f"ms_{k}": v for k, v in rep.get("ms_per_frame", {}).items()}
            reports.append(flat)
            print(flat)
        df = pd.DataFrame(reports)
        atomic_csv(df, out_dir / "video_results.csv")
        return df
    finally:
        if owned_predictor and predictor is not None:
            predictor.close()


def run_webcam(camera=0, alpha=0.3, *, model="B", bundle=None):
    predictor = PosturePredictor(model, bundle=bundle)
    title = f"Model {model} (Q to quit)"
    smoother = TemporalSmoother(alpha)
    cap = None
    try:
        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera}. Check camera permissions or try --camera 1.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = predictor.predict_frame(frame)
            if r["person_found"]:
                label, probs = smoother.update(r["probs"])
                frame = predictor.mpp.draw_pose_overlay(frame, r["pose_landmarks"])
                text = f"{label}  {probs.max():.1%}  {1000 / r['timings_ms']['total']:.0f} FPS"
            else:
                smoother.missed()
                text = "no person detected"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(title, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    finally:
        try:
            if cap is not None:
                cap.release()
        finally:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
            finally:
                predictor.close()


def main():
    """Select a model and input mode and release owned resources on exit."""
    ap = argparse.ArgumentParser(description="Sitting posture prediction")
    sub = ap.add_subparsers(dest="cmd", required=True)
    image = sub.add_parser("image")
    image.add_argument("paths", nargs="+")
    video = sub.add_parser("video")
    video.add_argument("path")
    video.add_argument("--label", choices=CLASSES)
    videos = sub.add_parser("videos")
    videos.add_argument("manifest", type=Path)
    videos.add_argument("--session", type=int, help="Evaluate one numbered webcam session")
    videos.add_argument("--out", type=Path)
    webcam = sub.add_parser("webcam")
    webcam.add_argument("--camera", type=int, default=0)
    for parser in (image, video, videos, webcam):
        parser.add_argument("--model", choices=["A", "B"], default="B")
        parser.add_argument("--bundle", type=Path, help="Optional locally trained model directory")
        parser.add_argument("--alpha", type=float, default=0.3)
    a = ap.parse_args()
    if not 0 < a.alpha <= 1:
        ap.error("--alpha must be greater than 0 and at most 1")
    if a.cmd == "webcam":
        return run_webcam(a.camera, a.alpha, model=a.model, bundle=a.bundle)
    clips = None
    if a.cmd == "videos":
        if a.session is not None:
            clips = [f"webcam_{label}_{a.session}" for label in CLASSES]
        select_videos(a.manifest, clips)
    predictor = PosturePredictor(a.model, bundle=a.bundle)
    try:
        if a.cmd == "image":
            predictor.close()
            predictor.pose = predictor.mpp.create_pose_detector(static_image_mode=True)
            for p in a.paths:
                r = predictor.predict_frame(cv2.imread(p))
                print(p, r["label"], r["confidence"])
        elif a.cmd == "video":
            print(json.dumps(evaluate_video(a.path, a.label, predictor, alpha=a.alpha), indent=2))
        else:
            out = a.out or LAB / "outputs" / f"model_{a.model}" / "video_eval"
            if out.exists():
                out = out / time.strftime("run_%Y%m%d_%H%M%S")
            out.mkdir(parents=True, exist_ok=False)
            print(f"Saving results to {out}", flush=True)
            evaluate_videos(a.manifest, out_dir=out, predictor=predictor, clips=clips, alpha=a.alpha)
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
