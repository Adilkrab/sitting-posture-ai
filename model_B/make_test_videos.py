"""
Test videos for video-based evaluation.

1. `build`: turns a folder of labelled photos of ONE person into webcam-like clips.
   Every photo is held for `--hold` seconds while the frame drifts/zooms slightly, brightness flickers
   and sensor noise is added, so consecutive frames differ like a real webcam stream.
   Two lighting conditions: `normal` and `lowlight` (darker, blurrier, noisier) for robustness.
   Clips: one per posture (single label) + one `mixed` clip that switches posture every few seconds
   (per-frame labels saved next to it as <clip>.labels.csv, used to measure how fast smoothing reacts).

   Use photos of someone the model was NOT trained on (val/test participants or new people).

2. `record`: record a real webcam clip while holding one posture.

    python model_B/make_test_videos.py build --photos data/raw
    python model_B/make_test_videos.py record --label slouching --seconds 20
    python model_B/predict_b.py videos data/interim/videos/manifest.csv
"""
import argparse
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))
from model_B.video_io import atomic_csv, read_manifest, temporary_peer  # noqa: E402

VIDEO_DIR = LAB / "data" / "interim" / "videos"
CLASSES = ["good", "side_lean", "slouching", "slumping"]
W, H, FPS = 720, 480, 15   # 3:2 like the phone photos (no letterbox bars)

# folder-name keywords -> class (same mapping as the preprocessing team's labels)
KEYWORDS = [("side", "side_lean"), ("slouch", "slouching"), ("slump", "slumping"), ("good", "good")]
CONDITIONS = {
    "normal": {"brightness": 1.0, "noise": 4.0, "blur": 0},
    "lowlight": {"brightness": 0.55, "noise": 10.0, "blur": 5},
}


def label_from_path(path):
    low = str(path).lower()
    for key, label in KEYWORDS:
        if key in low:
            return label
    return None


def collect_photos(folder):
    rows = []
    for p in sorted(Path(folder).expanduser().rglob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and label_from_path(p.relative_to(folder)):
            rows.append({"path": p, "label": label_from_path(p.relative_to(folder))})
    return pd.DataFrame(rows, columns=["path", "label"])


def fit_frame(img):
    """Fit a photo into the W x H frame (letterbox only if the aspect ratio differs)."""
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W, 3), np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    return canvas


class Jitter:
    """Smooth random camera drift + lighting flicker + sensor noise (a random walk, not i.i.d.)."""

    def __init__(self, cond, seed=0):
        self.c, self.rng = cond, np.random.default_rng(seed)
        self.dx = self.dy = self.dz = self.db = 0.0

    def __call__(self, frame):
        r = self.rng
        self.dx = 0.9 * self.dx + r.normal(0, 1.5)        # pixels
        self.dy = 0.9 * self.dy + r.normal(0, 1.5)
        self.dz = 0.9 * self.dz + r.normal(0, 0.004)      # zoom
        self.db = 0.8 * self.db + r.normal(0, 0.02)       # brightness flicker
        m = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1 + self.dz)
        m[:, 2] += (self.dx, self.dy)
        f = cv2.warpAffine(frame, m, (W, H), borderMode=cv2.BORDER_REFLECT)
        if self.c["blur"]:
            f = cv2.GaussianBlur(f, (self.c["blur"], self.c["blur"]), 0)
        f = f.astype(np.float32) * (self.c["brightness"] + self.db)
        f += r.normal(0, self.c["noise"], f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)


def write_clip(path, photos, labels, hold, cond, seed):
    path = Path(path)
    if not math.isfinite(hold) or int(hold * FPS) < 1:
        raise ValueError("Hold duration must contain at least one frame")
    photos, labels = list(photos), list(labels)
    if not photos or len(photos) != len(labels):
        raise ValueError("Clip requires matching nonempty photo and label lists")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = temporary_peer(path)
    try:
        out = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        try:
            if not out.isOpened():
                raise RuntimeError(f"Unable to create video: {path}")
            jitter, frame_labels = Jitter(CONDITIONS[cond], seed), []
            for p, lab in zip(photos, labels):
                img = cv2.imread(str(p))
                if img is None:
                    raise ValueError(f"Unable to read photo: {p}")
                base = fit_frame(img)
                for _ in range(int(hold * FPS)):
                    out.write(jitter(base))
                    frame_labels.append(lab)
        finally:
            out.release()
        if not temp.stat().st_size:
            raise RuntimeError(f"No video data written: {path}")
        os.replace(temp, path)
        return frame_labels
    finally:
        temp.unlink(missing_ok=True)


def build(photo_dir, hold=1.0, mixed_segment=4, seed=42):
    photos = collect_photos(photo_dir)
    if photos.empty:
        raise ValueError(f"No labelled photos found: {photo_dir}")
    print(photos["label"].value_counts().to_dict())
    rows = []
    for cond in CONDITIONS:
        for label in CLASSES:
            sub = photos[photos["label"] == label]
            if sub.empty:
                continue
            path = VIDEO_DIR / f"{cond}_{label}.mp4"
            write_clip(path, sub["path"], sub["label"], hold, cond, seed)
            rows.append({"video_path": str(path), "label": label, "condition": cond})
        # mixed clip: 3 photos per class, posture changes every `mixed_segment` seconds
        picks = pd.concat([photos[photos["label"] == c].sample(min(3, (photos["label"] == c).sum()),
                                                               random_state=seed) for c in CLASSES])
        picks = picks.sample(frac=1, random_state=seed).reset_index(drop=True)
        path = VIDEO_DIR / f"{cond}_mixed.mp4"
        frame_labels = write_clip(path, picks["path"], picks["label"], mixed_segment, cond, seed + 1)
        atomic_csv(pd.DataFrame({"frame": range(len(frame_labels)), "label": frame_labels}),
                   path.with_suffix(".labels.csv"))
        rows.append({"video_path": str(path), "label": "", "condition": cond})
    manifest = pd.DataFrame(rows)
    atomic_csv(manifest, VIDEO_DIR / "synthetic_manifest.csv")
    print(f"{len(manifest)} clips -> {VIDEO_DIR / 'synthetic_manifest.csv'}")
    return manifest


def record(label, seconds=20, camera=0):
    """Record a real clip. Only publish it and its manifest entry on success."""
    if label not in CLASSES:
        raise ValueError(f"Unknown posture: {label}")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Recording seconds must be positive and finite")
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    man = VIDEO_DIR / "manifest.csv"
    manifest = read_manifest(man).reset_index(drop=True) if man.exists() else pd.DataFrame(
        columns=["video_path", "label", "condition"])
    used = {p.stem for p in VIDEO_DIR.glob(f"webcam_{label}_*.mp4")}
    used.update(Path(p.replace("\\", "/")).stem for p in manifest.video_path)
    n = 1 + max((int(p.rsplit("_", 1)[1]) for p in used
                 if p.startswith(f"webcam_{label}_") and p.rsplit("_", 1)[1].isdigit()), default=0)
    path = VIDEO_DIR / f"webcam_{label}_{n}.mp4"
    temp = temporary_peer(path)
    try:
        cap = cv2.VideoCapture(camera)
        out = None
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open camera {camera}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                fps = 30.0
            frames = int(seconds * fps)
            if frames < 1:
                raise ValueError("Recording duration must contain at least one frame")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Unable to read camera")
            out = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            if not out.isOpened():
                raise RuntimeError(f"Unable to create video: {path}")
            for _ in range(frames):
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera read failed during recording; clip not saved")
                out.write(frame)
                cv2.imshow(f"recording {label} (q = stop)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
        finally:
            try:
                cap.release()
            finally:
                try:
                    if out is not None:
                        out.release()
                finally:
                    try:
                        cv2.destroyAllWindows()
                    except cv2.error:
                        pass  # Some headless OpenCV builds cannot destroy GUI windows.
        if not temp.stat().st_size:
            raise RuntimeError("No video data written")
        row = pd.DataFrame([{"video_path": path.name, "label": label, "condition": "webcam"}])
        # Reserve the new filename without overwriting an existing recording.
        with path.open("xb"):
            pass
        try:
            os.replace(temp, path)
            atomic_csv(pd.concat([manifest, row], ignore_index=True), man)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    finally:
        temp.unlink(missing_ok=True)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--photos", default=str(LAB / "data/raw"))
    b.add_argument("--hold", type=float, default=1.0, help="seconds per photo")
    r = sub.add_parser("record")
    r.add_argument("--label", choices=CLASSES, required=True)
    r.add_argument("--seconds", type=float, default=20)
    a = ap.parse_args()
    build(a.photos, a.hold) if a.cmd == "build" else record(a.label, a.seconds)
