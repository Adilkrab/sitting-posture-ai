"""Real-time posture analysis from the webcam (OpenCV window).

Loads a trained model (A or B) together with its fitted feature pipeline, classifies every frame,
smooths the predictions and overlays the detected posture + recommendations.
"""

from __future__ import annotations

import textwrap
import time
from pathlib import Path

import cv2
import joblib
import torch

from ..features.geometry import GEOMETRY_FEATURES
from ..features.mediapipe_features import PoseExtractor, features_from_landmarks
from ..models import mlp
from .recommendations import PostureMonitor

COLORS = {True: (0, 0, 255), False: (0, 200, 0)}


def run(model_name: str, cfg: dict, camera: int = 0) -> None:
    paths = cfg["paths"]
    model, ckpt = mlp.load(Path(paths["models"]) / f"model_{model_name}.pt")
    pipeline = joblib.load(Path(paths["models"]) / f"pipeline_{model_name}.joblib")
    labels = ckpt["labels"]
    use_raw = cfg["features"]["use_raw_landmarks"]

    pose = PoseExtractor(static_image_mode=False,
                         model_complexity=cfg["mediapipe"]["model_complexity"],
                         min_visibility=cfg["mediapipe"]["min_visibility"])
    embedder = None
    if pipeline.use_cnn:
        from ..features.mobilenet_features import Embedder, build_backbone

        net = build_backbone(cfg["mobilenet"]["variant"])
        ft_path = Path(paths["models"]) / "mobilenet_finetuned.pt"
        if ft_path.exists():
            net = build_backbone(cfg["mobilenet"]["variant"], len(labels))
            net.load_state_dict(torch.load(ft_path, map_location="cpu"))
        embedder = Embedder(net, image_size=cfg["mobilenet"]["image_size"])

    monitor = PostureMonitor()
    cap = cv2.VideoCapture(camera)
    prev = time.perf_counter()
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        lm = pose.landmarks(frame)
        if lm is not None:
            mp_feats = features_from_landmarks(lm, use_raw, pose.min_visibility)[None]
            cnn = embedder.embed_bgr(frame)[None] if embedder else None
            x = pipeline.transform(mp_feats, cnn)
            with torch.no_grad():
                probs = torch.softmax(model(torch.as_tensor(x)), 1)[0].numpy()
            geo = dict(zip(GEOMETRY_FEATURES, mp_feats[0][: len(GEOMETRY_FEATURES)]))
            state = monitor.update(labels[int(probs.argmax())], float(probs.max()), geo)
            _draw(frame, state, float(probs.max()))
        else:
            cv2.putText(frame, "No person detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 165, 255), 2)

        now = time.perf_counter()
        cv2.putText(frame, f"{1 / (now - prev):.1f} FPS | Model {model_name}",
                    (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        prev = now
        cv2.imshow("Sitting posture monitor (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    pose.close()


def _draw(frame, state: dict, conf: float) -> None:
    color = COLORS[state["alert"]]
    cv2.putText(frame, f"{state['posture']} ({conf:.0%})", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    if state["bad_duration_s"]:
        cv2.putText(frame, f"for {state['bad_duration_s']:.0f}s", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    y = 90
    for tip in state["tips"]:
        for line in textwrap.wrap(tip, 60):
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 20
