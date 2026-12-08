"""MediaPipe Pose landmark extraction for images and live frames."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .geometry import (
    GEOMETRY_FEATURES,
    geometric_features,
    landmark_feature_names,
    normalized_landmarks,
)


class PoseExtractor:
    """Thin wrapper around mediapipe.solutions.pose.Pose."""

    def __init__(self, static_image_mode: bool = True, model_complexity: int = 1,
                 min_detection_confidence: float = 0.5, min_visibility: float = 0.3):
        import mediapipe as mp

        self._pose = mp.solutions.pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
        )
        self.min_visibility = min_visibility

    def landmarks(self, bgr: np.ndarray) -> np.ndarray | None:
        """Return a (33, 4) array [x, y, z, visibility] or None if no person detected."""
        result = self._pose.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if result.pose_landmarks is None:
            return None
        return np.array([[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks.landmark])

    def features(self, bgr: np.ndarray, use_raw_landmarks: bool = True) -> np.ndarray | None:
        lm = self.landmarks(bgr)
        if lm is None:
            return None
        return features_from_landmarks(lm, use_raw_landmarks, self.min_visibility)

    def close(self):
        self._pose.close()


def features_from_landmarks(lm: np.ndarray, use_raw_landmarks: bool = True,
                            min_visibility: float = 0.3) -> np.ndarray:
    feats = [geometric_features(lm)]
    if use_raw_landmarks:
        feats.append(normalized_landmarks(lm, min_visibility))
    return np.concatenate(feats)


def feature_names(use_raw_landmarks: bool = True) -> list[str]:
    return GEOMETRY_FEATURES + (landmark_feature_names() if use_raw_landmarks else [])


def extract_dataset(index: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run MediaPipe on every image in the index. Images with no detected person are dropped
    (and reported) so both models are trained on exactly the same samples."""
    mp_cfg = cfg["mediapipe"]
    use_raw = cfg["features"]["use_raw_landmarks"]
    extractor = PoseExtractor(
        static_image_mode=True,
        model_complexity=mp_cfg["model_complexity"],
        min_detection_confidence=mp_cfg["min_detection_confidence"],
        min_visibility=mp_cfg["min_visibility"],
    )
    names = feature_names(use_raw)
    rows, missed = [], 0
    for _, row in tqdm(index.iterrows(), total=len(index), desc="MediaPipe"):
        img = cv2.imread(row["path"])
        feats = extractor.features(img, use_raw) if img is not None else None
        if feats is None:
            missed += 1
            continue
        rows.append({**row.to_dict(), **dict(zip(names, feats))})
    extractor.close()
    print(f"MediaPipe: {len(rows)} images with landmarks, {missed} skipped (no person detected)")
    return pd.DataFrame(rows)
