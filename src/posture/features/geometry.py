"""Geometric posture features computed from MediaPipe Pose landmarks.

Pure numpy so it can be unit-tested without MediaPipe installed.
Landmarks: array of shape (33, 4) -> x, y, z, visibility (MediaPipe normalised image coords,
y grows downwards).
"""

from __future__ import annotations

import numpy as np

# MediaPipe Pose landmark indices
NOSE = 0
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24

# Upper-body landmarks used for the raw-coordinate features (0..24)
UPPER_BODY = list(range(25))

GEOMETRY_FEATURES = [
    "neck_inclination",        # angle of ear->shoulder line vs vertical (deg)
    "trunk_inclination",       # angle of shoulder->hip line vs vertical (deg)
    "trunk_lateral_tilt",      # signed sideways lean of trunk (deg, + = to image right)
    "shoulder_tilt",           # signed angle of shoulder line vs horizontal (deg)
    "hip_tilt",                # signed angle of hip line vs horizontal (deg)
    "head_forward_offset",     # horizontal ear-shoulder offset / shoulder width
    "head_height_ratio",       # vertical nose-shoulder distance / torso length
    "shoulder_width_ratio",    # shoulder width / torso length (proxy for camera angle / rounding)
    "ear_shoulder_hip_angle",  # angle at the shoulder between ear and hip (deg)
    "depth_head_shoulder",     # z(nose) - z(shoulders) (forward head in depth)
]


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def _angle_from_vertical(top: np.ndarray, bottom: np.ndarray) -> float:
    dx, dy = top[0] - bottom[0], bottom[1] - top[1]  # dy > 0 when top is above bottom
    return float(np.degrees(np.arctan2(abs(dx), dy)))


def _signed_angle_from_vertical(top: np.ndarray, bottom: np.ndarray) -> float:
    dx, dy = top[0] - bottom[0], bottom[1] - top[1]
    return float(np.degrees(np.arctan2(dx, dy)))


def _signed_angle_from_horizontal(left: np.ndarray, right: np.ndarray) -> float:
    dx, dy = left[0] - right[0], left[1] - right[1]
    return float(np.degrees(np.arctan2(dy, abs(dx) + 1e-9)))


def _angle_at(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float:
    v1, v2 = a[:2] - vertex[:2], c[:2] - vertex[:2]
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def geometric_features(lm: np.ndarray) -> np.ndarray:
    """Compute the GEOMETRY_FEATURES vector from a (33, 4) landmark array."""
    lm = np.asarray(lm, dtype=float)
    ear = _mid(lm[L_EAR, :3], lm[R_EAR, :3])
    sh = _mid(lm[L_SHOULDER, :3], lm[R_SHOULDER, :3])
    hip = _mid(lm[L_HIP, :3], lm[R_HIP, :3])
    nose = lm[NOSE, :3]

    shoulder_w = np.linalg.norm(lm[L_SHOULDER, :2] - lm[R_SHOULDER, :2]) + 1e-9
    torso_len = np.linalg.norm(sh[:2] - hip[:2]) + 1e-9

    return np.array([
        _angle_from_vertical(ear, sh),
        _angle_from_vertical(sh, hip),
        _signed_angle_from_vertical(sh, hip),
        _signed_angle_from_horizontal(lm[L_SHOULDER], lm[R_SHOULDER]),
        _signed_angle_from_horizontal(lm[L_HIP], lm[R_HIP]),
        (ear[0] - sh[0]) / shoulder_w,
        (sh[1] - nose[1]) / torso_len,
        shoulder_w / torso_len,
        _angle_at(ear, sh, hip),
        nose[2] - sh[2],
    ])


def normalized_landmarks(lm: np.ndarray, min_visibility: float = 0.0) -> np.ndarray:
    """Upper-body (x, y) coordinates centred on the shoulder midpoint and scaled by torso
    length, so they are invariant to the person's position and distance from the camera.
    Landmarks with visibility below `min_visibility` are set to 0."""
    lm = np.asarray(lm, dtype=float)
    sh = _mid(lm[L_SHOULDER, :2], lm[R_SHOULDER, :2])
    hip = _mid(lm[L_HIP, :2], lm[R_HIP, :2])
    scale = np.linalg.norm(sh - hip) + 1e-9
    xy = (lm[UPPER_BODY, :2] - sh) / scale
    xy[lm[UPPER_BODY, 3] < min_visibility] = 0.0
    return xy.flatten()


def landmark_feature_names() -> list[str]:
    return [f"lm{i}_{c}" for i in UPPER_BODY for c in ("x", "y")]
