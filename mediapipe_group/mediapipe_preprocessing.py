"""
mediapipe_preprocessing.py
--------------------------
Upper-body sitting posture preprocessing and geometric feature extraction
using MediaPipe Pose.

Reads the unified team manifest (`metadata_clean.csv`), runs MediaPipe Pose
on each image, validates upper-body visibility (nose, eyes, shoulders),
computes aspect-ratio-corrected geometric features and shoulder-normalized
landmarks, exports `mediapipe_features.csv` and `mediapipe_dropped_log.csv`,
and generates annotated skeleton visuals for the project report.

Also exposes `extract_features_from_image(image_bgr, pose=None)` so the live
webcam UI (`jesse`) can reuse the exact same feature extractor at inference time.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants & Landmark Definitions
# ---------------------------------------------------------------------------

CORE_LANDMARKS: dict[str, int] = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_shoulder": 11,
    "right_shoulder": 12,
}

OPTIONAL_LANDMARKS: dict[str, int] = {
    "left_ear": 7,
    "right_ear": 8,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}

ALL_UPPER_LANDMARKS: dict[str, int] = {**CORE_LANDMARKS, **OPTIONAL_LANDMARKS}

# Connections used to draw clean upper-body skeleton overlays for the report
UPPER_BODY_CONNECTIONS: list[tuple[int, int]] = [
    (0, 2), (0, 5), (2, 7), (5, 8),       # Head (nose - eyes - ears)
    (11, 12),                              # Shoulders
    (11, 13), (13, 15),                    # Left arm
    (12, 14), (14, 16),                    # Right arm
]

DEFAULT_VISIBILITY_THRESHOLD = 0.5
DEFAULT_MODEL_COMPLEXITY = 1
DEFAULT_MIN_DETECTION_CONFIDENCE = 0.5


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------

def _to_isotropic_xy(lm: Any, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe normalized (x, y) into pixel-scale isotropic coordinates."""
    return np.array([lm.x * width, lm.y * height], dtype=np.float64)


def _euclidean_2d(p1: np.ndarray, p2: np.ndarray) -> float:
    """Return 2D Euclidean distance between two points."""
    return float(np.linalg.norm(p1 - p2))


def _angle_from_horizontal_deg(p_right: np.ndarray, p_left: np.ndarray) -> float:
    """
    Signed angle (in degrees) of the vector from `p_right` to `p_left`
    relative to the horizontal axis. Zero means perfectly level.
    """
    dx = p_left[0] - p_right[0]
    dy = p_left[1] - p_right[1]
    return float(math.degrees(math.atan2(dy, dx)))


def _angle_from_vertical_deg(p_bottom: np.ndarray, p_top: np.ndarray) -> float:
    """
    Signed angle (in degrees) of the vector `p_bottom -> p_top` relative to
    straight up (0, -1) in image coordinates. Positive = leaning right in image.
    """
    dx = p_top[0] - p_bottom[0]
    dy = p_bottom[1] - p_top[1]  # positive upward
    return float(math.degrees(math.atan2(dx, dy)))


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle (0-180 deg) at vertex `b` formed by segments `b->a` and `b->c`."""
    ba = a - b
    bc = c - b
    norm_prod = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if norm_prod < 1e-8:
        return float("nan")
    cos_val = float(np.clip(np.dot(ba, bc) / norm_prod, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def _load_image_bgr(image_path: Path) -> np.ndarray | None:
    """
    Load an image from disk safely (handles Unicode spaces in filenames
    and applies EXIF orientation automatically via OpenCV).
    """
    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    if raw_bytes.size == 0:
        return None
    return cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Core Feature Extraction (Reusable for both Batch & Live Webcam Demo)
# ---------------------------------------------------------------------------

def create_pose_detector(
    static_image_mode: bool = True,
    model_complexity: int = DEFAULT_MODEL_COMPLEXITY,
    min_detection_confidence: float = DEFAULT_MIN_DETECTION_CONFIDENCE,
) -> mp.solutions.pose.Pose:
    """Instantiate a configured MediaPipe Pose detector."""
    return mp.solutions.pose.Pose(
        static_image_mode=static_image_mode,
        model_complexity=model_complexity,
        enable_segmentation=False,
        min_detection_confidence=min_detection_confidence,
    )


def extract_features_from_image(
    image_bgr: np.ndarray,
    pose: mp.solutions.pose.Pose | None = None,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """
    Extract upper-body geometric features and normalized landmarks from a BGR image.

    Parameters
    ----------
    image_bgr : np.ndarray
        Input image in BGR color order (as returned by OpenCV).
    pose : mp.solutions.pose.Pose | None
        Optional pre-initialized MediaPipe Pose instance for batch/stream reuse.
    visibility_threshold : float
        Minimum MediaPipe visibility required on core landmarks (nose, eyes, shoulders).

    Returns
    -------
    features : dict[str, float] | None
        Extracted geometric features and normalized landmarks, or None if detection failed.
    meta : dict[str, Any]
        Diagnostic metadata (`status`, `reason`, `landmarks`, `pose_landmarks`).
    """
    if image_bgr is None or image_bgr.size == 0:
        return None, {"status": "failed", "reason": "empty_or_unreadable_image"}

    height, width = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    owns_pose = pose is None
    detector = create_pose_detector(static_image_mode=True) if owns_pose else pose
    try:
        results = detector.process(image_rgb)
    finally:
        if owns_pose:
            detector.close()

    if not results.pose_landmarks:
        return None, {"status": "failed", "reason": "no_pose_detected"}

    lms = results.pose_landmarks.landmark

    # Verify core visibility ONLY on nose, eyes, and shoulders (ears/arms may be occluded)
    low_vis = [
        name
        for name, idx in CORE_LANDMARKS.items()
        if lms[idx].visibility < visibility_threshold
    ]
    if low_vis:
        return None, {
            "status": "failed",
            "reason": f"low_visibility:{','.join(low_vis)}",
        }

    # Isotropic (aspect-corrected) 2D coordinates in pixel units
    pts = {name: _to_isotropic_xy(lms[idx], width, height) for name, idx in ALL_UPPER_LANDMARKS.items()}

    l_sh = pts["left_shoulder"]
    r_sh = pts["right_shoulder"]
    shoulder_width_px = _euclidean_2d(l_sh, r_sh)
    if shoulder_width_px < 1e-5:
        return None, {"status": "failed", "reason": "degenerate_shoulder_width"}

    sh_mid_2d = 0.5 * (l_sh + r_sh)
    eye_mid_2d = 0.5 * (pts["left_eye"] + pts["right_eye"])
    ear_mid_2d = 0.5 * (pts["left_ear"] + pts["right_ear"])
    nose_2d = pts["nose"]

    # Raw normalized-coordinate midpoints for z and frame positioning
    sh_mid_x_norm = 0.5 * (lms[11].x + lms[12].x)
    sh_mid_y_norm = 0.5 * (lms[11].y + lms[12].y)
    sh_mid_z_norm = 0.5 * (lms[11].z + lms[12].z)

    # MediaPipe z shares the x-axis scale (normalized by image width)
    shoulder_width_norm_x = shoulder_width_px / float(width)
    eye_dist_px = _euclidean_2d(pts["left_eye"], pts["right_eye"])
    ear_dist_px = _euclidean_2d(pts["left_ear"], pts["right_ear"])

    shoulder_tilt = _angle_from_horizontal_deg(r_sh, l_sh)
    head_roll = _angle_from_horizontal_deg(pts["right_eye"], pts["left_eye"])
    neck_lean = _angle_from_vertical_deg(sh_mid_2d, nose_2d)

    # Arm visibility (optional: arms are cropped out in many desk webcam shots)
    arm_names = ("left_elbow", "right_elbow", "left_wrist", "right_wrist")
    arms_visible = int(all(lms[ALL_UPPER_LANDMARKS[n]].visibility >= visibility_threshold for n in arm_names))

    if arms_visible:
        wrist_nose_l = _euclidean_2d(pts["left_wrist"], nose_2d) / shoulder_width_px
        wrist_nose_r = _euclidean_2d(pts["right_wrist"], nose_2d) / shoulder_width_px
        min_wrist_to_nose = min(wrist_nose_l, wrist_nose_r)
        left_elbow_angle = _joint_angle_deg(l_sh, pts["left_elbow"], pts["left_wrist"])
        right_elbow_angle = _joint_angle_deg(r_sh, pts["right_elbow"], pts["right_wrist"])
    else:
        min_wrist_to_nose = float("nan")
        left_elbow_angle = float("nan")
        right_elbow_angle = float("nan")

    features: dict[str, float] = {
        "image_width": float(width),
        "image_height": float(height),
        # Core geometric posture features (guaranteed finite & non-NaN)
        "shoulder_width_norm": shoulder_width_norm_x,
        "shoulder_midpoint_x": float(sh_mid_x_norm),
        "shoulder_midpoint_y": float(sh_mid_y_norm),
        "nose_to_shoulder_y": float((sh_mid_2d[1] - nose_2d[1]) / shoulder_width_px),
        "eye_to_shoulder_y": float((sh_mid_2d[1] - eye_mid_2d[1]) / shoulder_width_px),
        "ear_to_shoulder_y": float((sh_mid_2d[1] - ear_mid_2d[1]) / shoulder_width_px),
        "nose_to_shoulder_z": float((lms[0].z - sh_mid_z_norm) / shoulder_width_norm_x),
        "eye_to_shoulder_width_ratio": float(eye_dist_px / shoulder_width_px),
        "ear_to_shoulder_width_ratio": float(ear_dist_px / shoulder_width_px),
        "nose_x_offset": float((nose_2d[0] - sh_mid_2d[0]) / shoulder_width_px),
        "abs_nose_x_offset": float(abs(nose_2d[0] - sh_mid_2d[0]) / shoulder_width_px),
        "eye_x_offset": float((eye_mid_2d[0] - sh_mid_2d[0]) / shoulder_width_px),
        "shoulder_y_asymmetry": float((l_sh[1] - r_sh[1]) / shoulder_width_px),
        "shoulder_tilt_deg": shoulder_tilt,
        "abs_shoulder_tilt_deg": abs(shoulder_tilt),
        "head_roll_deg": head_roll,
        "abs_head_roll_deg": abs(head_roll),
        "neck_lean_deg": neck_lean,
        "abs_neck_lean_deg": abs(neck_lean),
        "face_vertical_span": float((nose_2d[1] - eye_mid_2d[1]) / shoulder_width_px),
        "head_pitch_ratio": float((nose_2d[1] - eye_mid_2d[1]) / max(eye_dist_px, 1e-5)),
        # Optional arm availability & features
        "arms_visible": float(arms_visible),
        "min_wrist_to_nose_dist": min_wrist_to_nose,
        "left_elbow_angle_deg": left_elbow_angle,
        "right_elbow_angle_deg": right_elbow_angle,
    }

    # Normalized upper-body landmarks (shoulder-midpoint centered, shoulder-width scaled)
    for name, idx in ALL_UPPER_LANDMARKS.items():
        pt_iso = pts[name]
        features[f"lm_{name}_x"] = float((pt_iso[0] - sh_mid_2d[0]) / shoulder_width_px)
        features[f"lm_{name}_y"] = float((pt_iso[1] - sh_mid_2d[1]) / shoulder_width_px)
        features[f"lm_{name}_z"] = float((lms[idx].z - sh_mid_z_norm) / shoulder_width_norm_x)
        features[f"lm_{name}_vis"] = float(lms[idx].visibility)

    return features, {
        "status": "ok",
        "reason": "",
        "pose_landmarks": results.pose_landmarks,
    }


def draw_pose_overlay(
    image_bgr: np.ndarray,
    pose_landmarks: Any,
    label_text: str = "",
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> np.ndarray:
    """Render clean upper-body skeleton overlay onto a copy of `image_bgr`."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    lms = pose_landmarks.landmark
    scale = max(1, min(w, h) // 300)

    for idx_a, idx_b in UPPER_BODY_CONNECTIONS:
        if lms[idx_a].visibility >= visibility_threshold and lms[idx_b].visibility >= visibility_threshold:
            pt_a = (int(round(lms[idx_a].x * w)), int(round(lms[idx_a].y * h)))
            pt_b = (int(round(lms[idx_b].x * w)), int(round(lms[idx_b].y * h)))
            cv2.line(canvas, pt_a, pt_b, (0, 220, 120), thickness=2 * scale, lineType=cv2.LINE_AA)

    for name, idx in ALL_UPPER_LANDMARKS.items():
        if lms[idx].visibility >= visibility_threshold:
            pt = (int(round(lms[idx].x * w)), int(round(lms[idx].y * h)))
            color = (0, 140, 255) if name in CORE_LANDMARKS else (255, 200, 0)
            cv2.circle(canvas, pt, radius=4 * scale, color=color, thickness=-1, lineType=cv2.LINE_AA)

    if label_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8 * scale
        thickness = 2 * scale
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        pad = 12 * scale
        cv2.rectangle(canvas, (10, 10), (10 + text_w + 2 * pad, 10 + text_h + baseline + 2 * pad), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            label_text,
            (10 + pad, 10 + pad + text_h),
            font,
            font_scale,
            (255, 255, 255),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
    return canvas


# ---------------------------------------------------------------------------
# Batch Pipeline Runner
# ---------------------------------------------------------------------------

def run_pipeline(
    metadata_csv: Path,
    images_root: Path,
    output_dir: Path,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
    save_visuals: bool = True,
) -> dict[str, Any]:
    """
    Execute MediaPipe upper-body preprocessing across every entry in `metadata_csv`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir = output_dir / "report_visuals"
    if save_visuals:
        visuals_dir.mkdir(parents=True, exist_ok=True)

    with open(metadata_csv, newline="", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    feature_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    saved_visuals: dict[str, dict[str, str]] = {}

    if save_visuals:
        for old_img in visuals_dir.glob("*.jpg"):
            old_img.unlink()

    pose = create_pose_detector(static_image_mode=True)
    try:
        for row in manifest_rows:
            image_id = row["image_id"]
            img_path = images_root / image_id

            if not img_path.exists():
                dropped_rows.append({**row, "reason": "file_not_found"})
                continue

            image_bgr = _load_image_bgr(img_path)
            if image_bgr is None:
                dropped_rows.append({**row, "reason": "corrupted_or_unreadable"})
                continue

            feats, meta = extract_features_from_image(
                image_bgr,
                pose=pose,
                visibility_threshold=visibility_threshold,
            )
            if feats is None:
                dropped_rows.append({**row, "reason": meta["reason"]})
                continue

            combined = {
                "image_id": row["image_id"],
                "filepath": row["filepath"],
                "participant_id": row["participant_id"],
                "label_binary": row["label_binary"],
                "posture_type": row["posture_type"],
                "label": row["label"],
                **feats,
            }
            feature_rows.append(combined)

            # Save 1 representative skeleton overlay per (participant_id, posture_type)
            pid = row["participant_id"]
            ptype = row["posture_type"]
            pid_visuals = saved_visuals.setdefault(pid, {})
            if save_visuals and ptype not in pid_visuals:
                vis_img = draw_pose_overlay(
                    image_bgr,
                    meta["pose_landmarks"],
                    label_text=f"{pid} | {ptype}",
                    visibility_threshold=visibility_threshold,
                )
                out_name = f"skeleton_{pid}_{ptype}.jpg"
                cv2.imwrite(str(visuals_dir / out_name), vis_img)
                pid_visuals[ptype] = out_name
    finally:
        pose.close()

    features_df = pd.DataFrame(feature_rows)
    dropped_df = pd.DataFrame(dropped_rows)

    features_csv_path = output_dir / "mediapipe_features.csv"
    dropped_csv_path = output_dir / "mediapipe_dropped_log.csv"
    summary_json_path = output_dir / "mediapipe_summary.json"

    features_df.to_csv(features_csv_path, index=False)
    dropped_df.to_csv(dropped_csv_path, index=False)

    summary = {
        "total_manifest_rows": len(manifest_rows),
        "extracted_rows": len(features_df),
        "dropped_rows": len(dropped_df),
        "drop_reasons": dropped_df["reason"].value_counts().to_dict() if not dropped_df.empty else {},
        "extracted_by_label_binary": features_df["label_binary"].value_counts().to_dict() if not features_df.empty else {},
        "extracted_by_posture_type": features_df["posture_type"].value_counts().to_dict() if not features_df.empty else {},
        "extracted_by_participant": features_df["participant_id"].value_counts().to_dict() if not features_df.empty else {},
        "arms_visible_count": int(features_df["arms_visible"].sum()) if not features_df.empty else 0,
        "saved_visuals": saved_visuals,
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SOF106 MediaPipe Pose Upper-Body Feature Extractor")
    base_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--metadata",
        type=Path,
        default=base_dir / "metadata_clean.csv",
        help="Path to unified metadata CSV.",
    )
    default_images = base_dir / "PAI project-20261208T020525Z-1-001" / "PAI project"
    if not default_images.exists():
        default_images = base_dir / "photo" / "PAI project-20261208T020525Z-1-001" / "PAI project"
    parser.add_argument(
        "--images-root",
        type=Path,
        default=default_images,
        help="Root directory containing participant image folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "mediapipe_output",
        help="Directory where extracted CSVs, logs, and visuals are written.",
    )
    parser.add_argument(
        "--vis-threshold",
        type=float,
        default=DEFAULT_VISIBILITY_THRESHOLD,
        help="Minimum MediaPipe visibility for core upper-body landmarks.",
    )
    args = parser.parse_args()

    summary = run_pipeline(
        metadata_csv=args.metadata,
        images_root=args.images_root,
        output_dir=args.output_dir,
        visibility_threshold=args.vis_threshold,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
