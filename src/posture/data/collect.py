"""Webcam capture & labelling tool.

Shows the live camera feed. Press a number key (1..N) to save the current frame under the
corresponding label, `q` to quit. Files are written to
    data/raw/<participant>/<label>/<condition>_<timestamp>.jpg
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2


def capture(participant: str, condition: str, labels: list[str], raw_dir: str, camera: int = 0):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera}")

    counts = {label: 0 for label in labels}
    keymap = {ord(str(i + 1)): label for i, label in enumerate(labels)}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        display = frame.copy()
        y = 25
        cv2.putText(display, f"{participant} | {condition} | q = quit", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for i, label in enumerate(labels):
            y += 25
            cv2.putText(display, f"[{i + 1}] {label}: {counts[label]}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Posture data collection", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in keymap:
            label = keymap[key]
            out_dir = Path(raw_dir) / participant / label
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            cv2.imwrite(str(out_dir / f"{condition}_{ts}.jpg"), frame)
            counts[label] += 1

    cap.release()
    cv2.destroyAllWindows()
    return counts
