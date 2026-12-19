"""Recommendation engine: turns predictions (+ geometric features) into corrective advice.

Pure Python so it can be unit-tested and reused by any UI.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

RECOMMENDATIONS = {
    "good": "Good posture - keep it up!",
    "slouching": "Sit back and relax your shoulders.",
    "side_lean": "Centre your weight evenly on both hips.",
    "slumping": "Sit back against the chair and straighten your torso.",
    "upright": "Good posture - keep it up!",
    "slouched": "You're slouching. Sit back in the chair, straighten your back and relax your shoulders.",
    "forward_head": "Your head is too far forward. Tuck your chin and bring your ears over your shoulders. "
                    "Raise the screen to eye level if needed.",
    "lean_left": "You're leaning to the left. Centre your weight evenly on both hips.",
    "lean_right": "You're leaning to the right. Centre your weight evenly on both hips.",
    "lean_back": "You're reclining too far. Sit upright with your lower back supported.",
}

# Extra feature-based tips (feature name, threshold, comparison, message)
FEATURE_RULES = [
    ("neck_inclination", 25.0, ">", "Neck bent more than 25 deg - look straight ahead."),
    ("shoulder_tilt", 7.0, "abs>", "Shoulders uneven - level your shoulders / check armrest height."),
]

BREAK_REMINDER_S = 30 * 60


@dataclass
class PostureMonitor:
    """Smooths per-frame predictions and tracks how long a bad posture has lasted."""

    window: int = 15                 # frames used for majority-vote smoothing
    min_confidence: float = 0.6      # ignore frames below this confidence
    alert_after_s: float = 10.0      # warn only after a bad posture persists this long
    _history: deque = field(default_factory=deque, init=False)
    _bad_since: float | None = field(default=None, init=False)
    _session_start: float = field(default_factory=time.monotonic, init=False)

    def update(self, label: str, confidence: float, features: dict | None = None,
               now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        if confidence >= self.min_confidence:
            self._history.append(label)
            while len(self._history) > self.window:
                self._history.popleft()
        stable = Counter(self._history).most_common(1)[0][0] if self._history else "upright"

        if stable in ("good", "upright"):
            self._bad_since = None
            duration = 0.0
        else:
            self._bad_since = self._bad_since or now
            duration = now - self._bad_since

        alert = stable not in ("good", "upright") and duration >= self.alert_after_s
        tips = [RECOMMENDATIONS[stable]] if stable in RECOMMENDATIONS else []
        tips += feature_tips(features or {})
        if now - self._session_start >= BREAK_REMINDER_S:
            tips.append("You've been sitting for 30+ minutes - stand up and stretch.")
        return {"posture": stable, "bad_duration_s": round(duration, 1), "alert": alert, "tips": tips}


def feature_tips(features: dict) -> list[str]:
    tips = []
    for name, threshold, op, msg in FEATURE_RULES:
        v = features.get(name)
        if v is None:
            continue
        if (op == ">" and v > threshold) or (op == "abs>" and abs(v) > threshold):
            tips.append(msg)
    return tips
