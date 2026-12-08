"""Capture & label webcam images for one participant / condition."""
import argparse

from posture.config import load_config
from posture.data.collect import capture

p = argparse.ArgumentParser()
p.add_argument("--participant", required=True, help="Anonymous ID, e.g. P01")
p.add_argument("--condition", required=True, help="e.g. bright_front, dim_side_jacket")
p.add_argument("--camera", type=int, default=0)
p.add_argument("--config")
a = p.parse_args()

cfg = load_config(a.config)
counts = capture(a.participant, a.condition, cfg["labels"], cfg["paths"]["raw"], a.camera)
print("Saved:", counts)
