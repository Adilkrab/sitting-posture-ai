"""Launch the real-time posture monitor."""
import argparse

from posture.app.realtime import run
from posture.config import load_config

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["A", "B"], default="A")
p.add_argument("--camera", type=int, default=0)
p.add_argument("--config")
a = p.parse_args()
run(a.model, load_config(a.config), a.camera)
