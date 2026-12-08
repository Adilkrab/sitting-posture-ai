"""Extract MediaPipe landmarks + geometric features for every indexed image."""
import argparse

import pandas as pd

from posture.config import load_config
from posture.features.mediapipe_features import extract_dataset

p = argparse.ArgumentParser()
p.add_argument("--config")
cfg = load_config(p.parse_args().config)

df = extract_dataset(pd.read_csv(cfg["paths"]["index"]), cfg)
df.to_csv(cfg["paths"]["mediapipe_features"], index=False)
print("Wrote", cfg["paths"]["mediapipe_features"], df.shape)
