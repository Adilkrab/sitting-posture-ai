"""Train the MLP for Model A or Model B."""
import argparse
import json
from pathlib import Path

import numpy as np

from posture.config import load_config, set_seed
from posture.models import mlp
from posture.training.train import train_mlp

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["A", "B"], required=True)
p.add_argument("--config")
a = p.parse_args()
cfg = load_config(a.config)
set_seed(cfg["seed"])

d = np.load(Path(cfg["paths"]["processed"]) / f"model_{a.model}.npz")
model, history = train_mlp(d["X_train"], d["y_train"], d["X_val"], d["y_val"], len(cfg["labels"]), cfg)

out = Path(cfg["paths"]["models"]) / f"model_{a.model}.pt"
mlp.save(model, out, labels=cfg["labels"], history=history)
results = Path(cfg["paths"]["results"])
results.mkdir(parents=True, exist_ok=True)
(results / f"history_{a.model}.json").write_text(json.dumps(history))
print(f"Saved {out}; best val acc {max(history['val_acc']):.3f}")
