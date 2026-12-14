"""Verify the released recording protocol and summarize the existing per-frame files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]


def summarize(name):
    folder = ROOT / f"outputs/model_{name}/video_eval"
    config = json.loads((ROOT / f"models/model_{name}/model_{name}_config.json").read_text())
    manifest = pd.read_csv(folder / "video_results.csv")
    assert manifest.true_label.tolist() == config["classes"]
    clips = []
    for row in manifest.itertuples():
        assert row.clip == f"webcam_{row.true_label}_1"
        frame = pd.read_csv(folder / f"{row.clip}_frames.csv")
        assert len(frame) == row.n_frames == 600
        np.testing.assert_array_equal(frame.frame, np.arange(600))
        np.testing.assert_allclose(frame.time_s, np.arange(600) / 30, atol=0.00051)
        assert frame.true.eq(row.true_label).all()
        assert round(float(frame.person_found.mean()), 4) == row.detection_rate
        detected = frame[frame.person_found]
        for key in ["raw", "smoothed"]:
            pred = detected[key]
            assert round(float(pred.eq(detected.true).mean()), 4) == getattr(row, "accuracy_" + key)
            flips = pred.ne(pred.shift()).iloc[1:].mean()
            assert round(float(flips), 4) == getattr(row, "flip_rate_" + key)
        assert round(float(frame.ms_total.mean()), 2) == row.ms_total
        assert round(1000 / row.ms_total, 1) == row.pipeline_fps
        assert (row.ms_mobilenet > 0) == (name == "B")
        clips.append(frame)
    frames = pd.concat(clips, ignore_index=True)
    det = frames[frames.person_found]
    result = dict(frames=len(frames), detection_rate=float(frames.person_found.mean()),
                  ms_total=float(frames.ms_total.mean()), fps=1000 / float(frames.ms_total.mean()))
    for key in ["raw", "smoothed"]:
        result[key] = dict(accuracy=float(det.true.eq(det[key]).mean()),
                           macro_f1=float(f1_score(det.true, det[key], labels=config["classes"], average="macro")),
                           mean_clip_flip_rate=float(manifest["flip_rate_" + key].mean()))
    return result


if __name__ == "__main__":
    for model in "AB":
        print(model, json.dumps(summarize(model), indent=2))
