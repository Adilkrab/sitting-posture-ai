"""Public checks use only released bundles, anonymized predictions and synthetic inputs."""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feature_engineering"))
sys.path.insert(0, str(ROOT))
from augmentation import DEFAULTS, parameters, quality, transform  # noqa: E402

import feature_engineering as fe  # noqa: E402
from scripts.video_summary import summarize  # noqa: E402


@pytest.mark.parametrize("name,width", [("A", 21), ("B", 155)])
def test_bundle(name, width):
    folder = ROOT / "models" / f"model_{name}"
    cfg = json.loads((folder / f"model_{name}_config.json").read_text())
    assert cfg["experiment"] == "E4" and cfg["input_dim"] == width
    for path, digest in cfg["hashes"].items():
        assert hashlib.sha256((folder / path).read_bytes()).hexdigest() == digest
    t = joblib.load(folder / "transformer.joblib")
    assert t["set"] == name and t["classes"] == fe.CLASSES
    assert t["features"][:21] == list(fe.GEOMETRIC)
    assert t["mediapipe"]["scaler"].n_samples_seen_ == 1812
    vector = None
    if name == "B":
        assert t["mobilenet_kind"] == "pretrained"
        pca = t["mobilenet"]["pca"]
        assert (pca.n_samples_, pca.n_components_) == (1812, 134)
        assert pca.explained_variance_ratio_.sum() >= 0.90
        vector = np.zeros(576)
    else:
        assert "mobilenet" not in t
    row = dict.fromkeys(reversed(fe.GEOMETRIC), np.nan)
    x = fe.transform_live(name, row, vector, transformer=t)
    assert x.shape == (1, width) and np.isfinite(x).all()
    del row[fe.GEOMETRIC[0]]
    with pytest.raises(ValueError):
        fe.transform_live(name, row, vector, transformer=t)


@pytest.mark.parametrize("name", ["A", "B"])
def test_outputs(name):
    folder = ROOT / "outputs" / f"model_{name}"
    result = json.loads((folder / "evaluation_test.json").read_text())
    config = json.loads((ROOT / f"models/model_{name}/model_{name}_config.json").read_text())
    assert result["hashes"] == config["hashes"]
    rows = pd.read_csv(folder / "predictions_test.csv")
    assert len(rows) == 213 and "image_id" not in rows
    assert round(accuracy_score(rows.true, rows.predicted), 4) == result["accuracy"]
    assert round(f1_score(rows.true, rows.predicted, average="macro"), 4) == result["f1_macro"]
    assert summarize(name)["frames"] == 2400


def test_participant_and_variant_isolation():
    rows = pd.DataFrame([dict(image_id="x", participant_id="p", label="good", label_binary="good",
                              posture_type="good", split="train", source_image_id="x", augmented=False)])
    variant = rows.assign(image_id="v", augmented=True)
    fe.validate(pd.concat([rows, variant]))
    for bad in (variant.assign(split="val"), variant.assign(source_image_id="y"),
                variant.assign(participant_id="q"), rows.assign(image_id="y", source_image_id="y", split="test")):
        with pytest.raises(ValueError):
            fe.validate(pd.concat([rows, bad]))


def test_train_only_medians():
    train = pd.DataFrame({k: [1., 3., np.nan, 1e9] for k in fe.GEOMETRIC})
    info = pd.DataFrame({"image_id": range(4), "split": ["train"] * 3 + ["test"]})
    _, t = fe.build_set(info, train)
    assert (t["mediapipe"]["medians"] == 2).all()
    np.testing.assert_allclose(t["mediapipe"]["scaler"].mean_, 2)


def test_augmentation():
    image = np.random.default_rng(42).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    points = np.array([[100, 100], [125, 70]])
    params = parameters(42, DEFAULTS)
    result = transform(image, points, params, 42)
    np.testing.assert_array_equal(result, transform(image, points, params, 42))
    with pytest.raises(ValueError, match="crop"):
        transform(image, points - 500, params, 42)
    with pytest.raises(ValueError, match="exposure"):
        quality(image, np.zeros_like(image))
