"""The same synthetic geometry and probabilities are checked by the browser tests."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mediapipe_group.mediapipe_preprocessing import extract_features_from_image  # noqa: E402
from model_A import model_a  # noqa: E402
from model_B import model_b  # noqa: E402
from model_B.predict_b import ModelBPredictor, PosturePredictor  # noqa: E402

REFERENCE = ROOT / "tests/fixtures/pose_reference.json"


def test_web_bundle_matches_release():
    """Catch a stale web copy before exporting or distributing the app."""
    for filename in ["model_A_config.json", "transformer.joblib", "model_A_mlp.keras"]:
        assert (ROOT / "web_app/src/analyser" / filename).read_bytes() == (
            ROOT / "models/model_A" / filename
        ).read_bytes()


@pytest.mark.parametrize("name,module", [("A", model_a), ("B", model_b)])
def test_classifier_matches_saved_weights(name, module):
    """Recreate the network without training and compare its output to the saved MLP."""
    assert ModelBPredictor is PosturePredictor
    saved = PosturePredictor(name, use_mediapipe=False)
    width = saved.config["input_dim"]
    model = module.build_mlp(width, **saved.config["params"])
    assert model.count_params() == saved.config["n_params"]
    model.set_weights(saved.model.get_weights())
    batch = np.random.default_rng(42).normal(size=(3, width)).astype("float32")
    # Keras can deserialize the single input as a one-element list.
    saved_inputs = [batch] if isinstance(saved.model.input, list) else batch
    np.testing.assert_allclose(model(batch, training=False), saved.model(saved_inputs, training=False), atol=1e-6)


def reference_values(case, model):
    """Feed normalized synthetic landmarks to the production extractor without running a camera."""
    landmarks = [SimpleNamespace(x=x, y=y, z=z, visibility=1.0) for x, y, z in case["points"]]
    result = SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks))
    pose = SimpleNamespace(process=lambda _: result)
    image = np.zeros((case["height"], case["width"], 3), dtype=np.uint8)
    features, _ = extract_features_from_image(image, pose=pose)
    geometry = {key: float(features[key]) for key in model.transformer["features"]}
    return {"geometry": geometry, "probabilities": model.predict_features(geometry).tolist()}


def test_pose_reference():
    """Compare all geometric inputs and four class scores to the shared fixture."""
    model = PosturePredictor("A", use_mediapipe=False)
    for case in json.loads(REFERENCE.read_text()):
        actual = reference_values(case, model)
        assert actual["geometry"] == pytest.approx(case["geometry"], abs=1e-5)
        np.testing.assert_allclose(actual["probabilities"], case["probabilities"], atol=1e-5)
