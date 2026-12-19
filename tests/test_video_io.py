"""No physical camera or private videos needed for failure-path checks."""
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model_B import make_test_videos as recorder  # noqa: E402
from model_B import predict_b as predictor  # noqa: E402
from model_B.video_io import atomic_csv, read_manifest, select_videos  # noqa: E402


def write_manifest(path, rows):
    pd.DataFrame(rows, columns=["video_path", "label", "condition"]).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("contents,match", [
    ("wrong,label\na.mp4,good\n", "columns"),
    ("video_path,label\n,good\n", "empty video_path"),
    ("video_path,label\na.mp4,wrong\n", "Invalid manifest label"),
    ("video_path,label\na.mp4,good,extra\n", "column count"),
    ("video_path,label,label\na.mp4,good,good\n", "columns"),
    ("video_path,label\na.mp4,good\nA.mp4,good\n", "Duplicate video"),
    ("video_path,label\n", "no clips"),
])
def test_invalid_manifest(tmp_path, contents, match):
    path = tmp_path / "manifest.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match=match):
        read_manifest(path)


def test_manifest_portability_and_missing(tmp_path):
    clip = tmp_path / "webcam_good_2.mp4"
    clip.touch()
    path = write_manifest(tmp_path / "manifest.csv", [
        (r"C:\\other_pc\\webcam_good_2.mp4", "good", "webcam"),
        ("webcam_side_lean_1.mp4", "side_lean", "webcam"),
    ])
    selected = select_videos(path, ["webcam_good_2"])
    assert selected.iloc[0].video_path == str(clip)
    with pytest.raises(ValueError, match="Missing requested clips"):
        select_videos(path, ["webcam_good_3"])
    with pytest.raises(FileNotFoundError, match="webcam_side_lean_1"):
        select_videos(path)
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        read_manifest(tmp_path / "missing.csv")


def test_manifest_preflight_does_not_load_model_or_create_outputs(tmp_path, monkeypatch):
    path = write_manifest(tmp_path / "manifest.csv", [("missing.mp4", "good", "webcam")])
    load = Mock()
    monkeypatch.setattr(predictor, "PosturePredictor", load)
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        predictor.evaluate_videos(path, tmp_path / "outputs")
    load.assert_not_called()
    assert not (tmp_path / "outputs").exists()


def test_atomic_csv_preserves_existing_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "manifest.csv"
    path.write_bytes(b"original")
    def fail(self, temp, **kwargs):
        Path(temp).write_bytes(b"partial")
        raise OSError("disk error")
    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    with pytest.raises(OSError, match="disk error"):
        atomic_csv(pd.DataFrame({"a": [1]}), path)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def fake_camera(monkeypatch, target, reads, opened=True):
    cap = Mock()
    cap.isOpened.return_value = opened
    cap.get.return_value = 30
    cap.read.side_effect = reads
    monkeypatch.setattr(target.cv2, "VideoCapture", lambda *a: cap)
    return cap


@pytest.mark.parametrize("failure", ["open", "read", "writer", "show", "manifest"])
def test_record_failure_cleans_resources(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(recorder, "VIDEO_DIR", tmp_path)
    man = write_manifest(tmp_path / "manifest.csv", [("old.mp4", "good", "webcam")])
    original = man.read_bytes()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cap = fake_camera(monkeypatch, recorder, [(True, frame), (failure != "read", frame)],
                      opened=failure != "open")
    writer = Mock()
    writer.isOpened.return_value = failure != "writer"
    def make_writer(path, *args):
        Path(path).write_bytes(b"video")
        return writer
    monkeypatch.setattr(recorder.cv2, "VideoWriter", make_writer)
    show_error = RuntimeError("show failed") if failure == "show" else None
    monkeypatch.setattr(recorder.cv2, "imshow", Mock(side_effect=show_error))
    monkeypatch.setattr(recorder.cv2, "waitKey", lambda *a: ord("q"))
    destroy = Mock()
    monkeypatch.setattr(recorder.cv2, "destroyAllWindows", destroy)
    if failure == "manifest":
        monkeypatch.setattr(recorder, "atomic_csv", Mock(side_effect=OSError("write failed")))
    with pytest.raises((RuntimeError, OSError)):
        recorder.record("good", seconds=1)
    cap.release.assert_called_once()
    destroy.assert_called_once()
    if failure != "open":
        writer.release.assert_called_once()
    assert man.read_bytes() == original
    assert list(tmp_path.iterdir()) == [man]


def test_record_success_appends_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "VIDEO_DIR", tmp_path)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cap = fake_camera(monkeypatch, recorder, [(True, frame), (True, frame)])
    writer = Mock()
    writer.isOpened.return_value = True
    def create(path, *args):
        Path(path).write_bytes(b"video")
        return writer
    monkeypatch.setattr(recorder.cv2, "VideoWriter", create)
    monkeypatch.setattr(recorder.cv2, "imshow", Mock())
    monkeypatch.setattr(recorder.cv2, "waitKey", lambda *a: ord("q"))
    monkeypatch.setattr(recorder.cv2, "destroyAllWindows", Mock())
    recorder.record("good", seconds=1)
    assert (tmp_path / "webcam_good_1.mp4").read_bytes() == b"video"
    assert read_manifest(tmp_path / "manifest.csv").iloc[0].label == "good"
    cap.release.assert_called_once()
    writer.release.assert_called_once()


@pytest.mark.parametrize("failure", ["open", "empty", "inference"])
def test_evaluation_releases_capture_on_failure(tmp_path, monkeypatch, failure):
    path = tmp_path / "video.mp4"
    path.touch()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cap = fake_camera(monkeypatch, predictor, [(failure != "empty", frame)], opened=failure != "open")
    model = Mock()
    model.predict_frame.side_effect = RuntimeError("inference failed")
    with pytest.raises(RuntimeError):
        predictor.evaluate_video(path, predictor=model, save_csv=tmp_path / "frames.csv")
    cap.release.assert_called_once()
    model.close.assert_not_called()  # caller owns supplied predictor
    assert not (tmp_path / "frames.csv").exists()


@pytest.mark.parametrize("name", ["A", "B"])
def test_real_released_model_inference(name):
    """Actual weights, trusted transformer, synthetic feature input; no private data/CDN/camera."""
    model = predictor.PosturePredictor(name, use_mediapipe=False)
    try:
        raw = model.transformer["mediapipe"]["medians"].to_dict()
        vec = np.zeros(576) if name == "B" else None
        probs = model.predict_features(raw, vec)
        assert probs.shape == (4,)
        assert np.isfinite(probs).all() and (probs >= 0).all()
        np.testing.assert_allclose(probs.sum(), 1., atol=1e-6)
    finally:
        model.close()
