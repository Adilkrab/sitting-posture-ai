from posture.app.recommendations import RECOMMENDATIONS, PostureMonitor, feature_tips


def test_smoothing_ignores_single_outlier():
    m = PostureMonitor(window=5)
    for t in range(4):
        m.update("upright", 0.9, now=t)
    assert m.update("slouched", 0.9, now=4)["posture"] == "upright"


def test_alert_only_after_persisting():
    m = PostureMonitor(window=3, alert_after_s=10)
    states = [m.update("slouched", 0.9, now=t) for t in range(15)]
    assert not states[3]["alert"]
    assert states[-1]["alert"]
    assert RECOMMENDATIONS["slouched"] in states[-1]["tips"]


def test_low_confidence_frames_ignored():
    m = PostureMonitor(window=3, min_confidence=0.6)
    m.update("upright", 0.9, now=0)
    assert m.update("lean_left", 0.3, now=1)["posture"] == "upright"


def test_every_label_has_a_recommendation():
    import json
    from pathlib import Path

    for model in ["model_A", "model_B"]:
        config = Path(__file__).resolve().parents[1] / "models" / model / f"{model}_config.json"
        assert set(json.loads(config.read_text())["classes"]) <= set(RECOMMENDATIONS)


def test_feature_tips():
    assert feature_tips({"neck_inclination": 40})
    assert feature_tips({"shoulder_tilt": -10})
    assert not feature_tips({"neck_inclination": 5, "shoulder_tilt": 1})
