import numpy as np

from posture.features.geometry import (
    GEOMETRY_FEATURES,
    L_EAR,
    L_HIP,
    L_SHOULDER,
    NOSE,
    R_EAR,
    R_HIP,
    R_SHOULDER,
    geometric_features,
    normalized_landmarks,
)


def make_pose(head_dx=0.0, trunk_dx=0.0):
    """Synthetic front-facing pose (image coords, y down)."""
    lm = np.zeros((33, 4))
    lm[:, 3] = 1.0
    lm[L_HIP, :2], lm[R_HIP, :2] = [0.55, 0.8], [0.45, 0.8]
    lm[L_SHOULDER, :2] = [0.6 + trunk_dx, 0.5]
    lm[R_SHOULDER, :2] = [0.4 + trunk_dx, 0.5]
    lm[L_EAR, :2] = [0.53 + trunk_dx + head_dx, 0.35]
    lm[R_EAR, :2] = [0.47 + trunk_dx + head_dx, 0.35]
    lm[NOSE, :2] = [0.5 + trunk_dx + head_dx, 0.36]
    return lm


def feats(**kw):
    return dict(zip(GEOMETRY_FEATURES, geometric_features(make_pose(**kw))))


def test_upright_is_vertical_and_level():
    f = feats()
    assert abs(f["neck_inclination"]) < 1e-6
    assert abs(f["trunk_inclination"]) < 1e-6
    assert abs(f["shoulder_tilt"]) < 1e-6


def test_forward_head_increases_neck_angle():
    assert feats(head_dx=0.1)["neck_inclination"] > 20


def test_lateral_lean_sign():
    assert feats(trunk_dx=0.1)["trunk_lateral_tilt"] > 0
    assert feats(trunk_dx=-0.1)["trunk_lateral_tilt"] < 0


def test_normalized_landmarks_translation_invariant():
    a = make_pose()
    b = a.copy()
    b[:, :2] += 0.1
    assert np.allclose(normalized_landmarks(a), normalized_landmarks(b))


def test_low_visibility_landmarks_zeroed():
    lm = make_pose()
    lm[NOSE, 3] = 0.1
    xy = normalized_landmarks(lm, min_visibility=0.3).reshape(-1, 2)
    assert np.all(xy[NOSE] == 0)
