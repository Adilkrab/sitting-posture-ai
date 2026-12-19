from posture.data.dataset import build_index, parse_condition


def test_parse_condition():
    assert parse_condition("dim_side_20261208-141502-123.jpg") == "dim_side"
    assert parse_condition("bright_diag_jacket_20261208-141502-123.jpg") == "bright_diag_jacket"


def test_build_index(tmp_path):
    for p, label in [("P01", "upright"), ("P02", "slouched"), ("P02", "not_a_label")]:
        d = tmp_path / p / label
        d.mkdir(parents=True)
        (d / "bright_front_20260101-000000-000.jpg").write_bytes(b"")
    idx = build_index(tmp_path, ["upright", "slouched"])
    assert len(idx) == 2
    assert set(idx.lighting) == {"bright"}
    assert set(idx.angle) == {"front"}
