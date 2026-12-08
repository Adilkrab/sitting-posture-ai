import numpy as np
import pandas as pd
import pytest

from posture.features.engineering import (
    FeaturePipeline,
    assert_no_leakage,
    leave_one_participant_out,
    participant_split,
)


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "participant": np.repeat([f"P{i:02d}" for i in range(10)], 20),
        "x": rng.normal(size=200),
    })


def test_participant_split_has_no_overlap(df):
    split = participant_split(df, test_size=0.2, val_size=0.2, seed=0)
    groups = df.participant.to_numpy()
    sets = {k: set(groups[v]) for k, v in split.items()}
    assert not (sets["train"] & sets["test"])
    assert not (sets["train"] & sets["val"])
    assert not (sets["val"] & sets["test"])
    assert sum(len(v) for v in split.values()) == len(df)


def test_leakage_is_detected():
    groups = np.array(["P1", "P1", "P2"])
    with pytest.raises(ValueError):
        assert_no_leakage(groups, {"train": np.array([0]), "test": np.array([1, 2])})


def test_lopo_holds_out_one_participant(df):
    folds = list(leave_one_participant_out(df))
    assert len(folds) == 10
    for p, tr, te in folds:
        assert set(df.participant.iloc[te]) == {p}
        assert p not in set(df.participant.iloc[tr])


def test_pipeline_fits_on_train_only_and_fuses():
    rng = np.random.default_rng(1)
    mp_tr, mp_te = rng.normal(5, 2, (100, 10)), rng.normal(5, 2, (20, 10))
    cnn_tr, cnn_te = rng.normal(size=(100, 64)), rng.normal(size=(20, 64))

    a = FeaturePipeline(use_cnn=False).fit(mp_tr)
    assert a.transform(mp_te).shape == (20, 10)
    assert np.allclose(a.transform(mp_tr).mean(0), 0, atol=1e-5)

    b = FeaturePipeline(pca_variance=0.9, use_cnn=True).fit(mp_tr, cnn_tr)
    out = b.transform(mp_te, cnn_te)
    assert out.shape == (20, 10 + b.n_cnn_components)
    assert 0 < b.n_cnn_components < 64
