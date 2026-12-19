"""Feature engineering: participant-based splitting, normalisation, PCA and fusion.

Leakage rules enforced here:
  * a participant appears in exactly one of train / val / test;
  * scalers and PCA are fitted on the training split only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def participant_split(df: pd.DataFrame, test_size: float, val_size: float, seed: int,
                      group_col: str = "participant") -> dict[str, np.ndarray]:
    """Return row indices for train / val / test, grouped by participant."""
    idx = np.arange(len(df))
    groups = df[group_col].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trval, test = next(gss.split(idx, groups=groups))

    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_rel, val_rel = next(gss_val.split(trval, groups=groups[trval]))
    split = {"train": trval[tr_rel], "val": trval[val_rel], "test": test}
    assert_no_leakage(groups, split)
    return split


def leave_one_participant_out(df: pd.DataFrame, group_col: str = "participant"):
    """Yield (participant, train_idx, test_idx) for cross-participant generalisation."""
    groups = df[group_col].to_numpy()
    for tr, te in LeaveOneGroupOut().split(np.arange(len(df)), groups=groups):
        yield groups[te[0]], tr, te


def assert_no_leakage(groups: np.ndarray, split: dict[str, np.ndarray]) -> None:
    names = list(split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(groups[split[a]]) & set(groups[split[b]])
            if overlap:
                raise ValueError(f"Participant leakage between {a} and {b}: {sorted(overlap)}")


@dataclass
class FeaturePipeline:
    """Fit-on-train transformer: scale MediaPipe features; scale + PCA MobileNet embeddings;
    concatenate (fusion) for Model B."""

    scaler: str = "standard"
    pca_variance: float = 0.95
    use_cnn: bool = False

    def __post_init__(self):
        make = StandardScaler if self.scaler == "standard" else MinMaxScaler
        self.mp_scaler = make()
        self.cnn_scaler = StandardScaler()
        self.pca = PCA(n_components=self.pca_variance, svd_solver="full")

    def fit(self, mp_feats: np.ndarray, cnn_feats: np.ndarray | None = None):
        self.mp_scaler.fit(mp_feats)
        if self.use_cnn:
            self.pca.fit(self.cnn_scaler.fit_transform(cnn_feats))
        return self

    def transform(self, mp_feats: np.ndarray, cnn_feats: np.ndarray | None = None) -> np.ndarray:
        parts = [self.mp_scaler.transform(mp_feats)]
        if self.use_cnn:
            parts.append(self.pca.transform(self.cnn_scaler.transform(cnn_feats)))
        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, mp_feats, cnn_feats=None):
        return self.fit(mp_feats, cnn_feats).transform(mp_feats, cnn_feats)

    @property
    def n_cnn_components(self) -> int:
        return int(self.pca.n_components_) if self.use_cnn else 0
