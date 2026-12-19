"""Shared train-only transforms and feature tables for the two posture models."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

LAB = Path(__file__).resolve().parent.parent
SOURCE = LAB / "data/processed/source"
AUGMENTATION = SOURCE.parent / "augmentation"
MEDIAPIPE_CSV = SOURCE / "mediapipe_features.csv"
MOBILENET_PRE_CSV = SOURCE / "mobilenet_pretrained_features.csv"
SPLIT_CSV = SOURCE / "split.csv"
OUT_DIR = SOURCE.parent / "features"
CLASSES = ["good", "side_lean", "slouching", "slumping"]
INFO_COLS = ["image_id", "participant_id", "label", "label_binary", "posture_type", "split"]


IDENTITY = ["participant_id", "label", "label_binary", "posture_type"]
DEFAULTS = dict(flip_probability=0.5, brightness=0.2, contrast=0.2, zoom=0.1, translation=0.05, noise=3.0)
PRE = [f"mnv3pre_{i}" for i in range(576)]


def indexed(path):
    """Read CSV rows keyed by unique image IDs to keep feature joins one-to-one."""
    frame = pd.read_csv(path).set_index("image_id")
    if frame.index.hasnans or not frame.index.is_unique:
        raise ValueError(f"Missing or duplicate image IDs: {path}")
    return frame


def validate(rows: pd.DataFrame) -> None:
    """Reject cross-split participants, ambiguous sources and augmented evaluation rows."""
    if rows[INFO_COLS + ["source_image_id"]].isna().any().any() or rows.image_id.duplicated().any():
        raise ValueError("Missing metadata or duplicate image IDs")
    if (not rows.label.isin(CLASSES).all() or not rows.split.isin(["train", "val", "test"]).all()
            or not rows.augmented.isin([True, False]).all()
            or not rows.label.eq(rows.posture_type).all()
            or not rows.label_binary.eq(np.where(rows.label == "good", "good", "bad")).all()):
        raise ValueError("Unknown label or split")
    for group in ("participant_id", "source_image_id"):
        if rows.groupby(group).split.nunique().gt(1).any():
            raise ValueError(f"Split overlap: {group}")
    aug = rows[rows.augmented]
    originals = rows[~rows.augmented].set_index("image_id")
    if (originals.source_image_id != originals.index).any() or (aug.split != "train").any():
        raise ValueError("Invalid source or augmented evaluation row")
    expected = originals.reindex(aug.source_image_id)
    for col in IDENTITY + ["split"]:
        if not np.array_equal(aug[col].values, expected[col].values):
            raise ValueError(f"Source mismatch: {col}")


def check_keys(info, features):
    """Require matching image IDs, participant IDs and labels across feature tables."""
    if not info.index.isin(features.index).all():
        raise ValueError(f"Missing features for {list(info.index.difference(features.index)[:3])}")
    for key in IDENTITY:
        if not np.array_equal(info[key].values, features.loc[info.index, key].values):
            raise ValueError(f"Inconsistent {key}")


def load_data(augmentation: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the eligible originals and optional accepted training variants.
    Return metadata, raw pose features and the 576-column visual table. Both feature
    tables are keyed by image ID. No preprocessing statistics are fitted here."""
    meta = indexed(SOURCE / "metadata_clean.csv")
    split = indexed(SPLIT_CSV)
    mp, pre = indexed(MEDIAPIPE_CSV), indexed(MOBILENET_PRE_CSV)
    if len(meta.index.symmetric_difference(split.index)) or not mp.index.isin(meta.index).all():
        raise ValueError("Metadata and split IDs disagree")
    info = meta[IDENTITY].join(split).sort_index()
    info["source_image_id"] = info.index
    info["augmented"] = False
    validate(info.reset_index())
    info = info.loc[info.index.isin(mp.index)]
    baseline = indexed(SOURCE / "split_record.csv")
    if len(info.index.symmetric_difference(baseline.index)) or not info.split.equals(baseline.loc[info.index, "split"]):
        raise ValueError("Eligible originals or assignments changed from baseline")
    check_keys(info, baseline)
    if info.split.value_counts().to_dict() != {"train": 616, "val": 132, "test": 213}:
        raise ValueError("Expected the original participant split")
    if augmentation is not None:
        summary = json.loads((augmentation / "quality_report.json").read_text())
        if (summary["seed"], summary["variants"], summary["settings"]) != (42, 2, DEFAULTS):
            raise ValueError("Unexpected augmentation settings")
        manifest = indexed(augmentation / "manifest.csv")
        if (not manifest.status.isin(["accepted", "rejected"]).all()
                or manifest.index.isin(meta.index.union(info.index)).any()):
            raise ValueError("Invalid augmentation IDs or statuses")
        if manifest.duplicated(["source_image_id", "variant"]).any():
            raise ValueError("Duplicate source variant")
        hashes = manifest.loc[manifest.status == "accepted", "image_hash"]
        if hashes.isna().any() or not hashes.is_unique:
            raise ValueError("Missing or duplicate accepted image hash")
        extra = manifest[IDENTITY + ["split", "source_image_id"]].assign(augmented=True)
        validate(pd.concat([info, extra]).reset_index())
        counts = extra.groupby("source_image_id").size()
        if not counts.reindex(info[info.split == "train"].index).eq(summary["variants"]).all():
            raise ValueError("Incomplete variant coverage")
        accepted = extra[manifest.status == "accepted"]
        if len(accepted) != 1196 or len(accepted) != summary["accepted"]:
            raise ValueError("Unexpected accepted image count")
        info = pd.concat([info, accepted])
        for table, name in [(mp, "mediapipe"), (pre, "mobilenet_pretrained")]:
            add = indexed(augmentation / f"{name}_features.csv")
            if len(accepted.index.symmetric_difference(add.index)) or set(table.columns) != set(add.columns):
                raise ValueError(f"Unexpected IDs or schema: {name}")
            combined = pd.concat([table, add[table.columns]], verify_integrity=True)
            if name == "mediapipe":
                mp = combined
            else:
                pre = combined
    for frame in (mp, pre):
        check_keys(info, frame)
    info = info.reset_index()
    validate(info)
    vectors = pre.loc[info.image_id, PRE]
    if not np.isfinite(vectors.values).all():
        raise ValueError("Non-finite pretrained features")
    return info, mp, vectors


GEOMETRIC = (
    "shoulder_width_norm", "shoulder_midpoint_x", "shoulder_midpoint_y",
    "nose_to_shoulder_y", "eye_to_shoulder_y", "ear_to_shoulder_y", "nose_to_shoulder_z",
    "eye_to_shoulder_width_ratio", "ear_to_shoulder_width_ratio", "nose_x_offset",
    "abs_nose_x_offset", "eye_x_offset", "shoulder_y_asymmetry", "shoulder_tilt_deg",
    "abs_shoulder_tilt_deg", "head_roll_deg", "abs_head_roll_deg", "neck_lean_deg",
    "abs_neck_lean_deg", "face_vertical_span", "head_pitch_ratio",
)


def require_geometric_columns(rows, columns):
    """Reject missing or ambiguous input columns; individual NaNs remain imputable."""
    missing = [column for column in columns if column not in rows.columns]
    if missing:
        raise ValueError("Missing selected MediaPipe columns: " + ", ".join(missing))
    if not rows.columns.is_unique:
        raise ValueError("Duplicate MediaPipe feature columns")


def fit_mediapipe(train: pd.DataFrame) -> dict:
    """Fit medians and a standardizer on the 21 ordered training features."""
    columns = list(GEOMETRIC)
    require_geometric_columns(train, columns)
    if train[columns].isna().all().any():
        raise ValueError("Cannot impute an entirely missing geometric feature")
    medians = train[columns].median() # used to fill missing values
    scaler = StandardScaler().fit(train[columns].fillna(medians).values)
    return {"mode": "geometric", "columns": columns, "medians": medians, "scaler": scaler}


def apply_mediapipe(t: dict, rows: pd.DataFrame) -> np.ndarray:
    """Select columns in saved order, impute individual NaNs and standardize each row."""
    require_geometric_columns(rows, t["columns"])
    X = rows.loc[:, t["columns"]].fillna(t["medians"])
    return t["scaler"].transform(X.values)


# MobileNetV3 features (only for Set B)
def fit_mobilenet(train, pca_variance=None):
    """Fit the visual scaler and optional variance-based PCA using training rows only."""
    columns = [c for c in train.columns if c.startswith("mnv3")]
    scaler = StandardScaler().fit(train[columns].values)
    pca = None
    if pca_variance:      # describes the proportion to keep (example: 0.90 means keep 90% of the variance)
        pca = PCA(n_components=pca_variance, random_state=42)
        pca.fit(scaler.transform(train[columns].values))
    return {"columns": columns, "scaler": scaler, "pca": pca}


def apply_mobilenet(t, X):
    """Transform a batch in the original embedding column order using the fitted scaler and PCA."""
    X = t["scaler"].transform(X)
    if t["pca"] is not None:
        X = t["pca"].transform(X)
    return X


def mobilenet_names(t):
    """Return visual column names in the order produced by the fitted transform."""
    if t["pca"] is not None:
        return [f"mnv_pc{i}" for i in range(t["pca"].n_components_)]
    return t["columns"]


# build a feature set (fit on train rows and then apply to all rows)
def build_set(
    info: pd.DataFrame, mp: pd.DataFrame, mobilenet: pd.DataFrame | None = None, pca_variance: float | None = 0.90
) -> tuple[pd.DataFrame, dict]:
    """Fit on training IDs and transform all splits in metadata order.
    Return a labelled table and fitted transformer. Model B appends visual
    features after the 21 geometric columns."""
    train_ids = info.loc[info["split"] == "train", "image_id"]
    all_ids = info["image_id"]

    t = {"set": "A" if mobilenet is None else "B", "classes": CLASSES}
    t["mediapipe"] = fit_mediapipe(mp.loc[train_ids])
    X = apply_mediapipe(t["mediapipe"], mp.loc[all_ids])
    names = list(t["mediapipe"]["columns"])

    if mobilenet is not None:
        t["mobilenet"] = fit_mobilenet(mobilenet.loc[train_ids], pca_variance)
        X_mnv = apply_mobilenet(t["mobilenet"], mobilenet.loc[all_ids, t["mobilenet"]["columns"]].values)
        X = np.hstack([X, X_mnv])           # join the two blocks side by side
        names += mobilenet_names(t["mobilenet"])

    data = pd.concat([info.reset_index(drop=True), pd.DataFrame(X, columns=names)], axis=1)
    return data, t


def main():
    """Write one private table per split and the fitted transformer for each model."""
    info, mp, pre = load_data(AUGMENTATION)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in "AB":
        data, t = build_set(info[INFO_COLS], mp, pre if name == "B" else None)
        t["experiment"] = "E4"
        t["features"] = list(GEOMETRIC)
        if name == "B":
            t["mobilenet_kind"] = "pretrained"
            t["features"] += mobilenet_names(t["mobilenet"])
        if not np.isfinite(data[t["features"]].values).all():
            raise ValueError("Non-finite inputs")
        for split, rows in data.groupby("split"):
            rows.to_csv(OUT_DIR / f"set_{name}_{split}.csv", index=False)
        joblib.dump(t, OUT_DIR / f"set_{name}_transformer.joblib")
        print(name, len(t["features"]), data.split.value_counts().to_dict())


def transform_live(
    set_name: str, mediapipe_features: dict, mobilenet_vector: np.ndarray | None = None, *, transformer: dict
) -> np.ndarray:
    """Prepare one raw pose mapping and optional B embedding as a float32 batch of one."""
    t = transformer
    if t["set"] != set_name:
        raise ValueError("Wrong transformer for model")
    X = apply_mediapipe(t["mediapipe"], pd.DataFrame([mediapipe_features]))
    if set_name == "B":
        X_mnv = apply_mobilenet(t["mobilenet"], np.asarray(mobilenet_vector, dtype=float).reshape(1, -1))
        X = np.hstack([X, X_mnv])
    return X.astype("float32")


if __name__ == "__main__":
    main()
