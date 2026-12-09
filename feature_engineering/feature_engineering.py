# Input are MediaPipe features (method 1) and MobileNetV3 features (method 2)
# Consists of 2 outputs, Set A (MediaPipe only for Model A) and Set B (MediaPipe + MobileNetV3 for Model B)
# To avoid data leakage, split by participant (no person repreated for train and test sets)
# and also, split is decided first, then PCA are fitted on train only

#inmprting the libraries 
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

# configuring the path
LAB = Path(__file__).resolve().parent.parent
MEDIAPIPE_CSV = LAB / "mediapipe_group" / "outputs" / "mediapipe_features.csv"
MOBILENET_PRE_CSV = LAB / "outputs" / "mobilenet_pretrained_features.csv"   # 576 numbers per image
MOBILENET_FT_CSV = LAB / "outputs" / "mobilenet_finetuned_features.csv"     # 128 numbers per image
SPLIT_CSV = LAB / "outputs" / "split.csv"

OUT_DIR = LAB / "outputs" / "feature_engineering"
MODEL_DIR = LAB / "models" / "feature_engineering"

CLASSES = ["good", "side_lean", "slouching", "slumping"]
INFO_COLS = ["image_id", "participant_id", "label", "label_binary", "posture_type", "split"]

# columns in the MediaPipe file that are not about posture
# (image size only tells which camera was used)
NOT_FEATURES = ["participant_id", "label", "label_binary", "posture_type",
                "filepath", "image_width", "image_height"]


# load data and use the participant-based split
def load_data():
    mp = pd.read_csv(MEDIAPIPE_CSV).set_index("image_id")
    pre = pd.read_csv(MOBILENET_PRE_CSV).set_index("image_id")
    ft = pd.read_csv(MOBILENET_FT_CSV).set_index("image_id")
    split = pd.read_csv(SPLIT_CSV)

    # We reuse split.csv from the MobileNet part, because the fine-tuned MobileNet
    # was trained on those train participants. A new split would cause leakage.

    # keep only images that both methods have (MediaPipe could not detect 11 images)
    # so Set A and Set B use exactly the same images
    common = split[split["image_id"].isin(mp.index) & split["image_id"].isin(pre.index)
                   & split["image_id"].isin(ft.index)]
    info = mp.loc[common["image_id"], ["participant_id", "label", "label_binary", "posture_type"]]
    info = info.reset_index().merge(common, on="image_id").sort_values("image_id").reset_index(drop=True)

    # checking whether both methods give the same label
    if (pre.loc[info["image_id"], "label"].values != info["label"].values).any():
        raise ValueError("MediaPipe and MobileNet files have different labels for some images")

    # checking whether every participant is in only one split
    splits_per_person = info.groupby("participant_id")["split"].nunique()
    if (splits_per_person > 1).any():
        raise ValueError("Data leakage! Participant in more than one split: "
                         + str(list(splits_per_person[splits_per_person > 1].index)))

    return info, mp, pre, ft


# MediaPipe features (used in Set A and Set B)
def fit_mediapipe(train):
    columns = [c for c in train.columns if c not in NOT_FEATURES]
    # remove columns with more than 50% missing values (elbow angles, wrist distance)
    columns = [c for c in columns if train[c].isna().mean() <= 0.5]
    # remove columns that never change
    columns = [c for c in columns if train[c].std() > 0]

    medians = train[columns].median() # used to fill missing values
    scaler = StandardScaler().fit(train[columns].fillna(medians).values)
    return {"columns": columns, "medians": medians, "scaler": scaler}


def apply_mediapipe(t, rows):
    X = rows.reindex(columns=t["columns"]).fillna(t["medians"])
    return t["scaler"].transform(X.values)


# MobileNetV3 features (only for Set B)
def fit_mobilenet(train, pca_variance=None):
    columns = [c for c in train.columns if c.startswith("mnv3")]
    scaler = StandardScaler().fit(train[columns].values)
    pca = None
    if pca_variance:      # describes the proportion to keep (example: 0.90 means keep 90% of the variance)
        pca = PCA(n_components=pca_variance, random_state=42)
        pca.fit(scaler.transform(train[columns].values))
    return {"columns": columns, "scaler": scaler, "pca": pca}


def apply_mobilenet(t, X):
    X = t["scaler"].transform(X)
    if t["pca"] is not None:
        X = t["pca"].transform(X)
    return X


def mobilenet_names(t):
    if t["pca"] is not None:
        return [f"mnv_pc{i}" for i in range(t["pca"].n_components_)]
    return t["columns"]


# build a feature set (fit on train rows and then apply to all rows)
def build_set(info, mp, mobilenet=None, pca_variance=None):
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


def val_score(data):
    # check using logistic regression: train on train, score on val
    # (only to compare feature options, not the final model)
    features = [c for c in data.columns if c not in INFO_COLS]
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    clf.fit(train[features].values, train["label"])
    pred = clf.predict(val[features].values)
    return round(accuracy_score(val["label"], pred), 4), round(f1_score(val["label"], pred, average="macro"), 4)

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    info, mp, pre, ft = load_data()
    info.to_csv(OUT_DIR / "split_record.csv", index=False)
    people = info.groupby(["participant_id", "split"]).size().rename("n_images").reset_index()
    people.sort_values(["split", "participant_id"]).to_csv(OUT_DIR / "split_participants.csv", index=False)
    print(f"{len(info)} images")
    for s in ["train", "val", "test"]:
        print(f"  {s:5s}: {', '.join(sorted(info.loc[info['split'] == s, 'participant_id'].unique()))}")

    # Set A accuracy and F1 Score 
    set_a, t_a = build_set(info, mp)
    acc, f1 = val_score(set_a)
    print(f"Set A: {len(t_a['mediapipe']['columns'])} features, val acc {acc}, val F1 {f1}")

    # Set B PCA (80/90/95%) and the fine-tuned MobileNet (keep the best on val)
    options = [("pretrained", 0.80), ("pretrained", 0.90), ("pretrained", 0.95), ("finetuned", None)]
    results = []
    best = None
    for kind, var in options:
        mobilenet = pre if kind == "pretrained" else ft
        data, t = build_set(info, mp, mobilenet, var)
        t["mobilenet_kind"] = kind
        acc, f1 = val_score(data)
        name = f"PCA {int(var * 100)}% var (pretrained 576-d)" if var else "Fine-tuned 128-d (no PCA)"
        n_mnv = len(mobilenet_names(t["mobilenet"]))
        n_total = data.shape[1] - len(INFO_COLS)
        results.append({"variant": name, "mobilenet_kind": kind, "pca_variance": var,
                        "mobilenet_dims": n_mnv, "total_dims": n_total,
                        "val_accuracy": acc, "val_macro_F1": f1})
        print(f"Set B {name:34s}: {n_total} features, val acc {acc}, val F1 {f1}")
        if best is None or f1 > best[2]["val_macro_F1"]:
            best = (data, t, results[-1])
    set_b, t_b, best_result = best
    print("Set B chosen:", best_result["variant"])
    results = pd.DataFrame(results)
    results.to_csv(OUT_DIR / "set_B_variant_comparison.csv", index=False)

    # save datasets and fitted scaler/PCA 
    for name, data in [("A", set_a), ("B", set_b)]:
        for s in ["train", "val", "test"]:
            data[data["split"] == s].to_csv(OUT_DIR / f"set_{name}_{s}.csv", index=False)
    joblib.dump(t_a, MODEL_DIR / "set_A_transformer.joblib")
    joblib.dump(t_b, MODEL_DIR / "set_B_transformer.joblib")

    summary = {
        "n_images": len(info),
        "split_counts": info["split"].value_counts().to_dict(),
        "class_counts_per_split": info.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict("index"),
        "excluded_images_no_mediapipe": sorted(set(pre.index) - set(info["image_id"])),
        "set_A_features": len(t_a["mediapipe"]["columns"]),
        "set_B_features": set_b.shape[1] - len(INFO_COLS),
        "set_B_chosen": best_result["variant"],
        "mediapipe_columns_dropped": [c for c in mp.columns if c not in NOT_FEATURES
                                      and c not in t_a["mediapipe"]["columns"]],
        "fitted_on_train_rows": int((info["split"] == "train").sum()),
    }
    with open(OUT_DIR / "feature_engineering_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_figures(pre, info, results)
    print("Saved to", OUT_DIR, "and", MODEL_DIR)


def make_figures(pre, info, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (OUT_DIR / "figures").mkdir(exist_ok=True)

    # how much variance PCA keeps for each number of components (train only)
    train = pre.loc[info.loc[info["split"] == "train", "image_id"]]
    X = StandardScaler().fit_transform(train[[c for c in train.columns if c.startswith("mnv3")]].values)
    cumulative = np.cumsum(PCA(random_state=42).fit(X).explained_variance_ratio_)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(cumulative) + 1), cumulative)
    for v in [0.80, 0.90, 0.95]:
        k = int(np.searchsorted(cumulative, v) + 1)
        plt.axhline(v, ls=":", color="grey", lw=0.8)
        plt.annotate(f"{int(v * 100)}% -> {k} PCs", (k, v), xytext=(5, -12), textcoords="offset points", fontsize=8)
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA on MobileNetV3 features (train participants only)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figures" / "pca_explained_variance.png", dpi=150)
    plt.close()

    # PCA vs fine-tuned MobileNet
    plt.figure(figsize=(7, 3.5))
    plt.barh(results["variant"], results["val_macro_F1"])
    plt.xlabel("Validation macro-F1 (logistic regression check)")
    plt.title("MobileNetV3 reduction: PCA vs fine-tuning")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figures" / "set_B_variant_comparison.png", dpi=150)
    plt.close()



def load_set(set_name="A", split="train"):
    """Returns X, y, participant ids. y is a number: 0=good 1=side_lean 2=slouching 3=slumping"""
    df = pd.read_csv(OUT_DIR / f"set_{set_name}_{split}.csv")
    features = [c for c in df.columns if c not in INFO_COLS]
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    return df[features].values.astype("float32"), y, df["participant_id"].values


_loaded = {}


def transform_live(set_name, mediapipe_features, mobilenet_vector=None):
    """
    For the real-time app: one webcam frame -> one row ready for the model.
      mediapipe_features : dict from mediapipe_preprocessing.extract_features_from_image()
      mobilenet_vector   : output of posture_mobilenet.PostureFeatureExtractor (Set B only)
    """
    if set_name not in _loaded: # load the saved scaler/PCA only once, not every frame
        _loaded[set_name] = joblib.load(MODEL_DIR / f"set_{set_name}_transformer.joblib")
    t = _loaded[set_name]
    X = apply_mediapipe(t["mediapipe"], pd.DataFrame([mediapipe_features]))
    if set_name == "B":
        X_mnv = apply_mobilenet(t["mobilenet"], np.asarray(mobilenet_vector, dtype=float).reshape(1, -1))
        X = np.hstack([X, X_mnv])
    return X.astype("float32")


if __name__ == "__main__":
    main()
