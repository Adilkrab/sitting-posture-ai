"""Recover original private inputs from the team baseline and augment training photos."""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

# The real-photo augmentation path uses TensorFlow; initialize it before
# importing sklearn (the normal source-table restore does not need it).
if __name__ == "__main__" and "--augment" in sys.argv:
    import tensorflow  # noqa: F401

import pandas as pd
from augmentation import generate, preflight

import feature_engineering as fe

sys.path.insert(0, str(fe.LAB))
BASELINE = "9889b3af8c393912be13936e5d57454c9a66def2"
TABLES = ("outputs/metadata_clean.csv", "outputs/split.csv",
          "outputs/feature_engineering/split_record.csv",
          "mediapipe_group/outputs/mediapipe_features.csv",
          "outputs/mobilenet_pretrained_features.csv")


def restore_sources():
    # No checkout, network access or writes to tracked files.
    """Keep bundled tables and recover missing ones from the original local Git commit."""
    fe.SOURCE.mkdir(parents=True, exist_ok=True)
    for path in TABLES:
        dest = fe.SOURCE / Path(path).name
        if not dest.exists():
            data = subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=fe.LAB)
            with dest.open("xb") as stream:
                stream.write(data)


def main():
    """Load bundled tables or explicitly check raw photographs and generate or verify variants."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-root", type=Path, default=fe.LAB / "data/raw")
    parser.add_argument("--check", action="store_true", help="Validate eligible paths without generating variants")
    parser.add_argument("--augment", action="store_true", help="Create the training-only augmentation cache")
    args = parser.parse_args()
    restore_sources()
    info, mp, _ = fe.load_data()
    print("Eligible images", info.split.value_counts().to_dict())
    if not (args.check or args.augment):
        return
    report = preflight(info, args.images_root)
    eligible = report[report.eligible]
    missing = eligible[eligible.status != "available"]
    if len(missing):
        raise ValueError(f"Unresolved eligible paths: {missing.image_id.head().tolist()}")
    train = eligible[eligible.split == "train"]
    print("Resolved", len(eligible), "eligible originals including", len(train), "training photos")
    if fe.AUGMENTATION.exists():
        rows, _, _ = fe.load_data(fe.AUGMENTATION)
        manifest = pd.read_csv(fe.AUGMENTATION / "manifest.csv")
        hashes = manifest.groupby("source_image_id").source_hash
        if not hashes.nunique().eq(1).all():
            raise ValueError("Conflicting source hashes")
        expected = hashes.first()
        for row in train.itertuples():
            if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != expected[row.image_id]:
                raise ValueError(f"Photo changed: {row.image_id}")
        print("Verified cached variants", rows.augmented.sum())
    elif args.augment and not args.check:
        generate(fe.AUGMENTATION, train, mp, 2, 42, {})


if __name__ == "__main__":
    main()
