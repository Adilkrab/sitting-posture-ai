"""Training-only image augmentation, with the raw folder mounted read-only in practice."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import feature_engineering as fe
from feature_engineering import DEFAULTS, IDENTITY, PRE, SOURCE, indexed

CORE = ("nose", "left_eye", "right_eye", "left_shoulder", "right_shoulder")


def path_key(relative):
    # Windows/Drive exports may strip directory whitespace. Never change the ID or rename a file.
    """Normalize Windows path components for comparison while retaining the original image ID."""
    return tuple(part.rstrip(" .").casefold() for part in Path(relative).parts)


def preflight(info: pd.DataFrame, root: str | Path) -> pd.DataFrame:
    """Resolve metadata against raw files without renaming them.
    Return the original split and eligibility alongside each match. Missing,
    empty or ambiguous files are flagged before any images are augmented."""
    root = Path(root).resolve()
    files = defaultdict(list)
    for path in root.rglob("*"):
        if path.is_file() and path.resolve().is_relative_to(root):
            files[path_key(path.relative_to(root))].append(path)
    metadata = indexed(SOURCE / "metadata_clean.csv")
    split = indexed(fe.SPLIT_CSV)
    report = metadata.join(split).reset_index()
    report["eligible"] = report.image_id.isin(info.image_id)
    locations, states, methods = [], [], []
    for row in report.itertuples():
        relative = Path(row.filepath).relative_to("data/raw")
        matches = files[path_key(relative)]
        method = "direct"
        if len(matches) == 1 and matches[0].relative_to(root).as_posix() != relative.as_posix():
            method = "normalized_path"
        methods.append(method if len(matches) == 1 else "unresolved")
        locations.append(str(matches[0].resolve()) if len(matches) == 1 else "")
        if len(matches) > 1:
            states.append("ambiguous")
        elif not matches:
            states.append("missing")
        else:
            states.append("available" if matches[0].stat().st_size else "empty")
    report["path"] = locations
    report["status"] = states
    report["match_method"] = methods
    collisions = report.path.str.casefold().duplicated(keep=False) & report.path.ne("")
    report.loc[collisions, "status"] = "ambiguous"
    return report


def parameters(seed: int, options: dict) -> dict:
    """Draw a reproducible set of geometric and photometric changes for one variant."""
    rng = np.random.default_rng(seed)
    def draw(key):
        return float(rng.uniform(-options[key], options[key]))
    return dict(flip=bool(rng.random() < options["flip_probability"]),
                brightness=1 + draw("brightness"), contrast=1 + draw("contrast"),
                zoom=1 + draw("zoom"), tx=draw("translation"), ty=draw("translation"),
                noise_sigma=float(rng.uniform(0, options["noise"])))


def source_points(row: pd.Series) -> np.ndarray:
    # Undo the extractor's isotropic shoulder centering for a pre-warp crop check.
    """Recover five core landmark positions in pixels from shoulder-relative coordinates."""
    width, height = row.image_width, row.image_height
    origin = np.array([row.shoulder_midpoint_x * width, row.shoulder_midpoint_y * height])
    return origin + row.shoulder_width_norm * width * np.array(
        [[row[f"lm_{name}_x"], row[f"lm_{name}_y"]] for name in CORE])


def transform(image: np.ndarray, points: np.ndarray, params: dict, seed: int) -> np.ndarray:
    """Warp a BGR image and preserve the original resolution and uint8 pixel type.
    Points are in source pixels. The seed fixes the noise independently of the
    parameter draw. Raise ValueError when the warp crosses the core crop margin."""
    h, w = image.shape[:2]
    if not np.isfinite(points).all():
        raise ValueError("invalid_source_landmarks")
    matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), 0, params["zoom"])
    matrix[:, 2] += [params["tx"] * w, params["ty"] * h]
    mapped = (points @ matrix[:, :2].T + matrix[:, 2]) / [w, h]
    if np.any((mapped < 0.015) | (mapped > 0.985)):
        raise ValueError("core_landmark_crop")
    result = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if params["flip"]:
        result = cv2.flip(result, 1)
    # Keep peak memory bounded for the 32 MP sources. Preserve float32 arithmetic
    # and consume the same seed stream in row order.
    mean = result.mean(axis=(0, 1), dtype=np.float32, keepdims=True)
    rng = np.random.default_rng([seed, 1])
    for top in range(0, h, 128):
        strip = result[top:top+128]
        pixels = strip.astype(np.float32)
        pixels -= mean
        pixels *= params["contrast"]
        pixels += mean
        pixels *= params["brightness"]
        pixels += rng.standard_normal(pixels.shape, dtype=np.float32) * params["noise_sigma"]
        strip[:] = np.clip(np.rint(pixels), 0, 255)
    return result


def quality(image: np.ndarray, candidate: np.ndarray) -> None:
    """Reject extreme exposure or excessive loss of contrast or sharpness relative to the source."""
    def stats(frame):
        gray = cv2.cvtColor(cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return gray.mean(), gray.std(), cv2.Laplacian(gray, cv2.CV_32F).var()
    _, contrast, blur = stats(image)
    brightness, new_contrast, new_blur = stats(candidate)
    if not 25 <= brightness <= 235 or new_contrast < max(5, 0.55 * contrast) or new_blur < 0.25 * blur:
        raise ValueError("poor_exposure_contrast_or_blur")


def extract(candidate, pose, extractor):
    """Extract pose features and a 576-value visual embedding from the same transformed pixels."""
    import posture_mobilenet as pm
    from mediapipe_group import mediapipe_preprocessing as mpp
    features, diag = mpp.extract_features_from_image(candidate, pose=pose)
    if features is None:
        raise ValueError(diag["reason"])
    for idx in mpp.CORE_LANDMARKS.values():
        point = diag["pose_landmarks"].landmark[idx]
        if not (0 < point.x < 1 and 0 < point.y < 1):
            raise ValueError("detected_landmark_outside_frame")
    if not np.isfinite([features[k] for k in fe.GEOMETRIC]).all():
        raise ValueError("invalid_geometry")
    vector = pm.extract_from_frame(extractor, candidate)
    if not np.isfinite(vector).all() or vector.shape != (len(PRE),):
        raise ValueError("invalid_embedding")
    return features, dict(zip(PRE, vector, strict=True))


def generate(
    folder: Path, train: pd.DataFrame, mp: pd.DataFrame, variants: int, seed: int, options: dict
) -> None:
    """Create a training-only augmentation cache in a fresh directory.
    Check that all eligible training IDs are present with their original labels.
    Record every attempt in the manifest and include only unique accepted
    images in both feature tables. Validate the combined tables after writing."""
    import posture_mobilenet as pm
    from mediapipe_group import mediapipe_preprocessing as mpp
    eligible, _, _ = fe.load_data()
    expected = eligible[eligible.split == "train"].set_index("image_id")
    if (not train.split.eq("train").all() or not train.status.eq("available").all()
            or not train.image_id.is_unique or set(train.image_id) != set(expected.index)
            or not train.set_index("image_id").loc[expected.index, IDENTITY].equals(expected[IDENTITY])):
        raise ValueError("Supply the complete verified eligible original training partition")
    settings = {**DEFAULTS, **options}
    if (variants < 1 or set(settings) != set(DEFAULTS) or
            any(not 0 <= v <= (1 if k == "flip_probability" else DEFAULTS[k]) for k, v in settings.items())):
        raise ValueError("Invalid variants or unsafe augmentation settings")
    pm.set_seed(seed)
    extractor = pm.build_pretrained_extractor()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "images").mkdir()
    records, poses, vectors, hashes = [], [], [], set()
    if len(train) > 1:
        import tensorflow as tf
        extractor = tf.function(extractor, reduce_retracing=True)
    cv2.setNumThreads(2)
    with mpp.create_pose_detector(static_image_mode=True) as detector:
        for index, row in enumerate(train.itertuples(index=False), 1):
            if index % 25 == 0:
                print(f"Source {index}/{len(train)}, {len(poses)} accepted", flush=True)
            raw = Path(row.path).read_bytes()
            source_hash = hashlib.sha256(raw).hexdigest()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
            original = mp.loc[row.image_id]
            for n in range(variants):
                token = hashlib.sha256(f"{seed}/{row.image_id}/{n}".encode()).hexdigest()
                local_seed = int(token[:8], 16)
                name = "aug_" + token[:24]
                params = parameters(local_seed, settings)
                output = Path("images") / (name + ".png")
                keys = {key: getattr(row, key) for key in IDENTITY}
                keys["image_id"] = name
                entry = dict(**keys, split="train", source_image_id=row.image_id, variant=n,
                             source_hash=source_hash, seed=local_seed, **params, output_path=output.as_posix(),
                             status="rejected", rejection_reason="", image_hash="")
                records.append(entry)
                try:
                    if image is None or image.shape[:2] != (original.image_height, original.image_width):
                        raise ValueError("unreadable_or_unexpected_resolution")
                    candidate = transform(image, source_points(original), params, local_seed)
                    quality(image, candidate)
                    if np.array_equal(candidate, image):
                        raise ValueError("unchanged_image")
                    features, vector = extract(candidate, detector, extractor)
                    ok, encoded = cv2.imencode(".png", candidate)
                    if not ok:
                        raise ValueError("png_encoding_failed")
                    checksum = hashlib.sha256(encoded).hexdigest()
                    if checksum in hashes:
                        raise ValueError("duplicate_variant")
                except (ValueError, cv2.error) as exc:
                    entry["rejection_reason"] = str(exc)
                    continue
                with (folder / output).open("xb") as stream:
                    stream.write(encoded)
                hashes.add(checksum)
                entry.update(status="accepted", image_hash=checksum)
                poses.append(dict(**keys, filepath=output.as_posix(), **features))
                vectors.append(dict(**keys, **vector))
    manifest = pd.DataFrame(records)
    manifest.to_csv(folder / "manifest.csv", index=False)
    rejected = manifest[manifest.status == "rejected"]
    rejected.to_csv(folder / "rejected.csv", index=False)
    pd.DataFrame(poses).to_csv(folder / "mediapipe_features.csv", index=False)
    pd.DataFrame(vectors).to_csv(folder / "mobilenet_pretrained_features.csv", index=False)
    report = dict(variants=variants, seed=seed, settings=settings, accepted=len(poses),
                  rejected=len(rejected), reasons=rejected.rejection_reason.value_counts().to_dict())
    (folder / "quality_report.json").write_text(json.dumps(report, indent=2))
    print(report)
    fe.load_data(folder)
