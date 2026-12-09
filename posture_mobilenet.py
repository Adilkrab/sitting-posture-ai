"""
posture_mobilenet.py
====================
AI-Based Sitting Posture Detection System
Data preprocessing - Method 2: MobileNetV3 (transfer learning + fine-tuning)

Reusable by teammates:
    import posture_mobilenet as pm
    ext = pm.PostureFeatureExtractor("models/mnv3_finetuned_extractor.keras")
    vec = ext(frame_bgr)                     # one webcam frame  -> 1-D feature vector
    df  = pm.extract_from_paths(ext.model, meta)   # many images -> feature table

Contents
--------
1. build_metadata()            one table: image_id, filepath, label, participant_id
2. quality_check()             unreadable / duplicate / blurry / dark / bright / low-res checks
   contact_sheet()             thumbnails per label for manual label checking
3. preprocess_bgr()            the ONE preprocessing used for training AND real time
4. build_pretrained_extractor()  frozen ImageNet MobileNetV3 (transfer learning)
   fine_tune()                 two-stage fine-tuning on TRAIN participants only
5. extract_from_paths()        feature dataset with the same image_id/label as MediaPipe
   PostureFeatureExtractor     fast single-frame extractor for the OpenCV app
6. evaluate_classifier()       accuracy / precision / recall / F1 / confusion matrix
   grad_cam()                  what part of the image the network looks at
7. align_with_mediapipe()      check both feature sets use identical image IDs and labels
8. save_extractor() / load_extractor()
"""

import os
import re
import json
import time
import hashlib

import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# --------------------------------------------------------------------------
# Global settings - keep identical for the whole team
# --------------------------------------------------------------------------
IMG_SIZE = 224          # standard MobileNetV3 input size
VARIANT = "small"       # "small" -> 576-d (fast, good for webcam) | "large" -> 960-d
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic")
SEED = 42


def set_seed(seed=SEED):
    """Make results reproducible (same split, same initial weights)."""
    keras.utils.set_random_seed(seed)


# ==========================================================================
# 1. Metadata
# ==========================================================================
def default_participant_parser(filename):
    """
    Participant ID = text before the first '_' / '-' / space in the filename.
        'p03_good_012.jpg' -> 'p03'      'yisha_bad_5.jpg' -> 'yisha'
    Replace this function if your group named files differently.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    return re.split(r"[_\-\s]", stem)[0].lower()


def build_metadata(raw_dir, participant_parser=default_participant_parser,
                   participant_from_folder=False):
    """
    Supported folder layouts
      A) raw_dir/<label>/<image>                     (participant read from file name)
      B) raw_dir/<label>/<participant>/<image>       (set participant_from_folder=True)

    image_id = path relative to raw_dir (e.g. 'good/p03_good_012.jpg').
    It is unique and is THE key shared with the MediaPipe pipeline.
    """
    rows = []
    for label in sorted(os.listdir(raw_dir)):
        label_dir = os.path.join(raw_dir, label)
        if not os.path.isdir(label_dir) or label.startswith("."):
            continue
        for root, _, files in os.walk(label_dir):
            for fname in sorted(files):
                if not fname.lower().endswith(IMAGE_EXTS):
                    continue
                path = os.path.join(root, fname)
                rel = os.path.relpath(path, raw_dir).replace(os.sep, "/")
                if participant_from_folder and root != label_dir:
                    pid = os.path.basename(root).lower()
                else:
                    pid = participant_parser(fname)
                rows.append({"image_id": rel, "filepath": path, "label": label,
                             "participant_id": pid})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found under '{raw_dir}'. Expected {raw_dir}/<label>/<images>.")
    return df.sort_values("image_id").reset_index(drop=True)


# Folder-name normalisation: different teammates may type folder names slightly
# differently ("bad posture", "Bad_Posture", "side lean", "sideleaning" ...).
_LABEL_ALIASES = {
    "good": "good", "good_posture": "good", "goodposture": "good", "correct": "good",
    "bad": "bad", "bad_posture": "bad", "badposture": "bad", "incorrect": "bad",
    "side_lean": "side_lean", "sidelean": "side_lean", "side_leaning": "side_lean",
    "sideleaning": "side_lean", "lean": "side_lean", "leaning": "side_lean",
    "slouching": "slouching", "slouch": "slouching",
    "slumping": "slumping", "slump": "slumping",
}


def normalise_name(name):
    key = re.sub(r"[\s\-]+", "_", name.strip().lower())
    return _LABEL_ALIASES.get(key)


def build_metadata_by_participant(raw_dir, label_mode="type"):
    """
    Layout used by our group (one folder per participant):

        raw_dir/<participant>/good posture/[...]/<images>
        raw_dir/<participant>/bad posture/side lean/<images>
        raw_dir/<participant>/bad posture/slouching/<images>
        raw_dir/<participant>/bad posture/slumping/<images>

    Columns returned:
        image_id       relative path, e.g. 'qiyang/bad posture/side lean/IMG_01.jpg' (unique)
        filepath       full path
        participant_id participant folder name
        label_binary   good / bad
        posture_type   good / side_lean / slouching / slumping
        label          = posture_type (label_mode="type")  or  label_binary (label_mode="binary")

    Unknown folder names raise an error listing them, so nothing is silently mislabelled.
    """
    rows, unknown = [], set()
    for pid in sorted(os.listdir(raw_dir)):
        p_dir = os.path.join(raw_dir, pid)
        if not os.path.isdir(p_dir) or pid.startswith((".", "__")):
            continue
        for root, _, files in os.walk(p_dir):
            imgs = [f for f in files if f.lower().endswith(IMAGE_EXTS) and not f.startswith(".")]
            if not imgs:
                continue
            parts = os.path.relpath(root, p_dir).replace(os.sep, "/").split("/")
            names = [normalise_name(p) for p in parts]
            if names[0] is None or names[0] not in ("good", "bad"):
                unknown.add(f"{pid}/{'/'.join(parts)}")
                continue
            binary = names[0]
            if binary == "good":
                ptype = "good"
            else:
                sub = [n for n in names[1:] if n in ("side_lean", "slouching", "slumping")]
                if not sub:
                    if len(parts) > 1:
                        unknown.add(f"{pid}/{'/'.join(parts)}")
                        continue
                    ptype = "bad_unspecified"     # images directly inside 'bad posture'
                else:
                    ptype = sub[0]
            for f in sorted(imgs):
                path = os.path.join(root, f)
                rows.append({"image_id": os.path.relpath(path, raw_dir).replace(os.sep, "/"),
                             "filepath": path, "participant_id": pid.strip().lower(),
                             "label_binary": binary, "posture_type": ptype})
    if unknown:
        raise ValueError("Unrecognised folder names (rename them or add to _LABEL_ALIASES):\n  "
                         + "\n  ".join(sorted(unknown)))
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found under '{raw_dir}'. Expected {raw_dir}/<participant>/good posture/...")
    df["label"] = df["posture_type"] if label_mode == "type" else df["label_binary"]
    return df.sort_values("image_id").reset_index(drop=True)


# ==========================================================================
# 2. Data quality checks
# ==========================================================================
def _read_bgr(path):
    """cv2.imread fails on non-ASCII paths on some systems -> use imdecode."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _dhash_bits(gray, hash_size=8):
    """Difference hash: 64 bits that stay the same for visually identical photos."""
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def quality_check(meta, blur_threshold=60.0, dark_threshold=40, bright_threshold=220,
                  min_side=200, near_dup_bits=3):
    """
    Adds quality information to the metadata table.

    blur_score  : variance of the Laplacian. The Laplacian responds to edges;
                  a sharp photo has many strong edges -> high variance.
    brightness  : mean grey level 0-255.
    exact_dup_of: another image with identical bytes (MD5).
    near_dup_of : another image whose perceptual hash differs by <= near_dup_bits bits
                  (e.g. burst photos, re-saved copies).
    dup_label_conflict: duplicate pair with DIFFERENT labels -> likely labelling error.
    """
    out = meta.copy()
    n = len(out)
    readable = np.zeros(n, bool)
    width = np.full(n, np.nan); height = np.full(n, np.nan)
    blur = np.full(n, np.nan); bright = np.full(n, np.nan)
    md5s, hashes = [None] * n, [None] * n

    for i, path in enumerate(out["filepath"]):
        img = _read_bgr(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        readable[i] = True
        height[i], width[i] = img.shape[:2]
        blur[i] = cv2.Laplacian(gray, cv2.CV_64F).var()
        bright[i] = gray.mean()
        md5s[i] = _md5(path)
        hashes[i] = _dhash_bits(gray)

    ids = list(out["image_id"])
    exact, near = [None] * n, [None] * n
    first_md5 = {}
    for i, h in enumerate(md5s):
        if h is None:
            continue
        if h in first_md5:
            exact[i] = ids[first_md5[h]]
        else:
            first_md5[h] = i
    valid = [i for i in range(n) if hashes[i] is not None]
    if valid:
        H = np.stack([hashes[i] for i in valid])
        for a, i in enumerate(valid):
            if exact[i] is not None or a == 0:
                continue
            dist = np.count_nonzero(H[:a] != H[a], axis=1)
            j = np.flatnonzero(dist <= near_dup_bits)
            if j.size:
                near[i] = ids[valid[j[0]]]

    label_of = dict(zip(ids, out["label"]))
    out["readable"] = readable
    out["width"], out["height"] = width, height
    out["blur_score"], out["brightness"] = blur, bright
    out["exact_dup_of"], out["near_dup_of"] = exact, near
    out["dup_label_conflict"] = [bool(e or m) and label_of[e or m] != lab
                                 for e, m, lab in zip(exact, near, out["label"])]
    out["flag_unreadable"] = ~readable
    out["flag_blurry"] = blur < blur_threshold
    out["flag_dark"] = bright < dark_threshold
    out["flag_overexposed"] = bright > bright_threshold
    out["flag_low_res"] = (width < min_side) | (height < min_side)
    out["flag_duplicate"] = [bool(e or m) for e, m in zip(exact, near)]
    flag_cols = [c for c in out.columns if c.startswith("flag_")] + ["dup_label_conflict"]
    out["needs_review"] = out[flag_cols].any(axis=1)
    return out


def contact_sheet(meta, label, n=64, cols=8, thumb=160, out_path=None):
    """Thumbnails of one label in one picture -> spot wrongly labelled photos by eye."""
    sub = meta[meta["label"] == label].head(n)
    rows = max(1, int(np.ceil(len(sub) / cols)))
    sheet = np.full((rows * (thumb + 20), cols * thumb, 3), 255, np.uint8)
    for k, (_, r) in enumerate(sub.iterrows()):
        img = _read_bgr(r["filepath"])
        if img is None:
            continue
        y, x = (k // cols) * (thumb + 20), (k % cols) * thumb
        sheet[y:y + thumb, x:x + thumb] = cv2.resize(img, (thumb, thumb))
        cv2.putText(sheet, os.path.basename(r["filepath"])[:22], (x + 2, y + thumb + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    if out_path:
        cv2.imwrite(out_path, sheet)
    return sheet


# ==========================================================================
# 3. Preprocessing - identical for training and real-time use
# ==========================================================================
def preprocess_bgr(img_bgr, dtype="float32"):
    """
    OpenCV BGR image -> RGB, 224x224, pixel values 0-255.
    Keras MobileNetV3 contains its own Rescaling layer (include_preprocessing=True),
    so we must NOT divide by 255 or normalise here.
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return rgb.astype(dtype)


def load_image(path, dtype="float32"):
    img = _read_bgr(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return preprocess_bgr(img, dtype)


def load_images(paths, dtype="uint8"):
    """uint8 keeps memory 4x smaller than float32 (3000 images ~ 450 MB)."""
    return np.stack([load_image(p, dtype) for p in paths])


# ==========================================================================
# 4. Models
# ==========================================================================
def _backbone(weights="imagenet", variant=VARIANT):
    cls = (keras.applications.MobileNetV3Small if variant == "small"
           else keras.applications.MobileNetV3Large)
    return cls(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=weights,
               pooling="avg", include_preprocessing=True)


def build_pretrained_extractor(weights="imagenet", variant=VARIANT):
    """
    Transfer learning, version 1: frozen ImageNet backbone + global average pooling.
    No training on our data -> safe to run on all images (no leakage).
    """
    base = _backbone(weights, variant)
    base.trainable = False
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    out = base(inp, training=False)
    return keras.Model(inp, out, name=f"mnv3_{variant}_pretrained_extractor")


def build_augmenter():
    """
    Mild augmentation only. Posture is about body ANGLES, so a large rotation
    would turn an upright person into a 'leaning' one and corrupt the label.
    """
    return keras.Sequential([
        layers.RandomFlip("horizontal"),               # left lean <-> right lean, both bad
        layers.RandomRotation(0.02),                   # <= ~7 degrees (camera tilt)
        layers.RandomTranslation(0.05, 0.05),          # person not centred
        layers.RandomZoom(0.08),                       # sitting closer / further
        layers.RandomBrightness(0.15, value_range=(0, 255)),  # room lighting
        layers.RandomContrast(0.15),                   # webcam quality
    ], name="augmentation")


def build_finetune_model(n_classes, weights="imagenet", variant=VARIANT,
                         embed_dim=128, dropout=0.3):
    """
    image -> augmentation -> MobileNetV3 backbone -> Dropout -> Dense(embed_dim) 'embedding'
          -> Dropout -> Dense(n_classes, softmax) 'posture'
    The 'embedding' layer output is exported as the fine-tuned feature vector.
    """
    base = _backbone(weights, variant)
    base.trainable = False
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = build_augmenter()(inp)
    x = base(x, training=False)        # BatchNorm always in inference mode
    x = layers.Dropout(dropout, name="drop_1")(x)
    x = layers.Dense(embed_dim, activation="relu", name="embedding")(x)
    x = layers.Dropout(dropout, name="drop_2")(x)
    out = layers.Dense(n_classes, activation="softmax", name="posture")(x)
    return keras.Model(inp, out, name=f"mnv3_{variant}_finetune"), base


def make_dataset(df, class_names, batch_size=32, shuffle=False, X=None):
    idx = {c: i for i, c in enumerate(class_names)}
    X = load_images(df["filepath"]) if X is None else X
    y = np.array([idx[l] for l in df["label"]], dtype="int32")
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def fine_tune(train_df, val_df, class_names=None, weights="imagenet", variant=VARIANT,
              head_epochs=15, ft_epochs=15, unfreeze_last=30, batch_size=32,
              head_lr=1e-3, ft_lr=1e-5, patience=4, embed_dim=128, verbose=2):
    """
    Two-stage transfer learning.
      Stage 1 (feature extraction): backbone frozen, train only the new head.
      Stage 2 (fine-tuning): unfreeze the last `unfreeze_last` backbone layers
                             (BatchNorm stays frozen) and train with a tiny learning rate.

    train_df / val_df MUST come from the team's participant-based split.
    Test participants are never passed in -> no data leakage.
    """
    set_seed()
    class_names = class_names or sorted(train_df["label"].unique())
    model, base = build_finetune_model(len(class_names), weights, variant, embed_dim)

    X_tr, X_va = load_images(train_df["filepath"]), load_images(val_df["filepath"])
    train_ds = make_dataset(train_df, class_names, batch_size, shuffle=True, X=X_tr)
    val_ds = make_dataset(val_df, class_names, batch_size, shuffle=False, X=X_va)

    counts = train_df["label"].value_counts()
    class_weight = {i: len(train_df) / (len(class_names) * counts.get(c, 1))
                    for i, c in enumerate(class_names)}

    def callbacks():
        return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                              restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                  patience=2, min_lr=1e-7)]

    t0 = time.time()
    model.compile(optimizer=keras.optimizers.Adam(head_lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs,
                   class_weight=class_weight, callbacks=callbacks(), verbose=verbose)

    base.trainable = True
    for layer in base.layers[:-unfreeze_last]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(ft_lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs,
                   class_weight=class_weight, callbacks=callbacks(), verbose=verbose)

    keys = ["loss", "accuracy", "val_loss", "val_accuracy"]
    history = {k: list(h1.history[k]) + list(h2.history[k]) for k in keys}
    history["stage1_epochs"] = len(h1.history["loss"])
    history["train_seconds"] = round(time.time() - t0, 1)
    history["trainable_params_stage2"] = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    history["class_weight"] = {class_names[i]: round(w, 3) for i, w in class_weight.items()}

    extractor = keras.Model(model.input, model.get_layer("embedding").output,
                            name=f"mnv3_{variant}_finetuned_extractor")
    return model, extractor, history, class_names


# ==========================================================================
# 5. Feature extraction
# ==========================================================================
def extract_from_paths(extractor, meta, batch_size=32, prefix="mnv3_"):
    """
    Feature dataset: image_id, participant_id, label, <prefix>0 ... <prefix>N
    Same keys as the MediaPipe feature file -> can be merged on image_id.
    """
    paths = list(meta["filepath"])
    feats = []
    for i in range(0, len(paths), batch_size):
        batch = load_images(paths[i:i + batch_size], dtype="float32")
        feats.append(extractor(batch, training=False).numpy())
    feats = np.vstack(feats)
    cols = [f"{prefix}{k}" for k in range(feats.shape[1])]
    key_cols = [c for c in ["image_id", "participant_id", "label", "label_binary", "posture_type"]
                if c in meta.columns]
    keys = meta[key_cols].reset_index(drop=True)
    return pd.concat([keys, pd.DataFrame(feats, columns=cols)], axis=1)


def extract_from_frame(extractor, frame_bgr):
    """One OpenCV frame -> 1-D feature vector."""
    x = preprocess_bgr(frame_bgr)[None, ...]
    return extractor(x, training=False).numpy()[0]


class PostureFeatureExtractor:
    """
    Convenience wrapper for the real-time app (Jesse) and final evaluation.
        ext = PostureFeatureExtractor("models/mnv3_finetuned_extractor.keras")
        vec = ext(frame_bgr)               # 1-D numpy array
        mat = ext.batch([f1, f2, f3])      # 2-D numpy array
    """
    def __init__(self, model_path):
        self.model = load_extractor(model_path)
        cfg_path = os.path.splitext(model_path)[0] + "_config.json"
        self.config = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        self.prefix = self.config.get("feature_prefix", "mnv3_")
        self._fn = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)
        self.dim = int(self.model.output_shape[-1])
        self(np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8))   # warm-up (first call is slow)

    def __call__(self, frame_bgr):
        return self._fn(preprocess_bgr(frame_bgr)[None, ...]).numpy()[0]

    def batch(self, frames_bgr):
        x = np.stack([preprocess_bgr(f) for f in frames_bgr])
        return self._fn(x).numpy()

    def feature_names(self):
        return [f"{self.prefix}{k}" for k in range(self.dim)]


def time_per_frame(fn, frame, n=50):
    fn(frame)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(frame)
    return (time.perf_counter() - t0) / n * 1000


# ==========================================================================
# 6. Evaluation & explainability
# ==========================================================================
def predict_proba(model, df, batch_size=32):
    probs = []
    paths = list(df["filepath"])
    for i in range(0, len(paths), batch_size):
        probs.append(model(load_images(paths[i:i + batch_size], "float32"), training=False).numpy())
    return np.vstack(probs)


def evaluate_classifier(model, df, class_names):
    """Accuracy, per-class precision/recall/F1 and confusion matrix."""
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    probs = predict_proba(model, df)
    y_true = df["label"].map({c: i for i, c in enumerate(class_names)}).values
    y_pred = probs.argmax(1)
    report = classification_report(y_true, y_pred, labels=range(len(class_names)),
                                   target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    return {"accuracy": accuracy_score(y_true, y_pred), "report": report, "cm": cm,
            "probs": probs, "y_true": y_true, "y_pred": y_pred}


def _find_backbone(model):
    for l in model.layers:
        if isinstance(l, keras.Model) and "MobileNetV3" in l.name:
            return l
    raise ValueError("MobileNetV3 backbone not found in model.")


def grad_cam(classifier, img_bgr, class_index=None):
    """
    Grad-CAM: which regions of the image pushed the prediction towards a class.
    Returns (heatmap 0-1 in image size, overlay BGR image, predicted probs).
    """
    base = _find_backbone(classifier)
    last_conv = [l for l in base.layers if len(l.output.shape) == 4][-1]
    conv_model = keras.Model(base.inputs, [last_conv.output, base.output])
    head = classifier.layers[classifier.layers.index(base) + 1:]

    x = preprocess_bgr(img_bgr)[None, ...]
    with tf.GradientTape() as tape:
        conv_out, h = conv_model(x, training=False)
        tape.watch(conv_out)
        for layer in head:
            h = layer(h, training=False)
        probs = h
        c = int(tf.argmax(probs[0])) if class_index is None else class_index
        score = probs[:, c]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))                      # importance per channel
    cam = tf.nn.relu(tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (img_bgr.shape[1], img_bgr.shape[0]))
    color = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_bgr, 0.6, color, 0.4, 0)
    return cam, overlay, probs.numpy()[0]


# ==========================================================================
# 7. Alignment with the MediaPipe pipeline (Method 1)
# ==========================================================================
def align_with_mediapipe(mnv_df, mp_df, key="image_id"):
    """
    Checks the requirement 'both methods must use the same image IDs and posture label'.
    Returns (merged dataframe for Model B, report dict).
    Images where MediaPipe found no landmarks are reported and excluded from the merge.
    """
    a, b = set(mnv_df[key]), set(mp_df[key])
    shared = [c for c in mnv_df.columns if c != key and c in mp_df.columns]
    merged = mp_df.merge(mnv_df.drop(columns=shared), on=key, how="inner")
    lab = mnv_df[[key, "label"]].merge(mp_df[[key, "label"]], on=key, suffixes=("_mnv", "_mp"))
    report = {
        "n_mobilenet": len(a), "n_mediapipe": len(b), "n_common": len(a & b),
        "only_in_mobilenet": sorted(a - b), "only_in_mediapipe": sorted(b - a),
        "label_mismatch": lab.loc[lab["label_mnv"] != lab["label_mp"], key].tolist(),
    }
    return merged, report


# ==========================================================================
# 8. Save / load
# ==========================================================================
def save_extractor(extractor, path, extra_info=None):
    """Saves the model (.keras) and a JSON config describing how to feed it."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    extractor.save(path)
    info = {"img_size": IMG_SIZE, "variant": VARIANT, "color_order": "RGB",
            "pixel_range": "0-255 (no /255; model rescales internally)",
            "input": "use posture_mobilenet.preprocess_bgr(frame) for OpenCV frames",
            "feature_dim": int(extractor.output_shape[-1]),
            "tensorflow_version": tf.__version__}
    info.update(extra_info or {})
    with open(os.path.splitext(path)[0] + "_config.json", "w") as f:
        json.dump(info, f, indent=2, default=str)


def load_extractor(path):
    return keras.models.load_model(path, compile=False)
