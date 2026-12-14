"""Frozen ImageNet MobileNetV3-Small for original photos, augmentation and live frames."""
import cv2
import numpy as np
import pandas as pd
from tensorflow import keras

IMG_SIZE = 224
VARIANT = "small"
SEED = 42


def set_seed(seed=SEED):
    """Make results reproducible (same split, same initial weights)."""
    keras.utils.set_random_seed(seed)


def _read_bgr(path):
    """cv2.imread fails on non-ASCII paths on some systems -> use imdecode."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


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
