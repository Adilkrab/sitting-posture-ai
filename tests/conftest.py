"""Load TensorFlow before sklearn imports during collection on all platforms."""

import tensorflow  # noqa: F401  (prevent mixed OpenMP initialization on macOS)
