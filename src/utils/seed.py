"""Seed utilities for reproducibility."""

import os
import random

import numpy as np

from src.config import SEED


def set_seed(seed: int = SEED) -> None:
    """Set global seeds for Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass
