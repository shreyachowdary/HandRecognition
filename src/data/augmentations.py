"""Data augmentation and preprocessing for TensorFlow."""

from typing import Tuple

import tensorflow as tf


def get_train_augmentation(img_size: Tuple[int, int]) -> tf.keras.Model:
    """Build augmentation pipeline for training."""
    return tf.keras.Sequential([
        tf.keras.layers.Resizing(img_size[0], img_size[1]),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.Rescaling(1.0 / 255.0),
    ])


def get_val_test_preprocess(img_size: Tuple[int, int]) -> tf.keras.Model:
    """Build preprocessing for validation/test (resize + rescale only)."""
    return tf.keras.Sequential([
        tf.keras.layers.Resizing(img_size[0], img_size[1]),
        tf.keras.layers.Rescaling(1.0 / 255.0),
    ])
