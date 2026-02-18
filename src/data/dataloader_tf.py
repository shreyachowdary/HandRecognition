"""TensorFlow data loading utilities."""

from pathlib import Path
from typing import Optional, Tuple

import tensorflow as tf

from src.config import BATCH_SIZE, IMG_SIZE, TRAIN_DIR, VAL_DIR, TEST_DIR
from src.data.augmentations import get_train_augmentation, get_val_test_preprocess


def discover_classes(data_dir: Path) -> list[str]:
    """Discover class names from directory structure (data_dir/<class_name>/*.jpg)."""
    if not data_dir.exists():
        return []
    classes = sorted(
        [d.name for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )
    return classes


def create_dataset(
    data_dir: Path,
    batch_size: int = BATCH_SIZE,
    img_size: Tuple[int, int] = IMG_SIZE,
    shuffle: bool = True,
    augment: bool = False,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset from directory structure."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. "
            "Run scripts/make_toy_dataset.py to create a toy dataset."
        )

    classes = discover_classes(data_dir)
    if not classes:
        raise ValueError(f"No class directories found in {data_dir}")

    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=classes,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )

    if augment:
        augment_fn = get_train_augmentation(img_size)
        ds = ds.map(
            lambda x, y: (augment_fn(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        preprocess_fn = get_val_test_preprocess(img_size)
        ds = ds.map(
            lambda x, y: (preprocess_fn(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(tf.data.AUTOTUNE)


def get_train_val_datasets(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    batch_size: int = BATCH_SIZE,
    img_size: Tuple[int, int] = IMG_SIZE,
    seed: Optional[int] = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Get train and validation datasets with class names."""
    train_ds = create_dataset(
        train_dir, batch_size, img_size, shuffle=True, augment=True, seed=seed
    )
    val_ds = create_dataset(
        val_dir, batch_size, img_size, shuffle=False, augment=False, seed=seed
    )
    classes = discover_classes(train_dir)
    return train_ds, val_ds, classes


def get_test_dataset(
    test_dir: Path = TEST_DIR,
    batch_size: int = BATCH_SIZE,
    img_size: Tuple[int, int] = IMG_SIZE,
) -> Tuple[tf.data.Dataset, list[str]]:
    """Get test dataset with class names."""
    test_ds = create_dataset(
        test_dir, batch_size, img_size, shuffle=False, augment=False
    )
    classes = discover_classes(test_dir)
    return test_ds, classes
