"""Create a tiny toy dataset for sanity checking."""

import random
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from src.config import DATA_DIR, DEFAULT_CLASSES, SEED, TRAIN_DIR, VAL_DIR, TEST_DIR


def make_toy_dataset(
    num_per_class: int = 5,
    img_size: tuple = (64, 64),
    split: tuple = (0.7, 0.15, 0.15),
) -> None:
    """Generate random placeholder images in train/val/test structure."""
    random.seed(SEED)
    np.random.seed(SEED)

    train_ratio, val_ratio, test_ratio = split
    n_train = max(1, int(num_per_class * train_ratio))
    n_val = max(1, int(num_per_class * val_ratio))
    n_test = max(1, num_per_class - n_train - n_val)
    if n_test < 1:
        n_test = 1

    for cls in DEFAULT_CLASSES:
        for split_name, base_dir, n in [
            ("train", TRAIN_DIR, n_train),
            ("val", VAL_DIR, n_val),
            ("test", TEST_DIR, n_test),
        ]:
            out_dir = base_dir / cls
            out_dir.mkdir(parents=True, exist_ok=True)

            for i in range(n):
                # Random noise image (placeholder)
                arr = np.random.randint(0, 256, (*img_size, 3), dtype=np.uint8)
                img = Image.fromarray(arr)
                img.save(out_dir / f"{cls}_{i:03d}.jpg")

    print(f"Created toy dataset in {DATA_DIR}")
    print(f"  train: {TRAIN_DIR}")
    print(f"  val:   {VAL_DIR}")
    print(f"  test:  {TEST_DIR}")
    print(f"  Classes: {DEFAULT_CLASSES}")


if __name__ == "__main__":
    make_toy_dataset(num_per_class=10)
