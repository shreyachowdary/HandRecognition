"""Configuration for Hand Gesture Recognition System."""

import os
from pathlib import Path

# Project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

# Output paths
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
EXPORTED_MODEL_DIR = OUTPUTS_DIR / "exported_model"
SAVED_MODEL_DIR = EXPORTED_MODEL_DIR / "saved_model"
LABELS_PATH = EXPORTED_MODEL_DIR / "labels.json"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Default gesture classes
DEFAULT_CLASSES = [
    "palm",
    "fist",
    "thumbs_up",
    "thumbs_down",
    "peace",
    "okay",
]

# Image settings
IMG_SIZE = (64, 64)
IMG_SHAPE = (*IMG_SIZE, 3)
BATCH_SIZE = 32
EPOCHS = 20

# Training
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.2
EARLY_STOPPING_PATIENCE = 5

# Reproducibility
SEED = 42

# Tuning
TUNE_TRIALS = 8
TUNE_EPOCHS = 5


def ensure_dirs():
    """Create output directories if they don't exist."""
    for d in [CHECKPOINTS_DIR, EXPORTED_MODEL_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
