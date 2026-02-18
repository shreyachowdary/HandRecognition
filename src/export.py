"""Export trained model to SavedModel format."""

from pathlib import Path

import tensorflow as tf

from src.config import LABELS_PATH, SAVED_MODEL_DIR
from src.utils.io import save_labels


def export_model(
    checkpoint_path: Path,
    labels: list[str],
    output_dir: Path = SAVED_MODEL_DIR,
) -> Path:
    """Load checkpoint and export as SavedModel with labels.json."""
    model = tf.keras.models.load_model(checkpoint_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Keras 3: save to .keras file (SavedModel deprecated for export)
    model_path = output_dir.parent / "model.keras"
    model.save(str(model_path))

    save_labels(labels, output_dir.parent / "labels.json")
    return output_dir.parent
