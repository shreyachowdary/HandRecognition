"""I/O utilities."""

import json
from pathlib import Path
from typing import Any, List

from src.config import EXPORTED_MODEL_DIR, LABELS_PATH, SAVED_MODEL_DIR


def load_labels(path: Path = LABELS_PATH) -> List[str]:
    """Load label list from labels.json."""
    if not path.exists():
        raise FileNotFoundError(
            f"Labels file not found at {path}. "
            "Train and export the model first (see README)."
        )
    with open(path, "r") as f:
        return json.load(f)


def save_labels(labels: List[str], path: Path = LABELS_PATH) -> None:
    """Save label list to labels.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(labels, f, indent=2)


def save_json(data: Any, path: Path) -> None:
    """Save dict to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> Any:
    """Load JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def model_exists() -> bool:
    """Check if exported model exists (model.keras or SavedModel)."""
    model_keras = EXPORTED_MODEL_DIR / "model.keras"
    saved_model_pb = SAVED_MODEL_DIR / "saved_model.pb"
    return model_keras.exists() or saved_model_pb.exists()
