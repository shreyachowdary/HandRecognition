"""Shared inference utilities for app and webcam."""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf

from src.config import EXPORTED_MODEL_DIR, LABELS_PATH, SAVED_MODEL_DIR
from src.inference.preprocess import preprocess_image


def load_model_and_labels(
    model_dir: Path | None = None,
    labels_path: Path = LABELS_PATH,
):
    """Load exported model (.keras or SavedModel) and labels."""
    model_dir = model_dir or EXPORTED_MODEL_DIR
    model_keras = model_dir / "model.keras"
    saved_model_dir = model_dir / "saved_model" if model_dir.name != "saved_model" else model_dir

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels file not found at {labels_path}. "
            "Train and export the model first (see README)."
        )
    with open(labels_path, "r") as f:
        import json
        labels = json.load(f)

    if model_keras.exists():
        model = tf.keras.models.load_model(str(model_keras))
        return model, labels
    if (saved_model_dir / "saved_model.pb").exists():
        model = tf.saved_model.load(str(saved_model_dir))
        infer = model.signatures["serving_default"]
        return infer, labels
    raise FileNotFoundError(
        f"Exported model not found at {model_dir}. "
        "Train and export the model first (see README)."
    )


def predict_single(
    image: np.ndarray,
    model_or_infer,
    labels: List[str],
    top_k: int = 5,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """
    Run prediction on a single image.
    model_or_infer: Keras model or SavedModel infer signature.
    Returns: (predicted_label, confidence, top_k_list)
    """
    preprocessed = preprocess_image(image)
    x = tf.constant(preprocessed)

    if hasattr(model_or_infer, "predict"):
        probs = model_or_infer.predict(x, verbose=0)[0]
    else:
        output = model_or_infer(x)
        logits_key = list(output.keys())[0]
        probs = output[logits_key].numpy()[0]

    top_indices = np.argsort(probs)[::-1][:top_k]
    top_k_list = [(labels[i], float(probs[i])) for i in top_indices]
    pred_label = labels[top_indices[0]]
    confidence = float(probs[top_indices[0]])

    return pred_label, confidence, top_k_list
