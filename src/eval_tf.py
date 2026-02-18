"""Evaluation script for hand gesture recognition."""

from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf

from src.config import CHECKPOINTS_DIR, REPORTS_DIR, SAVED_MODEL_DIR, SEED
from src.data.dataloader_tf import get_test_dataset
from src.utils.io import load_labels, save_json
from src.utils.seed import set_seed
from src.utils.viz import plot_confusion_matrix


def evaluate_from_checkpoint(
    checkpoint_path: Path,
    run_name: str | None = None,
) -> dict:
    """Evaluate model from checkpoint on test set."""
    set_seed(SEED)

    test_ds, class_names = get_test_dataset()
    model = tf.keras.models.load_model(checkpoint_path)

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true_labels = np.argmax(y_true, axis=1)

    report = classification_report(
        y_true_labels,
        y_pred,
        target_names=class_names,
        output_dict=True,
    )
    cm = confusion_matrix(y_true_labels, y_pred)

    run_name = run_name or checkpoint_path.parent.name
    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Save classification report as text
    report_text = classification_report(
        y_true_labels,
        y_pred,
        target_names=class_names,
    )
    (reports_dir / f"classification_report_{run_name}.txt").write_text(report_text)

    # Save confusion matrix image
    plot_confusion_matrix(
        y_true_labels,
        y_pred,
        class_names,
        save_path=str(reports_dir / f"confusion_matrix_{run_name}.png"),
    )

    # Save metrics JSON
    metrics = {
        "accuracy": float(np.mean(y_true_labels == y_pred)),
        "report": report,
    }
    save_json(metrics, reports_dir / f"metrics_{run_name}.json")

    return metrics


def evaluate_from_saved_model(
    model_dir: Path | None = None,
    run_name: str = "exported",
) -> dict:
    """Evaluate exported model (.keras or SavedModel) on test set."""
    from src.config import EXPORTED_MODEL_DIR

    set_seed(SEED)
    model_dir = model_dir or EXPORTED_MODEL_DIR
    labels_path = model_dir / "labels.json"
    model_keras = model_dir / "model.keras"
    saved_model_dir = model_dir / "saved_model"

    labels = load_labels(labels_path)
    if model_keras.exists():
        model = tf.keras.models.load_model(str(model_keras))
        use_keras = True
    elif (saved_model_dir / "saved_model.pb").exists():
        loaded = tf.saved_model.load(str(saved_model_dir))
        model = loaded.signatures["serving_default"]
        use_keras = False
    else:
        raise FileNotFoundError(f"No exported model found in {model_dir}")

    test_ds, class_names = get_test_dataset()
    y_true_list = []
    y_pred_list = []

    for images, labels_batch in test_ds:
        for i in range(images.shape[0]):
            img = images[i : i + 1]
            if use_keras:
                probs = model.predict(img, verbose=0)[0]
            else:
                out = model(tf.constant(img))
                logits_key = list(out.keys())[0]
                probs = out[logits_key].numpy()[0]
            pred_idx = int(np.argmax(probs))
            y_pred_list.append(pred_idx)
        true_indices = np.argmax(labels_batch.numpy(), axis=1)
        y_true_list.extend(true_indices.tolist())

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
    )

    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
    )
    (reports_dir / f"classification_report_{run_name}.txt").write_text(report_text)
    plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        save_path=str(reports_dir / f"confusion_matrix_{run_name}.png"),
    )

    metrics = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "report": report,
    }
    save_json(metrics, reports_dir / f"metrics_{run_name}.json")

    return metrics
