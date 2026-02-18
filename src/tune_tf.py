"""Hyperparameter tuning for hand gesture recognition."""

import csv
from pathlib import Path

import tensorflow as tf

from src.config import (
    CHECKPOINTS_DIR,
    REPORTS_DIR,
    SEED,
    TUNE_EPOCHS,
    TUNE_TRIALS,
)
from src.data.dataloader_tf import get_train_val_datasets
from src.models.cnn_tf import build_cnn
from src.utils.seed import set_seed


def run_tuning(
    trials: int = TUNE_TRIALS,
    epochs_per_trial: int = TUNE_EPOCHS,
) -> list[dict]:
    """Run hyperparameter tuning and save results."""
    set_seed(SEED)

    train_ds, val_ds, class_names = get_train_val_datasets(seed=SEED)
    num_classes = len(class_names)

    # Simple grid search over learning rate and dropout
    lr_options = [1e-2, 1e-3, 5e-4]
    dropout_options = [0.2, 0.3, 0.4]
    results = []
    trial_id = 0

    for lr in lr_options:
        for dropout in dropout_options:
            if trial_id >= trials:
                break
            trial_id += 1
            print(f"\n--- Trial {trial_id}: lr={lr}, dropout={dropout} ---")

            model = build_cnn(num_classes=num_classes, dropout=dropout)
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )

            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs_per_trial,
                verbose=0,
            )

            best_val_acc = max(history.history["val_accuracy"])
            results.append({
                "trial": trial_id,
                "lr": lr,
                "dropout": dropout,
                "best_val_accuracy": best_val_acc,
            })
            print(f"Best val accuracy: {best_val_acc:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "tuning_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nTuning results saved to {csv_path}")
    return results
