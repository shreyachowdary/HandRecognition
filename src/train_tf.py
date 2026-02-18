"""Training script for hand gesture recognition."""

import csv
from datetime import datetime
from pathlib import Path

import tensorflow as tf

from src.config import (
    CHECKPOINTS_DIR,
    EPOCHS,
    LEARNING_RATE,
    REPORTS_DIR,
    SEED,
)
from src.data.dataloader_tf import get_train_val_datasets
from src.models.cnn_tf import build_cnn
from src.utils.io import save_json
from src.utils.seed import set_seed
from src.utils.viz import plot_training_history


def train(
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    run_name: str | None = None,
) -> Path:
    """Train the CNN model and save checkpoints + history."""
    set_seed(SEED)

    train_ds, val_ds, class_names = get_train_val_datasets(seed=SEED)
    num_classes = len(class_names)

    model = build_cnn(num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    run_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = CHECKPOINTS_DIR / run_name
    ckpt_path.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        ckpt_path / "best.keras",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    run_config = {
        "epochs": epochs,
        "learning_rate": lr,
        "num_classes": num_classes,
        "classes": class_names,
        "seed": SEED,
    }
    save_json(run_config, REPORTS_DIR / f"run_config_{run_name}.json")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[checkpoint_cb, early_stop],
    )

    # Save history to CSV
    history_dict = history.history
    with open(REPORTS_DIR / f"history_{run_name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(history_dict.keys())
        for row in zip(*history_dict.values()):
            writer.writerow(row)

    # Plot and save training curves
    plot_training_history(
        history_dict,
        save_path=str(REPORTS_DIR / f"training_curves_{run_name}.png"),
    )

    return ckpt_path
