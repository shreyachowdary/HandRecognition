"""Export the latest checkpoint to SavedModel format."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TRAIN_DIR
from src.data.dataloader_tf import discover_classes
from src.export import export_model


def main():
    ckpts = list(Path("outputs/checkpoints").glob("*/best.keras"))
    if not ckpts:
        print("No checkpoint found. Train first: python -m src.train_tf")
        return
    ckpt = max(ckpts, key=lambda p: p.stat().st_mtime)
    labels = discover_classes(TRAIN_DIR)
    if not labels:
        print("No classes found in data/train. Run make_toy_dataset.py first.")
        return
    export_model(ckpt, labels)
    print("Exported to outputs/exported_model/")


if __name__ == "__main__":
    main()
