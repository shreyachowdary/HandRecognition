"""Train Model page - run training from UI."""

import streamlit as st
from pathlib import Path

from src.config import CHECKPOINTS_DIR, DATA_DIR, REPORTS_DIR, TRAIN_DIR
from src.data.dataloader_tf import discover_classes
from src.export import export_model
from src.train_tf import train
from src.utils.io import model_exists


def render():
    st.title("Train Model")
    st.markdown("Train the hand gesture recognition model.")

    if not TRAIN_DIR.exists():
        st.warning(
            f"Training data not found at `{TRAIN_DIR}`. "
            "Run `python scripts/make_toy_dataset.py` to create a toy dataset."
        )
        return

    classes = discover_classes(TRAIN_DIR)
    if not classes:
        st.warning(f"No class directories found in {TRAIN_DIR}.")
        return

    st.info(f"Found {len(classes)} classes: {', '.join(classes)}")

    epochs = st.number_input("Epochs", min_value=1, max_value=100, value=20)
    lr = st.number_input("Learning rate", min_value=1e-5, max_value=1e-1, value=1e-3, format="%.0e")

    if st.button("Start Training"):
        with st.spinner("Training in progress..."):
            try:
                ckpt_path = train(epochs=epochs, lr=lr)
                st.success(f"Training complete. Checkpoint saved to {ckpt_path}")

                # Auto-export
                st.markdown("Exporting model...")
                export_model(ckpt_path / "best.keras", classes)
                st.success("Model exported to outputs/exported_model/")
                st.rerun()
            except Exception as e:
                st.error(f"Training failed: {e}")


# Streamlit runs this file as a page
render()
