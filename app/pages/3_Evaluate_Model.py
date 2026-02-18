"""Evaluate Model page - run evaluation and show confusion matrix."""

import streamlit as st
from pathlib import Path

from src.config import DATA_DIR, REPORTS_DIR, SAVED_MODEL_DIR, TEST_DIR
from src.data.dataloader_tf import discover_classes
from src.eval_tf import evaluate_from_saved_model
from src.utils.io import model_exists


def render():
    st.title("Evaluate Model")
    st.markdown("Evaluate the exported model on the test set.")

    if not model_exists():
        st.error(
            "Exported model not found. Train and export first."
        )
        return

    if not TEST_DIR.exists():
        st.warning(
            f"Test data not found at `{TEST_DIR}`. "
            "Run `python scripts/make_toy_dataset.py` to create a toy dataset."
        )
        return

    if st.button("Run Evaluation"):
        with st.spinner("Evaluating..."):
            try:
                metrics = evaluate_from_saved_model(run_name="exported")
                st.success("Evaluation complete.")

                st.metric("Accuracy", f"{metrics['accuracy']:.2%}")

                # Classification report
                report_path = REPORTS_DIR / "classification_report_exported.txt"
                if report_path.exists():
                    st.subheader("Classification Report")
                    st.code(report_path.read_text())

                # Confusion matrix image
                cm_path = REPORTS_DIR / "confusion_matrix_exported.png"
                if cm_path.exists():
                    st.subheader("Confusion Matrix")
                    st.image(str(cm_path), use_container_width=True)
            except Exception as e:
                st.error(f"Evaluation failed: {e}")


render()
