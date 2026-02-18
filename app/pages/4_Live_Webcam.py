"""Live Webcam page - instructions for running webcam inference."""

import streamlit as st

from src.utils.io import model_exists


def render():
    st.title("Live Webcam")
    st.markdown(
        "Real-time webcam inference runs in a separate OpenCV window. "
        "Streamlit cannot capture your webcam for real-time display, so use the standalone script."
    )

    if not model_exists():
        st.warning("Export a model first before running webcam inference.")

    st.subheader("How to Run")
    st.code("python src/realtime_webcam.py", language="bash")
    st.markdown(
        """
- A window will open showing your webcam feed
- Predictions (label + confidence) and FPS are overlaid
- Press **q** to quit
- Uses center-crop of each frame for inference
"""
    )
    st.subheader("Requirements")
    st.markdown("- OpenCV (`opencv-python`)\n- Exported model in `outputs/exported_model/`")


render()
