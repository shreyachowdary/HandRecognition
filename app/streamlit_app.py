"""Streamlit app entrypoint for Hand Gesture Recognition."""

import sys
from pathlib import Path

# Add project root to path so `src` can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.config import SAVED_MODEL_DIR
from src.utils.io import model_exists

st.set_page_config(
    page_title="Hand Gesture Recognition",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar - Model status
st.sidebar.title("✋ Hand Gesture Recognition")
st.sidebar.markdown("---")
st.sidebar.subheader("Model Status")
if model_exists():
    st.sidebar.success("✓ Exported model ready")
else:
    st.sidebar.warning("⚠ Model not found")
    st.sidebar.caption(
        "Train and export first:\n"
        "1. Create data in data/train, data/val, data/test\n"
        "2. Run Train page or: python -m src.train_tf\n"
        "3. Export from Train page"
    )

# Home page (main entry)
st.title("Hand Gesture Recognition System")
st.markdown(
    "Welcome! This app supports **image upload prediction**, **live webcam** "
    "(via separate script), **training**, and **evaluation**."
)
st.markdown("### Quick Start")
st.markdown(
    """
1. **Generate toy data** (if needed): `python scripts/make_toy_dataset.py`
2. **Train model**: Use the Train page or `python -m src.train_tf`
3. **Export model**: After training, export from Train page
4. **Predict**: Upload an image on the Predict page
5. **Webcam**: Run `python src/realtime_webcam.py` in a terminal
"""
)
st.markdown("### Default Classes")
st.code("palm, fist, thumbs_up, thumbs_down, peace, okay")
st.info("Classes are configurable in src/config.py (DEFAULT_CLASSES). Use the sidebar to navigate to other pages.")
