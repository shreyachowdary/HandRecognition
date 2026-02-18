"""Predict page - upload image or use camera to predict hand gesture."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from src.config import EXPORTED_MODEL_DIR, LABELS_PATH
from src.inference.predict import load_model_and_labels, predict_single
from src.utils.io import model_exists


def run_prediction(img_array, top_k):
    """Run prediction and display results."""
    col1, col2 = st.columns(2)
    with col1:
        from PIL import Image
        st.image(Image.fromarray(img_array), caption="Input image", use_container_width=True)

    with col2:
        try:
            model_or_infer, labels = load_model_and_labels(EXPORTED_MODEL_DIR, LABELS_PATH)
            pred_label, confidence, top_k_list = predict_single(
                img_array, model_or_infer, labels, top_k=top_k
            )
            st.subheader(f"Prediction: **{pred_label}**")
            st.metric("Confidence", f"{confidence:.2%}")

            import pandas as pd
            df = pd.DataFrame(top_k_list, columns=["Gesture", "Probability"])
            st.bar_chart(df.set_index("Gesture")["Probability"])
        except Exception as e:
            st.error(f"Inference failed: {e}")


def render():
    st.title("Predict Gesture")
    st.markdown("Use your camera or upload an image to predict the hand gesture.")

    if not model_exists():
        st.error(
            "Exported model not found. Please train and export the model first. "
            "See the Train page or README for instructions."
        )
        return

    top_k = st.slider("Top-K probabilities", min_value=1, max_value=10, value=5)

    input_mode = st.radio("Input source", ["Camera", "Upload file"], horizontal=True)

    if input_mode == "Camera":
        camera_img = st.camera_input("Take a photo")
        if camera_img is not None:
            from PIL import Image
            import numpy as np
            img_array = np.array(Image.open(camera_img).convert("RGB"))
            run_prediction(img_array, top_k)
    else:
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            from PIL import Image
            import numpy as np

            image = Image.open(uploaded).convert("RGB")
            img_array = np.array(image)
            run_prediction(img_array, top_k)


# Streamlit runs this file as a page - render on load
render()
