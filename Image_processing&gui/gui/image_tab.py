"""Image tab of the GUI. Call render() from the combined app."""

import sys
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.preprocessing import IMG_SIZE, extract_features, preprocess_image  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
TRANSFORMER_PATH = MODELS_DIR / "image_transformer.joblib"  # from the preprocessing notebook
MODEL_PATH = MODELS_DIR / "image_model.joblib"  # from the modeling notebook


@st.cache_resource
def load_artifact(path, modified_time):
    """modified_time makes Streamlit reload the file after it is retrained."""
    return joblib.load(path)


def load(path):
    return load_artifact(str(path), path.stat().st_mtime)


def render():
    st.header("🌸 Flower Recognition")
    uploaded_file = st.file_uploader(
        "Upload a flower image", type=["jpg", "jpeg", "png"], key="flower_upload"
    )
    if uploaded_file is None:
        st.info("Please upload a flower image to get started.")
        return

    try:
        image = Image.open(uploaded_file)
        processed = preprocess_image(image)
        features = extract_features(image)
    except Exception as error:
        st.error(f"This file is not a valid image: {error}")
        return

    col1, col2 = st.columns(2)
    col1.image(image, caption=f"Original ({image.width} × {image.height})", width="stretch")
    col2.image(processed, caption=f"Processed ({IMG_SIZE} × {IMG_SIZE})", width="stretch")

    missing = [p.name for p in (TRANSFORMER_PATH, MODEL_PATH) if not p.exists()]
    if missing:
        st.warning(f"Missing file(s) in models/: {', '.join(missing)}")
        return

    try:
        saved = load(TRANSFORMER_PATH)
        model = load(MODEL_PATH)
        x = saved["transformer"].transform(features.reshape(1, -1))
        label = int(model.predict(x)[0])
        st.success(f"Prediction: **{saved['class_names'][label]}**")

        if hasattr(model, "predict_proba"):
            for index, probability in zip(model.classes_, model.predict_proba(x)[0]):
                st.progress(
                    float(np.clip(probability, 0, 1)),
                    text=f"{saved['class_names'][int(index)]}: {probability:.1%}",
                )
    except Exception as error:
        st.error(f"Prediction failed: {error}")
