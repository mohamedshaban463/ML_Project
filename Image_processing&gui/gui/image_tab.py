import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import FlowerEnsembleClassifier
from src.preprocessing import IMG_SIZE, extract_features, preprocess_image

MODELS_DIR = PROJECT_ROOT / "models"
TRANSFORMER_PATH = MODELS_DIR / "image_transformer.joblib"
MODEL_PATH = MODELS_DIR / "image_model.joblib"


@st.cache_resource
def load_artifact(path, modified_time):
    return joblib.load(path)


@st.cache_resource
def load_ensemble_model(path, modified_time):
    loaded = joblib.load(path)
    if isinstance(loaded, dict) and loaded.get("artifact_type") == "flower_cnn_knn_kmeans_ensemble":
        return FlowerEnsembleClassifier.from_artifact(loaded)
    return loaded


def load(path):
    return load_artifact(str(path), path.stat().st_mtime)


def render():
    st.header("🌸 Flower Recognition")
    st.caption("Ensemble model combining Deep Learning (Custom CNN), KNN, and K-Means.")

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
        model = load_ensemble_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        x_pca = saved["transformer"].transform(features.reshape(1, -1))
        class_names = list(saved["class_names"])

        if isinstance(model, FlowerEnsembleClassifier):
            comp = model.predict_components(image, x_pca)
            ens_probs = comp["ensemble_probs"][0]
            cnn_probs = comp["cnn_probs"][0]
            knn_probs = comp["knn_probs"][0]
            km_probs = comp["kmeans_probs"][0]

            ens_idx = int(ens_probs.argmax())
            st.success(
                f"Ensemble Prediction: **{class_names[ens_idx]}** ({ens_probs[ens_idx]:.1%} confidence)"
            )

            st.subheader("Ensemble Class Probabilities")
            for idx, prob in enumerate(ens_probs):
                st.progress(
                    float(np.clip(prob, 0.0, 1.0)),
                    text=f"{class_names[idx]}: {prob:.1%}",
                )

            st.subheader("Individual Model Predictions")
            w_cnn, w_knn, w_km = model.weights
            model_specs = [
                ("Custom CNN (Deep Learning)", cnn_probs, w_cnn),
                ("KNN (Hybrid Features)", knn_probs, w_knn),
                ("K-Means (Hybrid Clusters)", km_probs, w_km),
            ]
            cols = st.columns(3)
            pred_labels = []
            for col, (title, probs, weight) in zip(cols, model_specs):
                pred_i = int(probs.argmax())
                pred_name = class_names[pred_i]
                pred_labels.append(pred_name)
                col.metric(
                    label=f"{title} (w={weight:.0%})",
                    value=pred_name,
                    delta=f"{probs[pred_i]:.1%} confidence",
                )

            unique_preds = set(pred_labels)
            if len(unique_preds) == 1:
                st.success(f"All 3 base models agree on **{pred_labels[0]}**.")
            else:
                st.info(
                    f"Base models disagree ({', '.join(pred_labels)}); "
                    f"weighted ensemble selected **{class_names[ens_idx]}**."
                )

            with st.expander("Per-model probability breakdown"):
                breakdown = pd.DataFrame(
                    {
                        "Custom CNN": cnn_probs,
                        "KNN": knn_probs,
                        "K-Means": km_probs,
                        "Ensemble": ens_probs,
                    },
                    index=class_names,
                )
                st.dataframe(breakdown.style.format("{:.1%}"), width="stretch")
        else:
            model_feature_count = int(getattr(model, "n_features_in_", x_pca.shape[1]))
            if model_feature_count > x_pca.shape[1]:
                raise ValueError(
                    f"Model expects {model_feature_count} features, but the transformer produced {x_pca.shape[1]}."
                )
            x_in = x_pca[:, :model_feature_count]
            label = int(model.predict(x_in)[0])
            st.success(f"Prediction: **{class_names[label]}**")

            if hasattr(model, "predict_proba"):
                for index, probability in zip(model.classes_, model.predict_proba(x_in)[0]):
                    st.progress(
                        float(np.clip(probability, 0, 1)),
                        text=f"{class_names[int(index)]}: {probability:.1%}",
                    )
    except Exception as error:
        st.error(f"Prediction failed: {error}")
