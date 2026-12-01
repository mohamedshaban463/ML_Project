from pathlib import Path
import sys

import joblib
import streamlit as st

# Make the project's text preprocessing module importable when Streamlit
# is launched from the repository root.
ROOT_DIR = Path(__file__).resolve().parents[1]
TEXT_CODE_DIR = ROOT_DIR / "part_c_text"
if str(TEXT_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT_CODE_DIR))

from text_preprocessing import clean_text

MODELS_DIR = ROOT_DIR / "models"

@st.cache_resource
def load_text_models():
    lr_path = MODELS_DIR / "text_lr.joblib"
    svm_path = MODELS_DIR / "text_svm.joblib"

    missing = [p.name for p in (lr_path, svm_path) if not p.exists()]
    if missing:
        return None, missing

    return (
        joblib.load(lr_path),
        joblib.load(svm_path)
    ), []

def render_text_tab():
    st.subheader("Text Sentiment Classification")
    st.write("Enter an English movie review. The models will predict whether it is positive or negative.")

    loaded, missing = load_text_models()
    if missing:
        st.warning(
            "Saved text models were not found: "
            + ", ".join(missing)
            + ". Run all cells in part_c_text/part_c_text.ipynb first. "
              "The notebook should save the models in the project's models/ folder."
        )
        return

    lr_model, svm_model = loaded
    review = st.text_area("Movie review", height=180,
                          placeholder="Write your review here...")

    if st.button("Predict sentiment", type="primary"):
        cleaned = clean_text(review)

        if not review.strip():
            st.error("Please enter a review first.")
            return
        if not cleaned:
            st.error("The review became empty after text cleaning. Please enter more words.")
            return

        lr_prediction = int(lr_model.predict([cleaned])[0])
        svm_prediction = int(svm_model.predict([cleaned])[0])
        labels = {0: "Negative", 1: "Positive"}

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Logistic Regression", labels[lr_prediction])
        with col2:
            st.metric("Linear SVM", labels[svm_prediction])

        if lr_prediction == svm_prediction:
            st.success(f"Both models agree: **{labels[lr_prediction]}**")
        else:
            st.info("The models disagree. Review both predictions before drawing a conclusion.")
