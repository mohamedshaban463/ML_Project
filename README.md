# Multi-Domain Machine Learning Suite (Streamlit)

An integrated Streamlit machine learning application (`main.py`) combining three end-to-end classification workflows across tabular, computer vision, and natural language processing domains:

- **Part A — Numerical Credit-Default Risk Prediction (`numerical.py`, `numerical_pipeline.py`):** Binary classification on tabular loan applicant data using gradient-boosted decision trees, neural architectures, and a stacked ensemble.
- **Part B — Flower Image Classification (`Image_processing&gui/`):** Five-class flower recognition combining handcrafted computer vision features (HOG, spatial HSV histograms, RGB thumbnails) with a custom Squeeze-and-Excitation Residual CNN, hybrid KNN/K-Means models, and soft-voting ensembling.
- **Part C — Movie-Review Sentiment Classification (`text/`):** Binary sentiment analysis on IMDB movie reviews using text normalization, TF-IDF n-grams, Logistic Regression, Linear SVM, and a bonus Voting Ensemble.

The root Streamlit interface (`main.py`) provides four pages: **Home**, **Numerical**, **Text**, and **Image**.

---

## Project Structure

Only verified files, folders, and expected data/model paths are listed below:

```text
.
├── main.py                                                 # Root Streamlit app (Home, Numerical, Text, Image pages)
├── numerical.py                                            # Part A GUI page logic (expects ensemble_pipeline.pkl in CWD)
├── numerical_pipeline.py                                   # Part A training & stacking pipeline script
├── ensemble_pipeline.pkl                                   # Required Part A artifact (copied/moved to CWD for GUI)
│
├── Image_processing&gui/
│   ├── requirements.txt                                    # Image-related Python dependencies (included)
│   ├── data/
│   │   ├── flowers/                                        # Raw dataset folder (not included; download separately)
│   │   │   ├── daisy/
│   │   │   ├── dandelion/
│   │   │   ├── rose/
│   │   │   ├── sunflower/
│   │   │   └── tulip/
│   │   └── processed/
│   │       └── image_features.npz                          # Output from image_preprocessing.ipynb
│   ├── models/
│   │   ├── image_transformer.joblib                        # Output from image_preprocessing.ipynb
│   │   └── image_model.joblib                              # Expected by Image GUI (existence not confirmed)
│   └── notebooks/
│       ├── image_preprocessing.ipynb                       # Step 1: Cleaning, feature extraction & PCA
│       └── image_models_ensemble.ipynb                     # Step 2: CNN, hybrid KNN/K-Means & ensemble training
│
└── text/
    ├── data/
    │   └── IMDB Dataset.csv                                # Raw dataset CSV (not included; download separately)
    ├── gui/
    │   └── app.py                                          # Part C text sentiment GUI
    ├── models/
    │   ├── text_lr.joblib                                  # Saved Logistic Regression model
    │   └── text_svm.joblib                                 # Saved Linear SVM model
    └── part_c_text/
        └── part_c_text.ipynb                               # Part C preprocessing, tuning & model training notebook
```

> **Note on missing files:** Raw datasets (`train.csv`, `test.csv`, `flowers/`, and `IMDB Dataset.csv`), a root `requirements.txt`, and `text/requirements.txt` are **not included**.

---

## Installation & Dependencies

1. **Create and activate a Python virtual environment** (recommended) from the project root.
2. **Install the supplied Part B image dependencies:**
   ```bash
   pip install -r "Image_processing&gui/requirements.txt"
   ```
3. **Install remaining project dependencies separately:**
   Because neither a root `requirements.txt` nor `text/requirements.txt` is included, install the libraries required by `main.py`, Part A, Part B model training, and Part C separately:
   - **Web GUI:** `streamlit`
   - **Deep Learning (Part A tabular neural nets & Part B SE-Residual CNN):** `torch` (PyTorch)
   - **Gradient Boosting (Part A):** `lightgbm`, `catboost`, `xgboost`
   - **Data, Classical ML, NLP & Serialization:** `numpy`, `pandas`, `scikit-learn`, `joblib`
   - **Notebooks:** `jupyter` / `ipykernel`

---

## Dataset Setup

All three datasets are **not included** in the repository and must be downloaded separately before running the training pipelines or notebooks.

| Part | Dataset | Source URL | Required Local Path & Structure |
| :--- | :--- | :--- | :--- |
| **Part A** | Home Credit Default Risk | [Kaggle Competition](https://www.kaggle.com/competitions/home-credit-default-risk) | `/content/train.csv` and `/content/test.csv` (see path notes below) |
| **Part B** | Flowers Recognition | [Kaggle Dataset](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) | `Image_processing&gui/data/flowers/` containing `daisy/`, `dandelion/`, `rose/`, `sunflower/`, `tulip/` |
| **Part C** | IMDB Dataset of 50K Movie Reviews | [Kaggle Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) | `text/data/IMDB Dataset.csv` (must contain `review` and `sentiment` columns) |

---

## Running the Pipelines & Notebooks

### Part A — Numerical Credit-Default Risk (`numerical_pipeline.py`)

#### Task Definition
Part A solves a **binary classification** problem: predicting `TARGET` from applicant records (`SK_ID_CURR`, income, credit, employment, `EXT_SOURCE` scores, and categorical applicant attributes). Although `LinearRegression` is used as the final meta-model stacker on predicted outputs for binary `TARGET`, Part A is strictly binary classification—not a regression task.

#### Important `/content` Path Difference
- **Training script (`numerical_pipeline.py`):** Hardcoded to read `/content/train.csv` and `/content/test.csv` and write `/content/ensemble_pipeline.pkl` (standard Google Colab directory layout).
- **GUI (`numerical.py`):** Looks for `ensemble_pipeline.pkl` in the **current working directory** (the project root when launching `streamlit run main.py`).
- **Required step:** If running locally, either place `train.csv` and `test.csv` under `/content/` and copy `/content/ensemble_pipeline.pkl` into the project root after training, or update the file paths in `numerical_pipeline.py` so `ensemble_pipeline.pkl` is saved directly in the project root.

#### Run Training
```bash
python numerical_pipeline.py
```

#### Pipeline & Model Details
- **Validation Strategy:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Preprocessing (`numerical_pipeline.py`):**
  - Median imputation for missing numerical values.
  - Engineered ratios across credit, income, and employment features.
  - Aggregations (`product`, `sum`, `mean`, `std`) across `EXT_SOURCE` features.
  - Group-level means aggregated by organization and education.
  - Target encoding for categorical variables with `smoothing=15`.
  - Feature transformation via `QuantileTransformer(output_distribution="normal", random_state=42)`.
- **Base Models & Stacker:**
  - **LightGBM:** `1500` estimators, `learning_rate=0.015`, `num_leaves=127`, `max_depth=9`, `subsample=0.75`, `colsample_bytree=0.65`, `reg_alpha=12`, `reg_lambda=15`, early stopping `150`.
  - **CatBoost:** `1500` iterations, `learning_rate=0.015`, `depth=7`, `l2_leaf_reg=15`, early stopping `150`.
  - **XGBoost:** `1500` estimators, `learning_rate=0.015`, `max_depth=8`, `subsample=0.75`, `colsample_bytree=0.65`, `reg_alpha=12`, `reg_lambda=15`, histogram tree method.
  - **Tabular Transformer** and **Feed-Forward Tabular Neural Network**.
  - **Meta-Learner:** `LinearRegression` stacker combining model outputs for binary `TARGET` prediction.
- **Evaluation Metrics:** The code computes cross-validation **ROC-AUC**, though specific numerical CV scores are **not recorded** in the project documentation. No ground-truth labels or evaluation metrics for `test.csv` are included.

---

### Part B — Flower Image Classification (`Image_processing&gui/`)

You must run the two Part B notebooks **in exact order** from the project root so the processed feature archive exists before model training begins.

#### Step 1: Preprocessing & Feature Extraction
Open and run all cells in:
```text
Image_processing&gui/notebooks/image_preprocessing.ipynb
```
- **Dataset Cleaning & Counts:**
  - Starts with **4,317** readable images; removes duplicate and conflicting-label images to produce **4,307** clean images:
    - `daisy`: **764**
    - `dandelion`: **1,052**
    - `rose`: **780**
    - `sunflower`: **731**
    - `tulip`: **980**
  - Original resolutions vary with a recorded mean size of approximately **338.54 × 253.10 pixels**.
- **Data Split (70% / 15% / 15%):**
  - Training: **3,014** images
  - Validation: **646** images
  - Testing: **647** images
- **Image Processing & Handcrafted Features:**
  - Applies EXIF orientation correction, RGB conversion, unreadable-image filtering, duplicate/conflicting-label handling, and pixel normalization.
  - **Classical feature path:** Resizes images to **64 × 64** with aspect ratio preserved and white padding, extracting:
    - **HOG features:** `9` orientations, `8 × 8` pixels per cell, `2 × 2` cells per block, `L2-Hys` block normalization.
    - **Color histograms:** Global and `2 × 2` spatial HSV histograms with `(8, 4, 4)` bins (excluding padding pixels).
    - **Spatial thumbnail:** `16 × 16` RGB thumbnail.
    - **Scaling & PCA:** `StandardScaler` followed by `PCA` retaining **95% variance**.
  - **CNN path:** Resizes images to **96 × 96 RGB**.
- **Note on Feature Dimension Discrepancy:**
  - Existing project documentation reports **1,892** features before PCA and **501** features after PCA.
  - However, the modeling notebook records processed feature arrays with shapes `(3014, 1041)`, `(646, 1041)`, and `(647, 1041)` (**1,041** features per split). Both figures are noted here because the source of the difference between the documented 501-feature count and the recorded 1,041-column arrays is not resolved in the project records.
- **Generated Artifacts:**
  - `Image_processing&gui/data/processed/image_features.npz`
  - `Image_processing&gui/models/image_transformer.joblib`

#### Step 2: Model Training & Ensembling
After Step 1 finishes, open and run all cells in:
```text
Image_processing&gui/notebooks/image_models_ensemble.ipynb
```
- **Models & Hyperparameter Search:**
  - **Custom SE-Residual CNN:** Trained up to `35` epochs, `batch_size=64`, `AdamW` optimizer (`lr=0.0015`, `weight_decay=0.02`), `OneCycleLR` scheduler (`max_lr=0.003`), and `label_smoothing=0.1`.
  - **Hybrid KNN:** Uses cosine distance and distance weighting; tuned across PCA feature counts (`80`, `150`), whitening exponents (`0`, `1`), `alpha` (`0`, `0.25`, `0.45`, `0.65`), and `k` (`15`, `25`, `45`, `65`).
  - **Hybrid K-Means:** Tuned across cluster counts (`100`, `150`, `200`, `250`) and hard vs. soft cluster assignments.
  - **Weighted Soft-Voting Ensemble:** Combines predictions using weights `(0.2, 0.5, 0.3)`.
- **Recorded Validation Accuracies:**
  - Baseline PCA-only KNN: **0.6176**
  - Baseline PCA-only K-Means: **0.4288**
  - Selected Hybrid KNN: **0.8080**
  - Selected Hybrid K-Means: **0.8050**
  - Weighted Soft-Voting Ensemble (`(0.2, 0.5, 0.3)`): **0.80805**
  - *(Held-out test-set accuracy is not recorded in the project documentation.)*

---

### Part C — IMDB Movie-Review Sentiment (`text/`)

#### Run Training Notebook
Ensure `text/data/IMDB Dataset.csv` is in place, then open and run all cells in:
```text
text/part_c_text/part_c_text.ipynb
```

#### Pipeline & Model Details
- **Cleaning & Stratified Sampling:**
  - Drops duplicate and missing rows, then draws a stratified sample of **10,000** reviews: **4,981 Negative (`0`)** and **5,019 Positive (`1`)**.
- **Stratified Split (70% / 15% / 15%):**
  - Training: **7,000** reviews (`3,487` Negative, `3,513` Positive)
  - Validation: **1,500** reviews (`747` Negative, `753` Positive)
  - Testing: **1,500** reviews (`747` Negative, `753` Positive)
- **Text Preprocessing & Vectorization:**
  - Strips HTML tags, lowercases text, expands common negations, removes non-letter characters, and removes English stop words while retaining negation terms.
  - Extracts **TF-IDF unigrams and bigrams** capped at **10,000** features.
- **Models & Tuning:**
  - **Logistic Regression:** Tuned over `C` in `[0.01, 0.1, 1, 10, 100]`; selected **`C=1`**.
  - **Linear SVM:** Tuned over `C` in `[0.001, 0.01, 0.1, 1, 10]`; selected **`C=0.1`**.
  - **Bonus Voting Ensemble:** Also evaluated in the notebook.
  - *(Specific validation and test evaluation scores for Part C are not recorded in the project documentation.)*
- **Generated Artifacts:**
  - `text/models/text_lr.joblib`
  - `text/models/text_svm.joblib`

---

## Launching the Integrated Streamlit GUI

From the **project root directory**, start the application with:

```bash
streamlit run main.py
```

### Page & Artifact Requirements

| Streamlit Page | Related Module / GUI File | Required Pre-Trained Artifacts |
| :--- | :--- | :--- |
| **Home** | `main.py` | None |
| **Numerical** | `numerical.py` | `ensemble_pipeline.pkl` in the current working directory (project root) |
| **Image** |
