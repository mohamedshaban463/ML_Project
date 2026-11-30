# Flowers Recognition — Image Preprocessing & GUI

## 1. Project Overview

This part of the project focuses on preprocessing and GUI implementation for the Flowers Recognition image classification task.

**Dataset:** [Flowers Recognition — Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

The dataset contains five flower classes:

- Daisy
- Dandelion
- Rose
- Sunflower
- Tulip

**Important:** The original dataset is not included in this GitHub repository because of its size. Each team member who needs the raw images must download the dataset separately from the Kaggle link above.

**My assigned responsibilities:**
- Image Data Preprocessing
- Feature Extraction
- Saving processed data and preprocessing artifacts
- Building the Image Classification GUI using Streamlit

Model training, testing, evaluation, and final model selection are assigned to another team member.

---

## 2. Work Completed

### A. Dataset Loading and Cleaning

The preprocessing notebook performs the following steps:

1. Loads images from the five class folders.
2. Supports JPG, JPEG, and PNG images.
3. Skips unreadable or corrupted images.
4. Detects exact duplicate images using image content hashing.
5. Removes duplicate images.
6. Removes all copies of an image if identical images have conflicting class labels.

### B. Image Preprocessing

A common preprocessing pipeline was implemented in:

`src/preprocessing.py`

The preprocessing steps include:

- **EXIF Orientation:** Corrects image orientation.
- **RGB Conversion:** Converts all images to RGB format.
- **Resizing:** Resizes images to 64 × 64 pixels.
- **Aspect Ratio Preservation:** Preserves the original image proportions instead of stretching the image.
- **Padding:** Adds white padding to make all images square.
- **Normalization:** Converts pixel values from the range [0, 255] to [0, 1].

### C. Feature Extraction

Two types of features are extracted:

**1. HOG (Histogram of Oriented Gradients)**

Used to capture shape and edge information, such as flower petals and boundaries.

Parameters:
- Orientations: 9
- Pixels per cell: 8 × 8
- Cells per block: 2 × 2
- Block normalization: L2-Hys

**2. HSV Color Histogram**

Used to capture color information.

Parameters:
- Color space: HSV
- Histogram bins: (8, 4, 4)
- The histogram is normalized.
- White padding is excluded from color histogram calculation.

The two feature vectors are concatenated into one feature vector.

**Feature dimensions:**
- Before PCA: 1892 features.
- After PCA: 501 features.

### D. Data Splitting

The dataset is split into three subsets:

| Split | Percentage | Number of Images |
|---|---:|---:|
| Training | 70% | 3014 |
| Validation | 15% | 646 |
| Testing | 15% | 647 |
| **Total** | **100%** | **4307** |

Stratified splitting is used to preserve class proportions.

`random_state=42` is used for reproducibility.

### E. Scaling and PCA

A preprocessing transformer was created using:

1. StandardScaler
2. PCA

Important details:
- StandardScaler is fitted on the training data only.
- PCA is fitted on the training data only.
- Validation and testing data are transformed using the already fitted transformer.
- PCA retains 95% of the variance.

This prevents data leakage from validation and testing sets into the training process.

---

## 3. Saved Files and Artifacts

### Processed Features

Location:

`data/processed/image_features.npz`

Contains:

- `X_train`
- `X_val`
- `X_test`
- `y_train`
- `y_val`
- `y_test`
- `class_names`

These arrays are ready to be used by the modeling team.

The feature arrays contain 501 features per image.

### Saved Transformer

Location:

`models/image_transformer.joblib`

This file contains:
- The fitted StandardScaler + PCA pipeline.
- The class names and their correct order.

**Important:** This transformer must be reused in the GUI to process uploaded images exactly like the training data.

---

## 4. GUI Implementation

A simple image classification interface was developed using Streamlit.

Files:

- `gui/app.py`
- `gui/image_tab.py`

### GUI Features

The current GUI implementation:

1. Allows the user to upload a flower image.
2. Accepts JPG, JPEG, and PNG formats.
3. Loads and preprocesses the uploaded image.
4. Displays the original image.
5. Displays the processed 64 × 64 image.
6. Extracts HOG and HSV features.
7. Loads the saved transformer.
8. Transforms the extracted features into the PCA feature space.
9. Loads the trained classification model when available.
10. Displays the predicted flower class after the trained model is added.
11. Displays class probabilities when the model supports `predict_proba`.

The GUI does not train models. It only loads saved artifacts and performs predictions.

---

## 5. Handover to the Modeling Team Member

The preprocessing stage is ready to be used by the image modeling team member.

### Files to Use

| File | Purpose |
|---|---|
| `data/processed/image_features.npz` | Training, validation, and test features |
| `models/image_transformer.joblib` | Fitted preprocessing transformer |
| `src/preprocessing.py` | Shared preprocessing and feature extraction functions |

### Loading the Processed Data

```python
import numpy as np

data = np.load("data/processed/image_features.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

class_names = data["class_names"]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
```

### Modeling Tasks

The modeling team member is responsible for:

1. Training Logistic Regression.
2. Training KNN Classifier.
3. Applying K-Means clustering.
4. Tuning hyperparameters using the validation set.
5. Evaluating the models on the test set.
6. Comparing model performance and explaining the results.

Required evaluation metrics:

- Accuracy
- Confusion Matrix
- Precision per class
- Recall per class
- F1-score per class

For K-Means, the evaluation should also include:
- Cluster-to-label mapping.
- Silhouette Score.

### Important Integration Requirements

The modeling team member should:

1. Use the provided processed features for model training.
2. Tune hyperparameters using the validation set.
3. Evaluate the final models on the test set.
4. Save the selected trained model as:

`models/image_model.joblib`

5. Ensure that the saved model accepts the 501-dimensional PCA-transformed features.
6. Ensure that predictions return integer labels corresponding to this exact class order:

| Label | Class |
|---:|---|
| 0 | daisy |
| 1 | dandelion |
| 2 | rose |
| 3 | sunflower |
| 4 | tulip |

7. Test the saved model with the existing GUI.

**The GUI currently expects the trained model at `models/image_model.joblib`.**

Once this file is added and compatible with the saved transformer, the complete prediction workflow can be tested.

---

## 6. How to Run the Project

### Install Dependencies

Install the required libraries from the project root:

```bash
pip install -r requirements.txt
```

### Download and Prepare the Dataset

The raw dataset is not included in this repository.

1. Open the [Flowers Recognition Kaggle page](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition).
2. Download the dataset.
3. Extract the five flower class folders into the following project directory:

```text
dataset/
└── flowers/
    ├── daisy/
    ├── dandelion/
    ├── rose/
    ├── sunflower/
    └── tulip/
```

Make sure the five class folders are directly inside `dataset/flowers/`.

### Run the Preprocessing Notebook

From the project root:

```bash
cd notebooks
jupyter notebook image_preprocessing.ipynb
```

Run the notebook cells to regenerate the processed features and saved transformer.

### Run the GUI

After the trained model has been added to the models folder, return to the project root and run:

```bash
streamlit run gui/app.py
```

---

## 7. Current Project Status

| Task | Status |
|---|---|
| Dataset loading and cleaning | Completed |
| Duplicate detection | Completed |
| Image preprocessing | Completed |
| HOG feature extraction | Completed |
| HSV histogram extraction | Completed |
| Train / Validation / Test splitting | Completed |
| StandardScaler and PCA | Completed |
| Saving processed features | Completed |
| Saving preprocessing transformer | Completed |
| Streamlit GUI implementation | Implemented |
| Model training | Assigned to modeling team member |
| Model testing and evaluation | Assigned to modeling team member |
| GUI and trained model integration | Pending trained model |

---

## 8. Important Notes

- The raw Flowers Recognition dataset is not included in this repository and must be downloaded separately from Kaggle.
- Do not upload the original dataset folders to GitHub.
- Do not fit a new scaler or PCA on validation or test data.
- Do not change the image size or feature extraction parameters without updating the modeling pipeline accordingly.
- The GUI and the modeling process must use the same preprocessing transformer.
- The final trained model must be compatible with the 501-dimensional transformed features.
- The test set should only be used for final evaluation.

**Preprocessing and the initial GUI implementation have been completed. The next step is model training, evaluation, and integration with the existing GUI.**