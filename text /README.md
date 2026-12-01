# Part C — IMDB Text Classification

This package contains only Part C and a Streamlit interface for predicting movie-review
sentiment using the two trained models: Logistic Regression and Linear SVM.

## 1. Add the dataset
The original Kaggle file `IMDB Dataset.csv` is not included because it was not among
the files uploaded in this chat. Download the original IMDB 50K Movie Reviews CSV and
place it at `data/IMDB Dataset.csv`. It must contain columns named `review` and `sentiment`,
with sentiment values `positive` and `negative`.

## 2. Install packages
Run from this folder:
    pip install -r requirements.txt

## 3. Train and save models
Run Jupyter with the notebook folder as the working directory:
    cd part_c_text
    jupyter notebook part_c_text.ipynb
Open the notebook and choose Kernel -> Restart & Run All.
It reads `../data/IMDB Dataset.csv` and saves:
    models/text_lr.joblib
    models/text_svm.joblib

## 4. Launch the app
Return to the project root and run:
    streamlit run gui/app.py

Enter an English movie review and click Predict sentiment. The app displays both model
predictions. It does not retrain models when the GUI starts.

## Important
The dataset and trained `.joblib` models cannot be pre-populated because they were not
included in the uploaded files. The notebook, preprocessing module, and GUI are connected,
but training must be run once after you add the dataset.
