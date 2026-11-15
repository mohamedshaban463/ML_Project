import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import category_encoders as ce
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

train_orig = pd.read_csv('/content/train.csv')
test_orig = pd.read_csv('/content/test.csv')

y_labels = train_orig['TARGET'].values
test_ids = test_orig['SK_ID_CURR'] if 'SK_ID_CURR' in test_orig.columns else np.arange(len(test_orig))

X_df = train_orig.drop(columns=['TARGET', 'SK_ID_CURR'], errors='ignore')
X_test_df = test_orig.drop(columns=['SK_ID_CURR'], errors='ignore')
combined = pd.concat([X_df, X_test_df], axis=0).reset_index(drop=True)

num_cols_raw = combined.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols_raw:
    combined[col].fillna(combined[col].median(), inplace=True)

combined['CREDIT_TO_ANNUITY_RATIO'] = combined['AMT_CREDIT'] / (combined['AMT_ANNUITY'] + 1e-5)
combined['CREDIT_TO_GOODS_RATIO'] = combined['AMT_CREDIT'] / (combined['AMT_GOODS_PRICE'] + 1e-5)
combined['INCOME_TO_ANNUITY_RATIO'] = combined['AMT_INCOME_TOTAL'] / (combined['AMT_ANNUITY'] + 1e-5)
combined['INCOME_TO_CREDIT_RATIO'] = combined['AMT_INCOME_TOTAL'] / (combined['AMT_CREDIT'] + 1e-5)
combined['INCOME_PER_PERSON'] = combined['AMT_INCOME_TOTAL'] / (combined['CNT_FAM_MEMBERS'] + 1e-5)
combined['DAYS_EMPLOYED_PERCENT'] = combined['DAYS_EMPLOYED'] / (combined['DAYS_BIRTH'] + 1e-5)
combined['CAR_TO_BIRTH_RATIO'] = combined['OWN_CAR_AGE'] / (combined['DAYS_BIRTH'] / -365.25 + 1e-5)
combined['CAR_TO_EMPLOYED_RATIO'] = combined['OWN_CAR_AGE'] / (combined['DAYS_EMPLOYED'] / -365.25 + 1e-5)

ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
combined['EXT_SOURCES_PROD'] = combined['EXT_SOURCE_1'] * combined['EXT_SOURCE_2'] * combined['EXT_SOURCE_3']
combined['EXT_SOURCES_SUM'] = combined[ext_cols].sum(axis=1)
combined['EXT_SOURCES_MEAN'] = combined[ext_cols].mean(axis=1)
combined['EXT_SOURCES_STD'] = combined[ext_cols].std(axis=1).fillna(0)

combined['GROUP_EXT_MEAN_BY_ORGANIZATION'] = combined.groupby('ORGANIZATION_TYPE')['EXT_SOURCE_2'].transform('mean')
combined['GROUP_CREDIT_MEAN_BY_EDUCATION'] = combined.groupby('NAME_EDUCATION_TYPE')['AMT_CREDIT'].transform('mean')
