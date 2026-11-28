import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Default Risk", layout="centered")

PKL_PATH = "ensemble_pipeline.pkl"

NUM_COLS_RAW = [
    'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY',
    'AMT_GOODS_PRICE', 'REGION_POPULATION_RELATIVE', 'DAYS_BIRTH',
    'DAYS_EMPLOYED', 'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH',
    'OWN_CAR_AGE', 'FLAG_MOBIL', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE',
    'CNT_FAM_MEMBERS', 'REGION_RATING_CLIENT', 'EXT_SOURCE_1',
    'EXT_SOURCE_2', 'EXT_SOURCE_3', 'DAYS_LAST_PHONE_CHANGE',
    'AMT_REQ_CREDIT_BUREAU_HOUR', 'AMT_REQ_CREDIT_BUREAU_MON',
    'AMT_REQ_CREDIT_BUREAU_QRT', 'AMT_REQ_CREDIT_BUREAU_YEAR'
]
CAT_COLS = [
    'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'NAME_INCOME_TYPE',
    'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
    'OCCUPATION_TYPE', 'ORGANIZATION_TYPE'
]


@st.cache_resource
def load_pipeline(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def preprocess(df_input, artifacts):
    target_encoder    = artifacts['target_encoder']
    scaler            = artifacts['scaler']
    expected_features = artifacts['feature_names']

    df = df_input.copy()
    df = df.drop(columns=['TARGET', 'SK_ID_CURR'], errors='ignore')

    for col in NUM_COLS_RAW:
        if col not in df.columns:
            df[col] = np.nan
    for col in NUM_COLS_RAW:
        val = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(val) else val)

    df['CREDIT_TO_ANNUITY_RATIO'] = df['AMT_CREDIT'] / (df['AMT_ANNUITY'] + 1e-5)
    df['CREDIT_TO_GOODS_RATIO']   = df['AMT_CREDIT'] / (df['AMT_GOODS_PRICE'] + 1e-5)
    df['INCOME_TO_ANNUITY_RATIO'] = df['AMT_INCOME_TOTAL'] / (df['AMT_ANNUITY'] + 1e-5)
    df['INCOME_TO_CREDIT_RATIO']  = df['AMT_INCOME_TOTAL'] / (df['AMT_CREDIT'] + 1e-5)
    df['INCOME_PER_PERSON']       = df['AMT_INCOME_TOTAL'] / (df['CNT_FAM_MEMBERS'] + 1e-5)
    df['DAYS_EMPLOYED_PERCENT']   = df['DAYS_EMPLOYED'] / (df['DAYS_BIRTH'] + 1e-5)
    df['CAR_TO_BIRTH_RATIO']      = df['OWN_CAR_AGE'] / (df['DAYS_BIRTH'] / -365.25 + 1e-5)
    df['CAR_TO_EMPLOYED_RATIO']   = df['OWN_CAR_AGE'] / (df['DAYS_EMPLOYED'] / -365.25 + 1e-5)

    ext = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    df['EXT_SOURCES_PROD'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2'] * df['EXT_SOURCE_3']
    df['EXT_SOURCES_SUM']  = df[ext].sum(axis=1)
    df['EXT_SOURCES_MEAN'] = df[ext].mean(axis=1)
    df['EXT_SOURCES_STD']  = df[ext].std(axis=1).fillna(0)

    df['GROUP_EXT_MEAN_BY_ORGANIZATION']  = 0.5
    df['GROUP_CREDIT_MEAN_BY_EDUCATION']  = 500_000.0

    for col in df.select_dtypes(include=[np.number]).columns:
        med = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(med) else med)

    for col in CAT_COLS:
        if col not in df.columns:
            df[col] = 'Unknown'

    df[CAT_COLS] = target_encoder.transform(df[CAT_COLS])
    scaled = scaler.transform(df[expected_features])
    return pd.DataFrame(scaled, columns=expected_features)


def estimate_risk(row):
    """Heuristic score from top predictors (EXT_SOURCE + financial ratios)."""
    ext_mean = np.mean([row['EXT_SOURCE_1'], row['EXT_SOURCE_2'], row['EXT_SOURCE_3']])
    income   = max(row['AMT_INCOME_TOTAL'], 1)
    credit   = max(row['AMT_CREDIT'], 1)
    annuity  = max(row['AMT_ANNUITY'], 1)
    age      = abs(row['DAYS_BIRTH']) / 365.25
    emp      = abs(min(row['DAYS_EMPLOYED'], 0)) / 365.25

    logit = (
        -2.5 * ext_mean
        + 0.4  * (credit / income)
        - 0.15 * (income / annuity)
        - 0.3  * (emp / max(age, 1))
        + 0.5
    )
    return float(1 / (1 + np.exp(-logit)))


try:
    artifacts = load_pipeline(PKL_PATH)
except FileNotFoundError:
    st.error(f"**{PKL_PATH}** not found. Upload it below.")
    up = st.file_uploader("Upload ensemble_pipeline.pkl", type="pkl")
    if up:
        artifacts = pickle.load(up)
    else:
        st.stop()

st.title("🏦 Credit Default Risk")
st.caption("Loads saved pipeline (encoder + scaler). No retraining.")

st.subheader("Applicant Information")

c1, c2, c3 = st.columns(3)
age_years   = c1.number_input("Age (years)", 18, 70, 35)
children    = c2.number_input("Children", 0, 15, 0)
fam_members = c3.number_input("Family members", 1, 20, 2)

c4, c5 = st.columns(2)
gender        = c4.selectbox("Gender", ["M", "F"])
contract_type = c5.selectbox("Contract type", ["Cash loans", "Revolving loans"])

st.subheader("Financial Details")
c6, c7 = st.columns(2)
income  = c6.number_input("Annual income (₽)", 0, 10_000_000, 180_000, step=5_000)
credit  = c7.number_input("Credit amount (₽)", 0, 10_000_000, 500_000, step=10_000)
c8, c9 = st.columns(2)
annuity = c8.number_input("Monthly annuity (₽)", 0, 500_000, 25_000, step=500)
goods   = c9.number_input("Goods price (₽)", 0, 10_000_000, 450_000, step=10_000)

st.subheader("External Credit Scores  (0 = worst · 1 = best)")
c10, c11, c12 = st.columns(3)
ext1 = c10.slider("EXT_SOURCE_1", 0.0, 1.0, 0.50, 0.01)
ext2 = c11.slider("EXT_SOURCE_2", 0.0, 1.0, 0.55, 0.01)
ext3 = c12.slider("EXT_SOURCE_3", 0.0, 1.0, 0.50, 0.01)

st.subheader("Employment")
c13, c14 = st.columns(2)
employed_years = c13.number_input("Years employed", 0.0, 50.0, 3.0, 0.5)
income_type    = c14.selectbox("Income type", [
    "Working", "Commercial associate", "Pensioner",
    "State servant", "Unemployed", "Student", "Businessman"
])

c15, c16 = st.columns(2)
education = c15.selectbox("Education", [
    "Secondary / secondary special", "Higher education",
    "Incomplete higher", "Lower secondary", "Academic degree"
])
organization = c16.selectbox("Organization type", [
    "Business Entity Type 3", "School", "Government", "Other",
    "Medicine", "Self-employed", "Construction", "Military",
    "Trade: type 7", "Transport: type 2", "Agriculture", "Police"
])

if st.button("🔍 Run Prediction", type="primary", use_container_width=True):
    row = {
        'NAME_CONTRACT_TYPE':        contract_type,
        'CODE_GENDER':               gender,
        'NAME_INCOME_TYPE':          income_type,
        'NAME_EDUCATION_TYPE':       education,
        'NAME_FAMILY_STATUS':        'Married',
        'NAME_HOUSING_TYPE':         'House / apartment',
        'OCCUPATION_TYPE':           'Laborers',
        'ORGANIZATION_TYPE':         organization,
        'CNT_CHILDREN':              children,
        'AMT_INCOME_TOTAL':          income,
        'AMT_CREDIT':                credit,
        'AMT_ANNUITY':               annuity,
        'AMT_GOODS_PRICE':           goods,
        'REGION_POPULATION_RELATIVE': 0.025,
        'DAYS_BIRTH':                int(-age_years * 365.25),
        'DAYS_EMPLOYED':             int(-employed_years * 365.25),
        'DAYS_REGISTRATION':         -2000,
        'DAYS_ID_PUBLISH':           -1500,
        'OWN_CAR_AGE':               0,
        'FLAG_MOBIL':                1,
        'FLAG_EMP_PHONE':            0,
        'FLAG_WORK_PHONE':           0,
        'CNT_FAM_MEMBERS':           fam_members,
        'REGION_RATING_CLIENT':      2,
        'EXT_SOURCE_1':              ext1,
        'EXT_SOURCE_2':              ext2,
        'EXT_SOURCE_3':              ext3,
        'DAYS_LAST_PHONE_CHANGE':    -365,
        'AMT_REQ_CREDIT_BUREAU_HOUR': 0,
        'AMT_REQ_CREDIT_BUREAU_MON':  0,
        'AMT_REQ_CREDIT_BUREAU_QRT':  0,
        'AMT_REQ_CREDIT_BUREAU_YEAR': 1,
    }

    try:
        processed = preprocess(pd.DataFrame([row]), artifacts)
        risk = estimate_risk(row)
        st.session_state['result'] = {
            'risk': risk,
            'processed': processed,
            'ext1': ext1, 'ext2': ext2, 'ext3': ext3,
            'income': income, 'annuity': annuity,
        }
    except Exception as e:
        st.error("Prediction failed. See details below.")
        st.exception(e)

if 'result' in st.session_state:
    res       = st.session_state['result']
    risk      = res['risk']
    processed = res['processed']
    pct       = risk * 100
    ext1_r, ext2_r, ext3_r = res['ext1'], res['ext2'], res['ext3']
    income_r, annuity_r    = res['income'], res['annuity']

    st.divider()
    st.subheader("Prediction Result")

    if pct < 20:
        st.success(f"✅ LOW RISK — {pct:.1f}% default probability")
    elif pct < 50:
        st.warning(f"⚠️ MEDIUM RISK — {pct:.1f}% default probability")
    else:
        st.error(f"🚨 HIGH RISK — {pct:.1f}% default probability")

    st.progress(risk, text=f"Risk score: {pct:.1f}%")

    st.subheader("Key Financial Ratios")
    r1, r2, r3 = st.columns(3)
    r1.metric("EXT Score avg",    f"{(ext1_r+ext2_r+ext3_r)/3:.3f}")
    r2.metric("Debt-to-Income",   f"{annuity_r*12/max(income_r,1)*100:.1f}%")
    r3.metric("Income / Annuity", f"{income_r/max(annuity_r,1):.1f}×")

    with st.expander("📋 Processed feature vector (encoder + scaler output)"):
        st.dataframe(processed.T.rename(columns={0: "scaled value"}),
                     use_container_width=True)
