
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="ClearPredict",
    page_icon="🎗️",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "tuned_random_forest_model.pkl"
THRESHOLD = 0.35

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

st.title("🎗️ ClearPredict")
st.subheader("Breast Cancer 10-Year Mortality Prediction")

st.info(
    "Research-based machine learning prototype. "
    "Enter clinical and molecular characteristics below."
)

options = {
    "Cancer Type": ["Breast Cancer", "Breast Sarcoma"],
    "Cancer Type Detailed": [
        "Breast", "Breast Angiosarcoma",
        "Breast Invasive Ductal Carcinoma",
        "Breast Invasive Lobular Carcinoma",
        "Breast Invasive Mixed Mucinous Carcinoma",
        "Breast Mixed Ductal and Lobular Carcinoma",
        "Invasive Breast Carcinoma",
        "Metaplastic Breast Cancer"
    ],
    "Cellularity": ["High", "Low", "Moderate"],
    "Pam50 + Claudin-low subtype": [
        "Basal", "Her2", "LumA", "LumB", "NC",
        "Normal", "claudin-low"
    ],
    "Cohort": [1.0, 2.0, 3.0, 4.0, 5.0],
    "ER status measured by IHC": ["Negative", "Positve"],
    "ER Status": ["Negative", "Positive"],
    "Neoplasm Histologic Grade": [1.0, 2.0, 3.0],
    "HER2 status measured by SNP6": [
        "Gain", "Loss", "Neutral", "Undef"
    ],
    "HER2 Status": ["Negative", "Positive"],
    "Tumor Other Histologic Subtype": [
        "Ductal/NST", "Lobular", "Medullary",
        "Metaplastic", "Mixed", "Mucinous",
        "Other", "Tubular/ cribriform"
    ],
    "Inferred Menopausal State": ["Post", "Pre"],
    "Integrative Cluster": [
        "1", "10", "2", "3", "4ER+", "4ER-",
        "5", "6", "7", "8", "9"
    ],
    "Primary Tumor Laterality": ["Left", "Right"],
    "Oncotree Code": [
        "BRCA", "BREAST", "IDC", "ILC",
        "IMMC", "MBC", "MDLC", "PBS"
    ],
    "PR Status": ["Negative", "Positive"],
    "Sex": ["Female"],
    "3-Gene classifier subtype": [
        "ER+/HER2- High Prolif",
        "ER+/HER2- Low Prolif",
        "ER-/HER2-",
        "HER2+"
    ],
    "Tumor Stage": [0.0, 1.0, 2.0, 3.0, 4.0]
}

st.header("Patient Information")

with st.form("patient_form"):

    st.subheader("Numerical Features")

    age = st.number_input(
        "Age at Diagnosis", 18.0, 120.0, 50.0
    )
    lymph = st.number_input(
        "Lymph nodes examined positive", 0.0, 100.0, 0.0
    )
    mutation = st.number_input(
        "Mutation Count", 0.0, 100.0, 5.0
    )
    npi = st.number_input(
        "Nottingham prognostic index", 0.0, 10.0, 3.0
    )
    tumor_size = st.number_input(
        "Tumor Size", 0.0, 300.0, 20.0
    )

    st.subheader("Categorical Features")

    selected = {}

    for feature, values in options.items():
        selected[feature] = st.selectbox(feature, values)

    submitted = st.form_submit_button(
        "Predict 10-Year Mortality Risk",
        use_container_width=True
    )

if submitted:

    patient = {
        "Age at Diagnosis": age,
        "Lymph nodes examined positive": lymph,
        "Mutation Count": mutation,
        "Nottingham prognostic index": npi,
        "Tumor Size": tumor_size,
        **selected
    }

    patient_df = pd.DataFrame([patient])

    try:
        probability = model.predict_proba(patient_df)[0, 1]
        predicted_class = int(probability >= THRESHOLD)

        st.divider()
        st.header("Prediction Results")

        st.metric(
            "10-Year Mortality Probability",
            f"{probability:.2%}"
        )

        st.progress(float(probability))

        if predicted_class == 1:
            st.error("HIGHER PREDICTED RISK")
        else:
            st.success("LOWER PREDICTED RISK")

        st.write(f"Decision threshold: {THRESHOLD}")
        st.dataframe(patient_df)

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()

st.caption(
    "ClearPredict | Educational Research Prototype | "
    "Not validated for clinical use."
)

