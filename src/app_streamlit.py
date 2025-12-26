import os
import sys

import streamlit as st

# --- Make 'src' importable when running this file directly ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.predict_pipeline import WaterQualityPredictor


st.set_page_config(page_title="Water-Borne Disease Detection", layout="centered")

st.title("💧 Water Safety & Potability Checker")
st.write(
    "Enter water quality parameters to predict whether the water is **Safe** or **Unsafe** for drinking."
)

predictor = WaterQualityPredictor("safe_unsafe_rf.pkl")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        ph = st.number_input("pH (0 - 14)", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
        hardness = st.number_input("Hardness", min_value=0.0, value=200.0)
        solids = st.number_input("Solids (TDS)", min_value=0.0, value=20000.0)
        chloramines = st.number_input("Chloramines", min_value=0.0, value=7.0)
        sulfate = st.number_input("Sulfate", min_value=0.0, value=330.0)
        conductivity = st.number_input("Conductivity", min_value=0.0, value=420.0)

    with col2:
        organic_carbon = st.number_input("Organic carbon", min_value=0.0, value=14.0)
        trihalo = st.number_input("Trihalomethanes", min_value=0.0, value=60.0)
        turbidity = st.number_input("Turbidity", min_value=0.0, value=4.0)
        temperature = st.number_input("Temperature (°C)", min_value=0.0, value=27.0)
        bacteria = st.number_input("Bacteria (E.coli count)", min_value=0.0, value=150.0)
        water_source = st.selectbox(
            "Water source type",
            ["Groundwater", "River", "Lake", "Municipal", "Well"],
        )

    submitted = st.form_submit_button("Predict Safety")

if submitted:
    input_data = {
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalo,
        "Turbidity": turbidity,
        "temperature": temperature,
        "bacteria_ecoli": bacteria,
        "water_source_type": water_source,
    }

    try:
        result = predictor.predict(input_data)
        st.subheader(f"Prediction: **{result['safe_label']}**")
        st.write(f"Probability Safe: `{result['prob_safe']:.3f}`")
        st.write(f"Probability Unsafe: `{result['prob_unsafe']:.3f}`")

        if result["safe_label"] == "Unsafe":
            st.warning("⚠ The model indicates this water sample is **UNSAFE**. Consider treatment or alternative sources.")
        else:
            st.success("✅ The model indicates this water sample is **SAFE** under the given parameters.")
    except Exception as e:
        st.error(f"Error: {e}")
