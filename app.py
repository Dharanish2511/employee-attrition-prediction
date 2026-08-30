"""Streamlit interface for the saved employee attrition pipeline."""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH, SCHEMA_PATH = ROOT / "models" / "employee_attrition_model.joblib", ROOT / "reports" / "feature_schema.json"
st.set_page_config(page_title="Employee Attrition Prediction", page_icon="👥", layout="wide")

@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

model_pipeline, schema = load_artifacts()
st.title("Employee Attrition Prediction")
st.write("Estimate the probability that an employee is in the voluntary-resignation class.")
st.info("Educational use only: use results to support human review, never as an automated employment decision.")
with st.form("employee_inputs"):
    columns, values = st.columns(2), {}
    for index, feature in enumerate(schema["feature_columns"]):
        with columns[index % 2]:
            label = " ".join(feature.replace("_", " ").split())
            if feature in schema["numeric"]:
                detail = schema["numeric"][feature]
                values[feature] = st.number_input(label, min_value=float(detail["min"]), max_value=float(detail["max"]), value=float(detail["default"]), key=feature)
            else:
                detail = schema["categorical"][feature]
                values[feature] = st.selectbox(label, detail["options"], index=detail["options"].index(detail["default"]), key=feature)
    submitted = st.form_submit_button("Predict Attrition", type="primary")
if submitted:
    input_row = pd.DataFrame([values], columns=schema["feature_columns"])
    probability = float(model_pipeline.predict_proba(input_row)[0, 1])
    predicted_class = int(model_pipeline.predict(input_row)[0])
    st.metric("Estimated probability of attrition", f"{probability:.1%}")
    if predicted_class:
        st.warning("Prediction: likely to leave (using the model's 0.50 decision threshold).")
    else:
        st.success("Prediction: likely to stay (using the model's 0.50 decision threshold).")
