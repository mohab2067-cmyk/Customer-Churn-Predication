"""
Customer Churn Prediction — simple GUI (Bonus 2)

Run from the repo root:
    streamlit run app/app.py

Needs models/churn_model.joblib, created by the last section of
notebooks/06_Bonus_Advanced_Models_Malak.ipynb.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATHS = [ROOT / "models" / "churn_model.joblib", Path("models/churn_model.joblib"),
               Path("churn_model.joblib")]

# Friendly labels for the form (column name -> label shown to the user)
LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen (65+)", "Partner": "Has a partner",
    "Dependents": "Has dependents", "tenure": "Tenure (months with the company)",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges ($)", "TotalCharges": "Total charges so far ($)",
}
GROUPS = {
    "👤 Customer": ["gender", "SeniorCitizen", "Partner", "Dependents"],
    "📡 Services": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                   "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],
    "💳 Contract & billing": ["Contract", "PaperlessBilling", "PaymentMethod"],
}


@st.cache_resource
def load_bundle():
    for p in MODEL_PATHS:
        if p.exists():
            return joblib.load(p)
    return None


def risk_level(p):
    if p >= 0.7:
        return "High risk", "error", "Call the customer now and offer a retention deal (discount or contract upgrade)."
    if p >= 0.4:
        return "Medium risk", "warning", "Send a personalised offer and check for open support issues."
    return "Low risk", "success", "No action needed — keep the normal service."


def predict(bundle, row: dict) -> float:
    X = pd.DataFrame([row])[bundle["num_cols"] + bundle["cat_cols"]]
    for c, (lo, hi) in bundle.get("iqr_bounds", {}).items():   # same outlier capping as training
        X[c] = X[c].clip(lo, hi)
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        try:
            return float(model.predict_proba(X)[0, 1])
        except AttributeError:
            pass
    # SVM without probabilities: turn the distance into a 0-1 score
    import numpy as np
    return float(1 / (1 + np.exp(-model.decision_function(X)[0])))


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Predictor")
st.caption("Machine Learning project · Helwan National University · Enter a customer's details to estimate the risk of churn.")

bundle = load_bundle()
if bundle is None:
    st.error("Model file not found. Run the last section of `notebooks/06_Bonus_Advanced_Models_Malak.ipynb` "
             "to create `models/churn_model.joblib`, then reload this page.")
    st.stop()

with st.sidebar:
    st.subheader("Model")
    st.write(f"**{bundle['model_name']}**")
    for k, v in bundle["metrics"].items():
        st.write(f"{k}: `{v:.3f}`")

row = {}
cols = st.columns(3)
for col, (title, fields) in zip(cols, GROUPS.items()):
    with col:
        st.subheader(title)
        for f in fields:
            if f in bundle["cat_options"]:
                opts = bundle["cat_options"][f]
                row[f] = st.selectbox(LABELS.get(f, f), opts, key=f)

st.subheader("📊 Usage & charges")
lo_t, hi_t, med_t = bundle["num_ranges"]["tenure"]
lo_m, hi_m, med_m = bundle["num_ranges"]["MonthlyCharges"]
c1, c2, c3 = st.columns(3)
with c1:
    row["tenure"] = st.slider(LABELS["tenure"], int(lo_t), int(hi_t), int(med_t))
with c2:
    row["MonthlyCharges"] = st.slider(LABELS["MonthlyCharges"], float(lo_m), float(hi_m), float(round(med_m, 2)))
with c3:
    row["TotalCharges"] = st.number_input(LABELS["TotalCharges"], min_value=0.0,
                                          value=float(round(row["tenure"] * row["MonthlyCharges"], 2)),
                                          help="Defaults to tenure × monthly charges.")

# any column the form doesn't cover gets the most common / median value
for c in bundle["cat_cols"]:
    row.setdefault(c, bundle["cat_options"][c][0])
for c in bundle["num_cols"]:
    row.setdefault(c, bundle["num_ranges"][c][2])

if st.button("Predict churn", type="primary", use_container_width=True):
    p = predict(bundle, row)
    label, kind, action = risk_level(p)
    st.divider()
    m1, m2 = st.columns([1, 2])
    with m1:
        st.metric("Churn probability", f"{p:.0%}")
        st.progress(min(max(p, 0.0), 1.0))
    with m2:
        getattr(st, kind)(f"**{label}** — {action}")
        st.write("Prediction:", "**Will churn** (1)" if p >= 0.5 else "**Will stay** (0)")
    with st.expander("Input sent to the model"):
        st.dataframe(pd.DataFrame([row]))
