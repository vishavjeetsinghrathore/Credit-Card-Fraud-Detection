# app.py

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Card Anomaly Detection")

st.title("💳 Credit Card Transaction Anomaly Detection")

# ===============================
# Load Models & Scaler
# ===============================
dbscan = joblib.load("dbscan_model.pkl")
lof = joblib.load("lof_model.pkl")
scaler = joblib.load("scaler.pkl")

uploaded_file = st.file_uploader(
    "Upload credit card transaction CSV",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # ===============================
    # Drop Class column if present
    # ===============================
    if "Class" in df.columns:
        X = df.drop("Class", axis=1)
    else:
        X = df.copy()

    # ===============================
    # Scale Data
    # ===============================
    X_scaled = scaler.transform(X)

    # ===============================
    # DBSCAN (re-fit required)
    # ===============================
    dbscan_labels = dbscan.fit_predict(X_scaled)
    df["DBSCAN_Anomaly"] = dbscan_labels == -1

    # ===============================
    # LOF (predict new data)
    # ===============================
    lof_labels = lof.predict(X_scaled)
    df["LOF_Anomaly"] = lof_labels == -1

    # ===============================
    # Show Results
    # ===============================
    anomalies = df[df["DBSCAN_Anomaly"] | df["LOF_Anomaly"]]

    st.subheader("🚨 Detected Anomalous Transactions")
    st.write(f"Total anomalies detected: {len(anomalies)}")
    st.dataframe(anomalies)
