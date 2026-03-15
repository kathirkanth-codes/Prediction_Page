import streamlit as st
import pandas as pd
import joblib
import os

from pdf_csv import convert_pdf_to_csv
from preprocessing import preprocess_transactions
from feature_engineering import create_features


st.title("Bank Statement Spending Predictor")

uploaded_file = st.file_uploader("Upload Bank Statement PDF", type=["pdf"])

if uploaded_file:

    os.makedirs("data", exist_ok=True)

    pdf_path = "data/input.pdf"
    raw_csv = "data/raw.csv"
    clean_csv = "data/clean.csv"
    feature_csv = "data/features.csv"

    # save uploaded pdf
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.write("PDF uploaded")

    # Step 1 PDF → CSV
    convert_pdf_to_csv(pdf_path, raw_csv)

    # Step 2 preprocessing
    preprocess_transactions(raw_csv, clean_csv)

    # Step 3 feature engineering
    create_features(clean_csv, feature_csv)

    df = pd.read_csv(feature_csv)

    if len(df) == 0:
        st.error("Not enough data to predict")
    else:

        model = joblib.load("model1.pkl")

        features = [
            "lag1",
            "lag2",
            "lag3",
            "rolling_avg",
            "rolling_std",
            "trend",
            "momentum",
            "month_sin",
            "month_cos"
        ]

        latest = df.tail(1)

        X = latest[features]

        prediction = model.predict(X)

        st.success("Prediction Completed")

        st.write("Category:", latest["category"].values[0])
        st.write("Predicted Next Month Spending:", float(prediction[0]))