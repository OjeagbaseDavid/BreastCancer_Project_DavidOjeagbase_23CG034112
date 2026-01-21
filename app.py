import streamlit as st
import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load("model/breast_cancer_model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.title("Breast Cancer Prediction System")
st.write("This system is for educational purposes only.")

st.subheader("Enter Tumor Feature Values")

radius = st.number_input("Radius Mean", min_value=0.0, format="%.5f")
texture = st.number_input("Texture Mean", min_value=0.0, format="%.5f")
perimeter = st.number_input("Perimeter Mean", min_value=0.0, format="%.5f")
area = st.number_input("Area Mean", min_value=0.0, format="%.5f")
compactness = st.number_input("Compactness Mean", min_value=0.0, format="%.5f")

if st.button("Predict"):
    input_data = np.array([[radius, texture, perimeter, area, compactness]])
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.success("Prediction Result: Benign")
    else:
        st.error("Prediction Result: Malignant")
