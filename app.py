import streamlit as st
import pickle
import pandas as pd

# Load Model
model = pickle.load(open("knn_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Heart Disease Prediction")

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient details below.")

# Only 7 input fields
age = st.number_input("Age", 1, 120, 45)

sex = st.selectbox("Gender", ["Female", "Male"])

cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])

trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)

chol = st.number_input("Cholesterol", 100, 600, 200)

thalach = st.number_input("Maximum Heart Rate", 60, 250, 150)

exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])

# Convert categorical values
sex = 1 if sex == "Male" else 0
exang = 1 if exang == "Yes" else 0

if st.button("Predict"):

    sample = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "thalach": thalach,
        "exang": exang
    }])

    sample = scaler.transform(sample)

    prediction = model.predict(sample)

if prediction[0] == 0:
    st.error("⚠️ Heart Disease Detected")
else:
    st.success("✅ No Heart Disease")