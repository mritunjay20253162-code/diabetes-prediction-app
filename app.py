import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Load the trained model
# Note: Ensure diabetes_model.pkl is in the same folder as this script
model = joblib.load('diabetes_model.pkl')

st.title("Diabetes Probability Predictor")
st.write("Enter the patient details below to calculate the probability of being diabetic.")

# 2. Create input fields for all 8 features
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, step=1)
    glucose = st.number_input("Glucose", min_value=0)
    blood_pressure = st.number_input("Blood Pressure", min_value=0)
    skin_thickness = st.number_input("Skin Thickness", min_value=0)

with col2:
    insulin = st.number_input("Insulin", min_value=0)
    bmi = st.number_input("BMI", min_value=0.0, format="%.1f")
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f")
    age = st.number_input("Age", min_value=0, step=1)

# 3. Prediction Logic
if st.button("Predict Probability"):
    # Arrange inputs into the same format the model was trained on
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, 
                            insulin, bmi, dpf, age]])
    
    prediction = model.predict(input_data)
    
    # Display the result
    probability = prediction[0]
    st.subheader(f"Probability of being Diabetic: {probability:.2%}")
    
    if probability > 0.5:
        st.warning("High risk detected.")
    else:
        st.success("Low risk detected.")


# This adds a section on the left-hand side
st.sidebar.title("Developer Info")
st.sidebar.write("👤 **Name:** Mritunjay Kumar Singh")
st.sidebar.write("🎓 **College:** MNNIT Allahabad")
st.sidebar.write("📅 **Project Date:** 25 December 2025")