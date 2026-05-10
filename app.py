import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# PAGE CONFIG
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

# PROFESSIONAL CSS

st.markdown("""
<style>

.main {
    background: linear-gradient(to bottom, #f8fafc, #eef2f7);
}

/* Title */
h1 {
    text-align: center;
    font-size: 40px;
    font-weight: 800;
    color: #0f172a;
}

/* Section headings */
h2, h3 {
    font-weight: 700;
    color: #1e293b;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white;
    border-radius: 10px;
    height: 3em;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

.stButton>button:hover {
    transform: scale(1.02);
}

/* Cards */
.card {
    background: green;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0px 6px 18px rgba(0,0,0,0.08);
    margin: 15px 0;
    border-left: 6px solid #2563eb;
}

</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown("""
<div style="
    background: linear-gradient(135deg,#2563eb,#1e3a8a);
    padding: 25px;
    border-radius: 15px;
    text-align:center;
    color:white;
    margin-bottom:20px;
">
    <h1 style="color:white;">AI Disease Prediction System</h1>
    <p style="font-size:18px;">Smart Healthcare Analytics Dashboard</p>
</div>
""", unsafe_allow_html=True)

# LOAD MODELS
model = joblib.load("models/disease_prediction_model.pkl")
scaler = joblib.load("models/scaler.pkl")
gender_encoder = joblib.load("models/gender_encoder.pkl")
disease_encoder = joblib.load("models/disease_encoder.pkl")

# INPUT SECTION (CLEAN MEDICAL FORMAT)
st.markdown("## Patient Information")

col1, col2 = st.columns(2)

with col1:
    doctor_name = st.text_input("Doctor's Name")
    patient_id = st.text_input("Patient ID")
    age = st.number_input("Age (1 - 100)", 1, 100, 30)
    gender = st.selectbox("Gender (Male / Female)", ["Male", "Female"])
    fever = st.selectbox("Fever (0 - No, 1 - Yes)", [0, 1])
    cough = st.selectbox("Cough (0 - No, 1 - Yes)", [0, 1])
    headache = st.selectbox("Headache (0 - No, 1 - Yes)", [0, 1])
    chestpain = st.selectbox("Chest Pain (0 - No, 1 - Yes)", [0, 1])


with col2:
    patient_name = st.text_input("Patient's Name")
    bp = st.number_input("Blood Pressure (90 - 140)", 50, 250, 120)
    sugar = st.number_input("Sugar Level (70 - 140)", 50, 500, 100)
    cholesterol = st.number_input("Cholesterol (< 200)", 100, 500, 180)
    bmi = st.number_input("BMI (18.5 - 24.9)", 10.0, 60.0, 24.0)
    heartrate = st.number_input("Heart Rate (60 - 100)", 30, 200, 72)
    smoking = st.selectbox("Smoking (0 - No, 1 - Yes)", [0, 1])
    alcohol = st.selectbox("Alcohol (0 - No, 1 - Yes)", [0, 1])


# FEATURE ENGINEERING
High_BP = 1 if bp > 140 else 0
High_Sugar = 1 if sugar > 150 else 0
High_Cholesterol = 1 if cholesterol > 240 else 0
Obesity = 1 if bmi > 30 else 0

Cardiac_Risk = 1 if chestpain == 1 and bp > 140 else 0
Diabetes_Risk = 1 if sugar > 150 and bmi > 30 else 0
Cholesterol_Risk = 1 if cholesterol > 250 else 0
Elderly = 1 if age > 60 else 0

gender_encoded = gender_encoder.transform([gender])[0]


# PREDICTION

if st.button("Predict Disease"):

    input_data = np.array([[
        age,
        gender_encoded,
        fever,
        cough,
        headache,
        chestpain,
        bp,
        sugar,
        cholesterol,
        bmi,
        heartrate,
        smoking,
        alcohol,

        High_BP,
        High_Sugar,
        High_Cholesterol,
        Obesity,
        Cardiac_Risk,
        Diabetes_Risk,
        Cholesterol_Risk,
        Elderly
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    disease = disease_encoder.inverse_transform(prediction)[0]

    probability = np.max(model.predict_proba(input_scaled)) * 100

    risk_level = (
        "High Risk" if probability > 80 else
        "Moderate Risk" if probability > 60 else
        "Low Risk"
    )

    
    # RESULT CARD
    st.markdown(f"""
    <div class="card">
        <h3>Prediction Result</h3>
        <p><b>Disease:</b> {disease}</p>
        <p><b>Confidence:</b> {probability:.2f}%</p>
        <p><b>Risk Level:</b> {risk_level}</p>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    colm1, colm2, colm3 = st.columns(3)
    colm1.metric("Disease", disease)
    colm2.metric("Confidence", f"{probability:.2f}%")
    colm3.metric("Risk", risk_level)

    # INSIGHTS
    
    st.subheader("Health Insights")

    insights = []

    if sugar > 150:
        insights.append("High sugar level detected")
    if bp > 140:
        insights.append("High blood pressure detected")
    if cholesterol > 240:
        insights.append("High cholesterol detected")
    if bmi > 30:
        insights.append("Obesity risk detected")
    if chestpain == 1:
        insights.append("Chest pain symptom present")
    if age > 60:
        insights.append("Elderly patient risk")

    for i in insights:
        st.write("•", i)

    # GRAPH
    st.subheader("Health Parameters Overview")

    df = pd.DataFrame({
        "Parameter": ["Sugar", "BP", "Cholesterol", "BMI", "HeartRate"],
        "Value": [sugar, bp, cholesterol, bmi, heartrate]
    })

    fig, ax = plt.subplots()
    sns.barplot(x="Parameter", y="Value", data=df, ax=ax)
    st.pyplot(fig)

    # DOWNLOAD REPORT (TEXT FILE)
    report = f"""
==============================
      HEALTHCARE REPORT
==============================

Generated On: {datetime.now()}

Patient ID: {patient_id}
Patient Name: {patient_name}
Doctor Name: {doctor_name}
Age: {age}
Gender: {gender}

------------------------------
PREDICTION RESULT
------------------------------

Predicted Disease: {disease}
Prediction Confidence: {probability:.2f}%
Risk Level: {risk_level}

------------------------------
SYMPTOMS
------------------------------

Fever: {fever}
Cough: {cough}
Headache: {headache}
Chest Pain: {chestpain}

------------------------------
HEALTH PARAMETERS
------------------------------

Blood Pressure: {bp}
Sugar Level: {sugar}
Cholesterol: {cholesterol}
BMI: {bmi}
Heart Rate: {heartrate}
Smoking: {smoking}
Alcohol: {alcohol}

------------------------------
CLINICAL INSIGHTS
------------------------------

{chr(10).join(insights) if insights else "No major abnormal findings detected."}

==============================
AI DISEASE PREDICTION SYSTEM
==============================
"""

    st.download_button(
    label="Download Patient Report (TXT)",
    data=report,
    file_name=f"{patient_id}_health_report.txt",
    mime="text/plain"
    )

# FOOTER
st.markdown("""
<hr>
<div style="text-align:center; color:gray;">
Educational Project - Not for Medical Diagnosis
</div>
""", unsafe_allow_html=True)