import streamlit as st
import pandas as pd
import joblib

#  PAGE CONFIG 
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

#  LOAD MODEL 
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")


# CUSTOM CSS 
st.markdown("""
<style>

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #fff5f5 0%, #f5f9ff 100%);
    }

    /* Main container */
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Header */
    .header {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        padding: 30px;
        border-radius: 25px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(255, 65, 108, 0.25);
        margin-bottom: 25px;
    }

    .header h1 {
        font-size: 38px;
        margin-bottom: 5px;
        font-weight: 800;
    }

    .header p {
        font-size: 17px;
        margin: 0;
        opacity: 0.95;
    }

    /* Section cards */
    .card {
        background: rgba(255,255,255,0.95);
        padding: 25px;
        border-radius: 20px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.08);
        margin-bottom: 20px;
        border: 1px solid rgba(255,255,255,0.7);
    }

    .section-title {
        font-size: 23px;
        font-weight: 700;
        color: #222;
        margin-bottom: 15px;
    }

    /* Predict button */
    div.stButton > button {
        width: 100%;
        height: 55px;
        border-radius: 15px;
        border: none;
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        color: white;
        font-size: 20px;
        font-weight: 700;
        box-shadow: 0 8px 20px rgba(255,65,108,0.3);
        transition: 0.3s;
    }

    div.stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 25px rgba(255,65,108,0.4);
    }

    /* Result */
    .result {
        padding: 25px;
        border-radius: 20px;
        text-align: center;
        margin-top: 25px;
        background: white;
        box-shadow: 0 8px 25px rgba(0,0,0,0.08);
    }

    .result h2 {
        font-size: 30px;
        margin-bottom: 10px;
    }

    .probability {
        font-size: 22px;
        font-weight: 700;
        margin-top: 10px;
    }

    /* Footer */
    .footer {
        text-align: center;
        margin-top: 35px;
        color: #777;
        font-size: 14px;
    }

</style>
""", unsafe_allow_html=True)


#  HEADER 

st.markdown("""
<div class="header">
    <h1>❤️ Heart Disease Prediction</h1>
    <p>AI-powered health risk prediction system</p>
</div>
""", unsafe_allow_html=True)


#PATIENT INFORMATION

st.markdown("""
<div class="card">
<div class="section-title">👤 Patient Information</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    age = st.slider(
        "🎂 Age",
        18,
        100,
        42
    )

with col2:
    sex = st.selectbox(
        "⚧ Sex",
        ["M", "F"]
    )

st.markdown("</div>", unsafe_allow_html=True)


# HEART PARAMETERS

st.markdown("""
<div class="card">
<div class="section-title">🫀 Heart Parameters</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:

    resting_bp = st.number_input(
        "🩸 Resting Blood Pressure",
        min_value=80,
        max_value=200,
        value=120
    )

    cholesterol = st.number_input(
        "🧪 Cholesterol (mg/dl)",
        min_value=50,
        max_value=600,
        value=200
    )

with col2:

    max_hr = st.slider(
        "💓 Maximum Heart Rate",
        60,
        220,
        150
    )

    oldpeak = st.slider(
        "📉 Oldpeak (ST Depression)",
        0.0,
        6.0,
        1.0
    )

st.markdown("</div>", unsafe_allow_html=True)


#  PREDICTION 

if st.button("🔍 Predict Heart Disease Risk"):

    # Encode sex
    sex_value = 1 if sex == "M" else 0

    raw_input = {
        "Age": age,
        "Sex": sex_value,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak
    }

    input_df = pd.DataFrame([raw_input])

    # Add missing columns
    for col in expected_columns:

        if col not in input_df.columns:
            input_df[col] = 0

    # Correct column order
    input_df = input_df[expected_columns]

    # Scale
    scaled_input = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(scaled_input)[0]

    # Probability
    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(scaled_input)[0][1]


    #  RESULT

    if prediction == 1:

        st.markdown(f"""
        <div class="result">
            <h2>⚠️ Higher Risk Detected</h2>
            <p>Please consider consulting a qualified healthcare professional.</p>
            <div class="probability">
                Risk Probability: {probability * 100:.2f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(f"""
        <div class="result">
            <h2>✅ Lower Risk Detected</h2>
            <p>The model predicts a lower likelihood of heart disease.</p>
            <div class="probability">
                Risk Probability: {probability * 100:.2f}%
            </div>
        </div>
        """, unsafe_allow_html=True)


# FOOTER 

st.markdown("""
<div class="footer">
    ❤️ Heart Disease Prediction System &nbsp; | &nbsp;
    Developed by <b>Vipin</b>
    <br>
    <small>For educational purposes only — not a medical diagnosis.</small>
</div>
""", unsafe_allow_html=True)