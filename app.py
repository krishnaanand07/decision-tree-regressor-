import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)

# Custom CSS for premium feel
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #28a745;
        color: white;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #218838;
        border: none;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 15px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🚗 Car Price Prediction App")
st.markdown("### Estimate the resale value of your car using Decision Tree Machine Learning")

# Load model
try:
    model = joblib.load('car_model.joblib')
except:
    st.error("Model file not found. Please run the training notebook first.")
    st.stop()

# Layout
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.subheader("Vehicle Details")
    year = st.slider("Year of Purchase", 1992, 2024, 2015)
    km_driven = st.number_input("Total Kilometers Driven", min_value=0, max_value=1000000, value=50000, step=1000)

with col2:
    st.subheader("Technical Specifications")
    fuel = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
    transmission = st.radio("Transmission Type", ['Manual', 'Automatic'])

with col3:
    st.subheader("Ownership & Sales")
    seller_type = st.selectbox("Seller Category", ['Individual', 'Dealer', 'Trustmark Dealer'])
    owner = st.selectbox("Previous Owners", ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'])

# Mappings (Matching the LabelEncoder order from training)
fuel_mapping = {'Petrol': 4, 'Diesel': 1, 'CNG': 0, 'LPG': 3, 'Electric': 2}
seller_mapping = {'Individual': 1, 'Dealer': 0, 'Trustmark Dealer': 2}
transmission_mapping = {'Manual': 1, 'Automatic': 0}
owner_mapping = {'First Owner': 0, 'Second Owner': 2, 'Third Owner': 4, 'Fourth & Above Owner': 1, 'Test Drive Car': 3}

# Prediction Logic
if st.button("Calculate Estimated Price"):
    # Prepare features
    features = np.array([[
        year, 
        km_driven, 
        fuel_mapping[fuel], 
        seller_mapping[seller_type], 
        transmission_mapping[transmission], 
        owner_mapping[owner]
    ]])
    
    # Predict
    prediction = model.predict(features)[0]
    
    # Display result
    st.markdown(f"""
        <div class="prediction-box">
            <h2 style='color: #28a745;'>Estimated Selling Price</h2>
            <h1 style='font-size: 3em;'>₹ {prediction:,.2f}</h1>
        </div>
        """, unsafe_allow_html=True)
    
    st.balloons()

st.sidebar.info("This app uses a Decision Tree Regressor trained on the Car Dekho dataset.")
