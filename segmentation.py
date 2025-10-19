import streamlit as st
import pandas as pd
import numpy as np
import joblib

kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("Customer Segmentation App")
st.write("Enter customer details to predict the segment.")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Income", min_value= 0, max_value=1000000, value=50000)
total_spending = st.number_input("Total Spending", min_value=0, max_value=100000, value=5000)
num_web_purchases = st.number_input("Number of Web Purchases", min_value=0, max_value=100, value=10)
num_store_purchases = st.number_input("Number of Store Purchases", min_value=0, max_value=100, value=5)
num_web_visits = st.number_input("Number of Web Visits", min_value=0, max_value=1000, value=50)
recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=365, value=30)

input_data = pd.DataFrame({
    'Age': [age],
    'Income': [income],
    'Total_spending': [total_spending],
    'NumWebPurchases': [num_web_purchases],
    'NumStorePurchases': [num_store_purchases],
    'NumWebVisitsMonth': [num_web_visits],  
    'Recency': [recency]
})

input_scaled = scaler.transform(input_data)

if st.button("Predict Segment"):

    cluster = kmeans.predict(input_scaled)[0]

    st.success("Prediction Complete!: cluster {cluster}")

    st.write(f"The customer belongs to segment: {cluster}")
    