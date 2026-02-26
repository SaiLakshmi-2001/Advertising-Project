import streamlit as st
import numpy as np
import joblib

model = joblib.load("model.pkl")

st.title("Sales Prediction App")
st.write("Enter Advertising Budget:")

tv = st.number_input("TV Budget", min_value=0.0)
radio = st.number_input("Radio Budget", min_value=0.0)
newspaper = st.number_input("Newspaper Budget", min_value=0.0)

if st.button("Predict"):
    input_data = np.array([[tv, radio, newspaper]])
    prediction = model.predict(input_data)
    st.success(f"Predicted Sales: {prediction[0]:.2f}")