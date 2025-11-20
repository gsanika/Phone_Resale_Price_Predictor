import streamlit as st
import pandas as pd
import pickle
import requests
import io


df = pd.read_csv("used_phone.csv")
file_id = "1QAgZdOd_ru92xKWhz7Q1hiCOyn1qEy8q"
pickle_url = f"https://drive.google.com/uc?export=download&id={file_id}"

r = requests.get(pickle_url)
model = pickle.load(io.BytesIO(r.content))
st.set_page_config(
    page_title="📱 Phone Resale Price Predictor",
    page_icon="📱"
)

st.title("📱 Phone Resale Price Predictor")
st.write("Enter phone details below to estimate resale value.")

# Selectboxes
brand = st.selectbox("Select Brand", df["brand"].unique())
model = st.selectbox("Select Model", df["model"].unique())
ram = st.selectbox("Select RAM (GB)", df["ram_gb"].unique())
storage = st.selectbox("Select Storage (GB)", df["storage_gb"].unique())
condition = st.number_input("Condition (0=Fair, 1=Good, 2=Like New)", 0, 2, 1)
battery = st.number_input("Battery Health (%)", 1, 100, 80)
age = st.number_input("Age (years)", 0, 10, 1)
original_price = st.number_input("Original Price (₹)", 1000, 200000, 15000)


# Input for prediction
input_df = pd.DataFrame([[brand, model, ram, storage, 
                          condition, battery, age, original_price]],
                        columns=[
                            "brand", "model", "ram_gb", "storage_gb",
                            "condition", "battery_health", "age_years",
                            "original_price"
                        ])

# Predict
if st.button("Predict Price"):
    prediction = model.predict(input_df)[0]
    st.success(f"💰 Estimated Resale Price: ₹{int(prediction)}")

