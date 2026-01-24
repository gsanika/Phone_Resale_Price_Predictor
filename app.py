import streamlit as st
import pandas as pd
import joblib
import gdown
import os
from sklearn.preprocessing import LabelEncoder

# 🔹 Page config
st.set_page_config(
    page_title="📱 Phone Resale Price Predictor",
    page_icon="📱",
    layout="centered"
)

# 🔹 Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("used_phone.csv")

df = load_data()

# 🔹 Download model if not exists
MODEL_PATH = "trained.pkl"

if not os.path.exists(MODEL_PATH):
    with st.spinner("Downloading ML model..."):
        url = "https://drive.google.com/uc?id=1I_ri4YHx7xPvfoANxl8CxHrzjZmfgArR"
        gdown.download(url, MODEL_PATH, quiet=False, fuzzy=True)

# 🔹 Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

ml_model = load_model()

# 🔹 App Title
st.title("📱 Phone Resale Price Predictor")
st.write("Enter phone details below to estimate the resale value.")

# ─────────────────────────────────────
# 🔹 USER INPUTS
# ─────────────────────────────────────

brand = st.selectbox("Select Brand", sorted(df["brand"].unique()))
filtered_models = df[df["brand"] == brand]["model"].unique()
phone_model = st.selectbox("Select Phone Model", sorted(filtered_models))

ram = st.selectbox("RAM (GB)", sorted(df["ram_gb"].unique()))
storage = st.selectbox("Storage (GB)", sorted(df["storage_gb"].unique()))

condition = st.selectbox("Condition", ["Fair", "Good", "Like New"])

battery = st.slider("Battery Health (%)", 50, 100, 80)
age = st.slider("Age (years)", 0, 10, 1)

original_price = st.number_input(
    "Original Price (₹)",
    min_value=1000,
    max_value=200000,
    value=15000,
    step=500
)

# 🔹 Create input DataFrame
input_df = pd.DataFrame([{
    "brand": brand,
    "model": phone_model,
    "ram_gb": ram,
    "storage_gb": storage,
    "condition": condition,
    "battery_health": battery,
    "age_years": age,
    "original_price": original_price
}])

# ─────────────────────────────────────
# 🔹 PREDICTION SECTION
# ─────────────────────────────────────

if st.button("🔮 Predict Price"):
    try:
        processed_df = input_df.copy()

        # 🔥 Encode categorical features
        le_brand = LabelEncoder()
        le_model = LabelEncoder()
        le_condition = LabelEncoder()

        le_brand.fit(df["brand"])
        le_model.fit(df["model"])
        le_condition.fit(["Fair", "Good", "Like New"])

        processed_df["brand"] = le_brand.transform(processed_df["brand"])
        processed_df["model"] = le_model.transform(processed_df["model"])
        processed_df["condition"] = le_condition.transform(processed_df["condition"])

        # 🔮 Predict
        prediction = ml_model.predict(processed_df)[0]
        prediction = max(0, int(prediction))

        st.success(f"💰 Estimated Resale Price: ₹{prediction:,}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
