import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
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

# 🔹 Train the model from the dataset (same steps as the notebook)
@st.cache_resource
def train_model():
    data = load_data().drop_duplicates().copy()
    for col in ["brand", "model", "condition"]:
        data[col] = LabelEncoder().fit_transform(data[col])
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(data.drop(columns="resale_price"), data["resale_price"])
    return model

ml_model = train_model()

# 🔹 App Title
st.title("📱 Phone Resale Price Predictor")
st.write("Enter phone details below to estimate the resale value.")

# ───────────────────────────────
# 🔹 USER INPUTS
# ───────────────────────────────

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

# ───────────────────────────────
# 🔮 PREDICTION
# ───────────────────────────────

if st.button("🔮 Predict Price"):
    try:
        processed_df = input_df.copy()

        # Encode categorical features
        le_brand = LabelEncoder()
        le_model = LabelEncoder()
        le_condition = LabelEncoder()

        le_brand.fit(df["brand"])
        le_model.fit(df["model"])
        le_condition.fit(["Fair", "Good", "Like New"])

        processed_df["brand"] = le_brand.transform(processed_df["brand"])
        processed_df["model"] = le_model.transform(processed_df["model"])
        processed_df["condition"] = le_condition.transform(processed_df["condition"])

        # Prediction
        prediction = ml_model.predict(processed_df)[0]
        prediction = max(0, int(prediction))

        st.success(f"💰 Estimated Resale Price: ₹{prediction:,}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
