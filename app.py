"""Streamlit demo. Run: streamlit run app.py  (train the model first)."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data import add_features

MODEL_PATH = Path(__file__).parent / "models" / "best_model.joblib"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")
st.caption("California Housing dataset (block-group level). Prices are in USD.")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, features = bundle["model"], bundle["features"]

st.sidebar.header("Property details")
med_inc = st.sidebar.slider("Median income (x $10k)", 0.5, 15.0, 3.8, 0.1)
house_age = st.sidebar.slider("Median house age (years)", 1, 52, 28)
ave_rooms = st.sidebar.slider("Average rooms", 2.0, 10.0, 5.4, 0.1)
ave_bedrms = st.sidebar.slider("Average bedrooms", 0.8, 3.0, 1.1, 0.05)
population = st.sidebar.slider("Block population", 100, 10000, 1400, 50)
ave_occup = st.sidebar.slider("Average occupants per house", 1.0, 6.0, 3.0, 0.1)
lat = st.sidebar.slider("Latitude", 32.5, 42.0, 34.2, 0.05)
lon = st.sidebar.slider("Longitude", -124.3, -114.3, -118.4, 0.05)

row = pd.DataFrame([{
    "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrms, "Population": population, "AveOccup": ave_occup,
    "Latitude": lat, "Longitude": lon,
}])
X = add_features(row)[features]
price = float(model.predict(X)[0]) * 100_000

st.metric("Estimated median house value", f"${price:,.0f}")
st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}))

with st.expander("Model info"):
    st.write(f"Model: **{bundle['name']}**")
    st.json(bundle["metrics"])
