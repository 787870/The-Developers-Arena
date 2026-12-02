from pathlib import Path
import logging
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

API_URL = "http://127.0.0.1:8000/api/v1/predict"
DATA_PATH = Path("data/house_prices.csv")

st.set_page_config(
    page_title="Real Estate Price Prediction & Analytics",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data
def load_market_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load real estate dataset for market analytics."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def format_inr(amount: float) -> str:
    """Format INR value cleanly in Lakhs/Crores style."""
    if amount >= 10_000_000:
        return f"₹{amount / 10_000_000:.2f} Cr"
    if amount >= 100_000:
        return f"₹{amount / 100_000:.2f} L"
    return f"₹{amount:,.2f}"


st.title("🏠 Real Estate Price Prediction System")
st.caption("Production ML Valuation API + Market Analytics Dashboard (INR)")

tab_predict, tab_analytics = st.tabs(["💰 Price Estimator", "📊 Market Analytics"])

with tab_predict:
    col_form, col_result = st.columns([1, 1.2], gap="large")

    with col_form:
        st.subheader("Property Specifications")
        area = st.number_input("Area (sq. ft.)", min_value=200.0, max_value=15000.0, value=2400.0, step=50.0)
        bedrooms = st.slider("Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.slider("Bathrooms", min_value=1, max_value=10, value=2)
        age = st.slider("Property Age (years)", min_value=0, max_value=100, value=8)
        location = st.selectbox("Location", options=["City Center", "Suburb", "Rural"])
        property_type = st.selectbox("Property Type", options=["Apartment", "House", "Villa"])
        predict_clicked = st.button("Predict Property Price", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Valuation Output")
        if predict_clicked:
            payload = {
                "area": float(area),
                "bedrooms": int(bedrooms),
                "bathrooms": int(bathrooms),
                "age": int(age),
                "location": location,
                "property_type": property_type,
            }
            try:
                resp = requests.post(API_URL, json=payload, timeout=10)
                resp.raise_for_status()
                data = resp.json()

                pred_val = float(data["predicted_price"])
                low_val = float(data["confidence_interval"]["lower_bound"])
                high_val = float(data["confidence_interval"]["upper_bound"])

                st.metric("Estimated Market Price", format_inr(pred_val))
                st.write(f"**Exact Value:** ₹{pred_val:,.2f}")
                st.write(f"**Estimated Range (±8%):** {format_inr(low_val)} – {format_inr(high_val)}")
                st.caption(f"Prediction ID: `{data['prediction_id']}` | Model v{data['model_version']}")
            except requests.RequestException as exc:
                logger.error("API call failed: %s", exc)
                st.error("Could not reach FastAPI backend at `http://127.0.0.1:8000`. Start `uvicorn backend.main:app --port 8000` first.")

with tab_analytics:
    df = load_market_data()
    if df.empty:
        st.warning("Dataset `data/house_prices.csv` not found.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Listings", f"{len(df):,}")
        m2.metric("Median Price", format_inr(float(df["Price"].median())))
        m3.metric("Average Area", f"{df['Area'].mean():,.0f} sq. ft.")

        c1, c2 = st.columns(2)
        with c1:
            fig_loc = px.box(
                df,
                x="Location",
                y="Price",
                color="Property_Type",
                title="Price Distribution by Location & Property Type",
            )
            st.plotly_chart(fig_loc, use_container_width=True)

        with c2:
            fig_area = px.scatter(
                df,
                x="Area",
                y="Price",
                color="Location",
                hover_data=["Property_ID", "Property_Type", "Bedrooms", "Age"],
                title="Area vs. Price by Location",
            )
            st.plotly_chart(fig_area, use_container_width=True)