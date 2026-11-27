"""Streamlit interface for the trained used-car price model."""
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "car_price_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
DATA_PATH = ROOT / "data" / "car_details.csv"

st.set_page_config(page_title="AutoValue | Used Car Price Prediction", page_icon="🚘", layout="wide")
st.markdown("""
<style>
.stApp{background:#0c1213;color:#eaf0e9}.block-container{max-width:1240px;padding-top:2rem}
[data-testid="stMetric"]{background:#141d1d;border:1px solid #293534;padding:16px;border-radius:12px}
[data-testid="stMetricLabel"]{color:#a2b2aa}.hero{padding:25px 28px;background:linear-gradient(120deg,#18251d,#14201f);border:1px solid #293a31;border-radius:16px;margin-bottom:20px}
.eyebrow{color:#b6f36b;font-size:11px;letter-spacing:2px;font-weight:700}.hero h1{font-size:35px;margin:8px 0}.hero p{color:#a5b2aa;margin-bottom:0}
.stButton>button{background:#b6f36b;color:#17200f;border:0;font-weight:700;border-radius:8px}.stButton>button:hover{background:#cbff8b;color:#17200f}
div[data-testid="stTabs"] button{color:#bdc8c0}
</style>
<div class="hero"><div class="eyebrow">USED CAR INTELLIGENCE · INDIA</div><h1>Find a fair value for your next car.</h1><p>A simple machine learning project trained on real CarDekho listings.</p></div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.warning("The trained model is not available yet. Run `python src/train.py` from the project folder, then refresh this page.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()
metadata = json.loads(METRICS_PATH.read_text())
df = pd.read_csv(DATA_PATH)
tokens = df["name"].fillna("Unknown").astype(str).str.split()
df["brand"] = tokens.str[0].fillna("Unknown").str.title()
df["model_family"] = tokens.str[:2].str.join(" ").str.title()
for source, target in [("mileage", "mileage_num"), ("engine", "engine_cc_num"), ("max_power", "max_power_bhp_num")]:
    df[target] = pd.to_numeric(df[source].astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Listings used", f"{metadata['rows_used']:,}")
c2.metric("Best model", metadata["best_model"])
c3.metric("Test MAE", f"₹{metadata['metrics']['mae']/100000:.2f} lakh")
c4.metric("Test R²", f"{metadata['metrics']['r2']:.3f}")

tab_predict, tab_explore, tab_about = st.tabs(["Price estimator", "Explore the data", "How it works"])
with tab_predict:
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.subheader("Enter car details")
        brands = sorted(df["brand"].dropna().unique())
        brand = st.selectbox("Brand", brands, index=brands.index("Maruti") if "Maruti" in brands else 0)
        brand_models = sorted(df.loc[df.brand == brand, "model_family"].dropna().unique())
        model_family = st.selectbox("Model family", brand_models)
        year = st.slider("Year of manufacture", int(df.year.min()), int(df.year.max()), min(2017, int(df.year.max())))
        km_driven = st.number_input("Kilometres driven", min_value=0, max_value=1_000_000, value=45_000, step=5_000)
        spec1, spec2 = st.columns(2)
        mileage = spec1.number_input("Mileage (km/l or km/kg)", min_value=0.0, max_value=100.0, value=18.0, step=0.5)
        engine_cc = spec2.number_input("Engine (CC)", min_value=0.0, max_value=10_000.0, value=1200.0, step=100.0)
        spec3, spec4 = st.columns(2)
        max_power_bhp = spec3.number_input("Max power (bhp)", min_value=0.0, max_value=2_000.0, value=80.0, step=5.0)
        seats = spec4.selectbox("Seats", [4, 5, 6, 7, 8, 9, 10], index=1)
        fuel = st.selectbox("Fuel", sorted(df.fuel.dropna().unique()))
        seller_type = st.selectbox("Seller type", sorted(df.seller_type.dropna().unique()))
        transmission = st.selectbox("Transmission", sorted(df.transmission.dropna().unique()))
        owners = sorted(df.owner.dropna().unique())
        owner = st.selectbox("Ownership history", owners, index=owners.index("First Owner") if "First Owner" in owners else 0)
        predict = st.button("Estimate price", use_container_width=True)
    with right:
        st.subheader("Your estimate")
        if predict:
            row = pd.DataFrame([{"brand": brand, "model": model_family, "year": year, "km_driven": km_driven,
                                 "mileage": mileage, "engine_cc": engine_cc,
                                 "max_power_bhp": max_power_bhp, "seats": seats,
                                 "fuel": fuel.title(), "seller_type": seller_type.title(),
                                 "transmission": transmission.title(), "owner": owner.title()}])
            price = float(model.predict(row)[0])
            st.markdown(f"<div class='hero'><div class='eyebrow'>PREDICTED SELLING PRICE</div><h1>₹{price:,.0f}</h1><p>Approximately ₹{price/100000:.2f} lakh</p></div>", unsafe_allow_html=True)
            st.caption("This is a model estimate from historical listings, not an appraisal. Vehicle condition and local demand can change the real selling price.")
        else:
            st.info("Choose the vehicle details, then click **Estimate price** to see the model prediction.")
        st.markdown("#### Model performance on held-out test data")
        st.write(f"**Mean absolute error:** ₹{metadata['metrics']['mae']:,.0f} (typical size of the model's error)")
        st.write(f"**R² score:** {metadata['metrics']['r2']:.3f} (closer to 1 means predictions explain more price variation)")

with tab_explore:
    st.subheader("A look at the training listings")
    chart1, chart2 = st.columns(2)
    with chart1:
        price_df = df.copy()
        price_df["Price (₹ lakh)"] = price_df.selling_price / 100000
        st.bar_chart(price_df.groupby("fuel")["Price (₹ lakh)"].median().sort_values(), height=320)
        st.caption("Median listed selling price by fuel type")
    with chart2:
        year_df = df.copy()
        year_df["Price (₹ lakh)"] = year_df.selling_price / 100000
        st.line_chart(year_df.groupby("year")["Price (₹ lakh)"].median(), height=320)
        st.caption("Median listed selling price by model year")
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)

with tab_about:
    st.subheader("Project workflow")
    st.markdown("""
1. **Load the data** — 8,128 CarDekho listings with vehicle details and selling price.
2. **Clean** — remove missing/invalid target values, impossible year or mileage, duplicates, and extreme prices.
3. **Prepare features** — extract brand from the listing name, impute missing categories/numbers, and one-hot encode categories.
4. **Train and compare** — Linear Regression, Random Forest, Extra Trees, and Gradient Boosting use the same 80/20 train/test split.
5. **Evaluate** — compare MAE, RMSE, and R²; select the model with the lowest test MAE.
6. **Predict** — this page loads the saved scikit-learn pipeline and predicts in Indian rupees.

**Limitations:** this dataset is a historical snapshot; listing price is not necessarily final transaction price. The model does not know vehicle condition, location, or service history. Use it for coursework and learning, not as a final buying or selling quote.
""")
    chart_path = ROOT / "reports" / "training_results.png"
    if chart_path.exists():
        st.image(str(chart_path), caption="Training report generated by src/train.py", use_container_width=True)

st.caption("AutoValue · Introductory machine learning project · Dataset source: CarDekho Car details v3")
