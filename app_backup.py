import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Crop Advisor")
st.title("Crop Recommendation and Yield Insight")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("Crop_recommendation.csv")

model = load_model()
df = load_data()

st.subheader("Enter soil and weather values")
c1, c2 = st.columns(2)
with c1:
    N = st.number_input("Nitrogen (N)", 0, 140, 90)
    P = st.number_input("Phosphorus (P)", 5, 145, 42)
    K = st.number_input("Potassium (K)", 5, 205, 43)
    ph = st.number_input("Soil pH", 3, 21, 9)
with c2:
    temperature = st.number_input("Temperature (C)", 8.0, 44.0, 25.0)
    humidity = st.number_input("Humidity (%)", 14.0, 100.0, 80.0)
    rainfall = st.number_input("Rainfall (mm)", 20.0, 300.0, 200.0)
    

if st.button("Recommend Crop", type="primary"):
    row = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=FEATURES)
    probs = model.predict_proba(row)[0]
    top3 = pd.Series(probs, index=model.classes_).sort_values(ascending=False).head(3)

    st.success(f"Best crop: {top3.index[0].title()} ({top3.iloc[0] * 100:.1f}% confidence)")
    if top3.iloc[0] < 0.4:
        st.warning("low confidence: these inputs are outside typical ranges for most crops.")
    st.subheader("Top 3 crops")
    st.bar_chart((top3 * 100).rename(" Confidence %"))

    best = top3.index[0]
    st.subheader(f"Ideal conditions for {best.capitalize()}")
    sub = df[df["label"] == best][FEATURES]
    ideal = pd.DataFrame({
        "Ideal min": sub.quantile(0.1).round(1),
        "Ideal max": sub.quantile(0.9).round(1),
        "Your value": row.iloc[0].round(1),
    })
    st.table(ideal)
    st.subheader("Advisory")
    issues = 0
    for f in FEATURES:
        low = ideal.loc[f, "Ideal min"]
        high = ideal.loc[f, "Ideal max"]
        val = ideal.loc[f, "Your value"]
        if val < low:
            st.warning(f"{f} is below the ideal range for {best.title()} ({low} to {high}). Try to increase it.")
            issues += 1
        elif val > high:
            st.warning(f"{f} is above the ideal range for {best.title()} ({low} to {high}). Try to reduce it.")
            issues += 1
    if issues == 0:
        st.success("All values are within the ideal range.")
    st.subheader("What drives the model decision")
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    st.bar_chart(imp)
