import pandas as pd
import joblib
import streamlit as st
import requests


@st.cache_data(ttl=600)
def fetch_weather_by_city(city_name: str):
    city = city_name.strip()
    if not city:
        return None, "Please enter a city or town name."

    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=30,
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results") or []
        if not results:
            return None, f"Could not find location '{city}'."

        place = results[0]
        resolved_name = ", ".join(
            part for part in [place.get("name"), place.get("admin1"), place.get("country")] if part
        )

        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,precipitation",
                "daily": "precipitation_sum",
                "forecast_days": 7,
                "timezone": "auto",
            },
            timeout=10,
        )
        weather_resp.raise_for_status()
        data = weather_resp.json()

        current = data.get("current", {})
        daily_rain = data.get("daily", {}).get("precipitation_sum") or []

        temp_val = float(current.get("temperature_2m", 25.0))
        humidity_val = float(current.get("relative_humidity_2m", 80.0))
        rainfall_val = (
            float(sum(daily_rain))
            if daily_rain
            else float(current.get("precipitation", 0.0))
        )

        return {
            "location": resolved_name,
            "temperature": round(temp_val, 1),
            "humidity": round(humidity_val, 1),
            "rainfall": round(rainfall_val, 1),
        }, None

    except requests.RequestException as exc:
        return None, f"Weather lookup failed: {exc}"


st.session_state.setdefault("temperature", 25.0)
st.session_state.setdefault("humidity", 80.0)
st.session_state.setdefault("rainfall", 200.0)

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
    loc_col, btn_col = st.columns([3, 1])
    with loc_col:
        city_input = st.text_input("City / District", placeholder="e.g., Bengaluru")
    with btn_col:
        st.write("")
        fetch_clicked = st.button("Fetch Weather")

    if fetch_clicked:
        weather_data, err = fetch_weather_by_city(city_input)
        if err:
            st.warning(err)
        else:
            st.session_state["temperature"] = max(8.0, min(44.0, weather_data["temperature"]))
            st.session_state["humidity"] = max(14.0, min(100.0, weather_data["humidity"]))
            st.session_state["rainfall"] = max(20.0, min(300.0, weather_data["rainfall"]))
            st.caption(f"Auto-filled from {weather_data['location']} (7-day rainfall sum used).")

    temperature = st.number_input("Temperature (C)", 8.0, 44.0, key="temperature")
    humidity = st.number_input("Humidity (%)", 14.0, 100.0, key="humidity")
    rainfall = st.number_input("Rainfall (mm)", 20.0, 300.0, key="rainfall")

    soil_type = st.selectbox(
    "Select Soil Type",
    ["Clay", "Loamy", "Sandy", "Black"]
)

season = st.selectbox(
    "Select Cropping Season",
    ["Kharif", "Rabi", "Zaid"]
)

if st.button("Recommend Crop", type="primary"):
    st.write("### Selected Farming Details")
    st.write("Soil Type:", soil_type)
    st.write("Cropping Season:", season)
    for f, v in zip(FEATURES, [N, P, K, temperature, humidity, ph, rainfall]):
        lo, hi = df[f].min(), df[f].max()
        if v < lo or v > hi:
            st.warning(f"{f} = {v} is outside the training range ({lo:.1f} to {hi:.1f}), so the result may be unreliable.")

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
