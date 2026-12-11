"""Air Quality Forecaster
Real-time PM2.5 forecasting for any city using free Open-Meteo data + scikit-learn.
No API keys required.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Air Quality Forecaster", page_icon="🌫️", layout="wide")

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure", "precipitation"]
# US EPA PM2.5 breakpoints: (upper bound, category, color, advice)
AQI_LEVELS = [
    (9.0, "Good", "#2ecc71", "Air is clean. Enjoy outdoor activities."),
    (35.4, "Moderate", "#f1c40f", "Unusually sensitive people should reduce prolonged outdoor exertion."),
    (55.4, "Unhealthy for sensitive groups", "#e67e22", "Children, elderly and people with asthma/heart disease should limit outdoor activity."),
    (125.4, "Unhealthy", "#e74c3c", "Everyone should reduce outdoor exertion. Consider an N95 mask outdoors."),
    (225.4, "Very unhealthy", "#8e44ad", "Avoid outdoor activity. Keep windows closed, use an air purifier."),
    (float("inf"), "Hazardous", "#7f1d1d", "Stay indoors. Wear an N95 mask if you must go out."),
]


def level(pm25: float):
    for upper, name, color, advice in AQI_LEVELS:
        if pm25 <= upper:
            return name, color, advice


@st.cache_data(ttl=3600, show_spinner=False)
def geocode(name: str):
    r = requests.get(GEO_URL, params={"name": name, "count": 5}, timeout=20)
    r.raise_for_status()
    return r.json().get("results", [])


@st.cache_data(ttl=1800, show_spinner=False)
def load_data(lat: float, lon: float, history_days: int):
    """Hourly PM2.5 history + weather (history and forecast) merged on time."""
    aq = requests.get(
        AQ_URL,
        params={"latitude": lat, "longitude": lon, "hourly": "pm2_5", "past_days": history_days,
                "forecast_days": 1, "timezone": "auto"},
        timeout=30,
    )
    aq.raise_for_status()
    wx = requests.get(
        WX_URL,
        params={"latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_VARS),
                "past_days": history_days, "forecast_days": 4, "timezone": "auto"},
        timeout=30,
    )
    wx.raise_for_status()
    a = pd.DataFrame(aq.json()["hourly"])
    w = pd.DataFrame(wx.json()["hourly"])
    a["time"] = pd.to_datetime(a["time"])
    w["time"] = pd.to_datetime(w["time"])
    df = w.merge(a, on="time", how="left").set_index("time").sort_index()
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features for predicting PM2.5(t) using only information available at t-1 plus weather at t."""
    f = pd.DataFrame(index=df.index)
    for lag in (1, 2, 3, 6, 12, 24):
        f[f"pm_lag{lag}"] = df["pm2_5"].shift(lag)
    f["pm_roll6"] = df["pm2_5"].shift(1).rolling(6).mean()
    f["pm_roll24"] = df["pm2_5"].shift(1).rolling(24).mean()
    f["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    f["dow"] = df.index.day_of_week
    for c in WEATHER_VARS:
        f[c] = df[c]
    return f


@st.cache_data(ttl=1800, show_spinner=False)
def train_and_forecast(df: pd.DataFrame, horizon: int):
    obs = df.dropna(subset=["pm2_5"])
    last_obs_time = obs.index[-1]
    hist = df.loc[:last_obs_time].copy()

    feats = make_features(hist)
    data = feats.join(hist["pm2_5"]).dropna()
    X, y = data.drop(columns="pm2_5"), data["pm2_5"]

    # Time-based validation: last 20% of data is held out
    split = int(len(X) * 0.8)
    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_depth=5, random_state=42)
    model.fit(X.iloc[:split], y.iloc[:split])
    pred_val = model.predict(X.iloc[split:])
    y_val = y.iloc[split:]
    mae_model = mean_absolute_error(y_val, pred_val)
    mae_persist = mean_absolute_error(y_val, X.iloc[split:]["pm_lag1"])  # "same as 1h ago" baseline
    metrics = {"mae_model": mae_model, "mae_persist": mae_persist, "n_train": split, "n_val": len(X) - split}

    # Refit on everything, then forecast recursively using forecasted weather
    model.fit(X, y)
    future_idx = pd.date_range(last_obs_time + pd.Timedelta(hours=1), periods=horizon, freq="h")
    future_idx = future_idx.intersection(df.index)  # weather forecast must exist
    work = df.loc[:last_obs_time, ["pm2_5"] + WEATHER_VARS].copy()
    preds = []
    for t in future_idx:
        work.loc[t, WEATHER_VARS] = df.loc[t, WEATHER_VARS]
        work.loc[t, "pm2_5"] = np.nan
        row = make_features(work.tail(30)).loc[[t], X.columns]
        p = max(float(model.predict(row)[0]), 0.0)
        work.loc[t, "pm2_5"] = p
        preds.append(p)
    forecast = pd.Series(preds, index=future_idx, name="forecast")

    # Which inputs matter most (permutation-free, quick proxy via correlation with target)
    corr = X.corrwith(y).abs().sort_values(ascending=False).head(8)
    return forecast, metrics, corr, hist["pm2_5"], pd.Series(pred_val, index=y_val.index)


# ----------------------------- UI -----------------------------
st.title("🌫️ Air Quality Forecaster")
st.caption(
    "Air pollution causes ~7 million premature deaths a year (WHO). This app trains a machine-learning model "
    "on live data for any city and forecasts PM2.5 so you can plan around dirty-air hours."
)

with st.sidebar:
    st.header("Settings")
    query = st.text_input("City", value="Delhi")
    horizon = st.slider("Forecast horizon (hours)", 12, 72, 48, step=12)
    history_days = st.slider("Training history (days)", 14, 90, 60)
    st.markdown("---")
    st.caption("Data: Open-Meteo (free, no key). Model: Gradient Boosting (scikit-learn).")

try:
    places = geocode(query)
except Exception as e:
    st.error(f"Could not reach the geocoding service: {e}")
    st.stop()

if not places:
    st.warning("City not found. Try another spelling.")
    st.stop()

labels = [f"{p['name']}, {p.get('admin1', '')}, {p.get('country', '')}" for p in places]
choice = st.sidebar.selectbox("Match", range(len(places)), format_func=lambda i: labels[i])
place = places[choice]

try:
    with st.spinner("Fetching data and training model..."):
        df = load_data(place["latitude"], place["longitude"], history_days)
        if df["pm2_5"].notna().sum() < 24 * 7:
            st.warning("Not enough PM2.5 data for this location. Try a larger nearby city.")
            st.stop()
        forecast, metrics, corr, hist_pm, val_pred = train_and_forecast(df, horizon)
except requests.RequestException as e:
    st.error(f"Data service error: {e}")
    st.stop()

current = float(hist_pm.dropna().iloc[-1])
name, color, advice = level(current)
peak_t = forecast.idxmax()
best_t = forecast.idxmin()

st.subheader(f"{labels[choice]}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Current PM2.5", f"{current:.1f} µg/m³")
c2.metric("Peak forecast", f"{forecast.max():.1f} µg/m³", peak_t.strftime("%a %H:%M"), delta_color="off")
c3.metric("Cleanest hour", f"{forecast.min():.1f} µg/m³", best_t.strftime("%a %H:%M"), delta_color="off")
c4.metric("Avg next 24h", f"{forecast.head(24).mean():.1f} µg/m³")

st.markdown(
    f"<div style='padding:14px;border-radius:8px;background:{color};color:white'>"
    f"<b>Now: {name}</b> — {advice}</div>",
    unsafe_allow_html=True,
)

# Chart
fig = go.Figure()
recent = hist_pm.dropna().tail(24 * 5)
fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name="Observed", line=dict(color="#34495e")))
fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, name="ML forecast",
                         line=dict(color="#e74c3c", dash="dash")))
for lo, hi, c in [(0, 9, "#2ecc71"), (9, 35.4, "#f1c40f"), (35.4, 55.4, "#e67e22"), (55.4, 125.4, "#e74c3c")]:
    fig.add_hrect(y0=lo, y1=hi, fillcolor=c, opacity=0.07, line_width=0)
fig.update_layout(height=430, yaxis_title="PM2.5 (µg/m³)", margin=dict(l=10, r=10, t=10, b=10),
                  legend=dict(orientation="h"))
st.plotly_chart(fig, width="stretch")

# Plan your day
st.subheader("Best time to go outside")
day = forecast.to_frame()
day["Level"] = day["forecast"].map(lambda v: level(v)[0])
good = day.nsmallest(5, "forecast").sort_index()
st.write("Five cleanest forecast hours: " + ", ".join(f"**{t.strftime('%a %H:%M')}** ({v:.0f})" for t, v in good["forecast"].items()))

# Model quality
with st.expander("How good is the model? (honest evaluation)"):
    m = metrics
    improvement = (1 - m["mae_model"] / m["mae_persist"]) * 100
    st.write(
        f"Trained on {m['n_train']} hourly samples and tested on the most recent {m['n_val']} hours it never saw."
    )
    a, b = st.columns(2)
    a.metric("Model error (MAE, 1-step)", f"{m['mae_model']:.2f} µg/m³")
    b.metric("Baseline error ('same as last hour')", f"{m['mae_persist']:.2f} µg/m³",
             f"{improvement:+.1f}% vs model", delta_color="off")
    st.caption("Multi-hour forecasts are recursive, so uncertainty grows with horizon. "
               "Use as guidance, not as a medical or safety guarantee.")
    st.write("Strongest signals in the data (|correlation| with PM2.5):")
    st.bar_chart(corr)

with st.expander("Download forecast"):
    st.dataframe(day.round(1))
    st.download_button("CSV", day.round(2).to_csv().encode(), "pm25_forecast.csv", "text/csv")
