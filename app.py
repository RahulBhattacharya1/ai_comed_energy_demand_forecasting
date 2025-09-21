# app.py - Streamlit app for COMED demand forecasting
import os
import io
import math
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from datetime import timedelta

st.set_page_config(page_title="COMED Demand Forecaster", layout="wide")

@st.cache_data
def load_artifacts(path="models/comed_forecaster.joblib"):
    artifacts = joblib.load(path)
    return artifacts

def build_features(dt_index, history_series):
    df_f = pd.DataFrame({"Datetime": dt_index})
    df_f['hour'] = df_f['Datetime'].dt.hour
    df_f['dow'] = df_f['Datetime'].dt.dayofweek
    df_f['month'] = df_f['Datetime'].dt.month
    df_f['is_weekend'] = (df_f['dow'] >= 5).astype(int)
    try:
        import holidays as pyholidays
        us_holidays = pyholidays.US()
        df_f['is_holiday'] = df_f['Datetime'].dt.date.astype('datetime64').isin(us_holidays).astype(int)
    except Exception:
        df_f['is_holiday'] = 0

    df_f['lag_1'] = np.nan
    df_f['lag_24'] = np.nan
    df_f['lag_168'] = np.nan
    df_f['roll_mean_24'] = np.nan
    df_f['roll_mean_168'] = np.nan
    return df_f

def recursive_forecast(artifacts, horizon_hours=24):
    model = artifacts["model"]
    feature_cols = artifacts["feature_cols"]
    last_ts = artifacts["last_timestamp"]
    tail_context = artifacts["tail_context"].copy()  # Datetime, COMED_MW

    tail_context['Datetime'] = pd.to_datetime(tail_context['Datetime'])
    tail_context = tail_context.sort_values('Datetime').reset_index(drop=True)

    start = last_ts + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start, periods=horizon_hours, freq='H')

    hist = tail_context.set_index('Datetime')['COMED_MW'].copy()
    feats = build_features(future_index, hist)

    preds = []
    for t in range(horizon_hours):
        current_time = future_index[t]
        lag_1 = hist.iloc[-1] if len(hist) >= 1 else np.nan
        lag_24 = hist.iloc[-24] if len(hist) >= 24 else lag_1
        lag_168 = hist.iloc[-168] if len(hist) >= 168 else lag_24

        roll_mean_24 = hist.iloc[-24:].mean() if len(hist) >= 1 else lag_1
        roll_mean_168 = hist.iloc[-168:].mean() if len(hist) >= 1 else roll_mean_24

        feats.loc[feats['Datetime'] == current_time, 'lag_1'] = lag_1
        feats.loc[feats['Datetime'] == current_time, 'lag_24'] = lag_24
        feats.loc[feats['Datetime'] == current_time, 'lag_168'] = lag_168
        feats.loc[feats['Datetime'] == current_time, 'roll_mean_24'] = roll_mean_24
        feats.loc[feats['Datetime'] == current_time, 'roll_mean_168'] = roll_mean_168

        x = feats.loc[feats['Datetime'] == current_time, feature_cols].values
        yhat = model.predict(x)[0]
        preds.append(yhat)
        hist.loc[current_time] = yhat

    forecast_df = pd.DataFrame({"Datetime": future_index, "Forecast_MW": preds})
    return forecast_df

def load_history(csv_path="COMED_hourly.csv", lookback_days=30):
    df = pd.read_csv(csv_path)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df = df.sort_values('Datetime')
    if lookback_days is not None:
        cutoff = df['Datetime'].max() - pd.Timedelta(days=lookback_days)
        df = df[df['Datetime'] >= cutoff].copy()
    return df[['Datetime','COMED_MW']]

st.title("COMED Hourly Demand Forecast")
st.markdown("Forecast future electricity demand using a compact gradient boosting model trained on historical COMED hourly data.")

col1, col2 = st.columns([1,2])
with col1:
    horizon = st.selectbox("Forecast horizon (hours)", [24, 48, 72, 168], index=0)
    lookback = st.selectbox("History shown (days)", [7, 14, 30, 90], index=2)
    run_btn = st.button("Run Forecast")

with col2:
    st.info("Upload your latest COMED_hourly.csv if you want the recent history plotted. Otherwise the app will just plot the last 30 days bundled with the repo if present.")

uploaded = st.file_uploader("Upload COMED_hourly.csv (optional)", type=["csv"])
if uploaded is not None:
    tmp_path = "uploaded_COMED_hourly.csv"
    with open(tmp_path, "wb") as f:
        f.write(uploaded.read())
    history_path = tmp_path
else:
    history_path = "COMED_hourly.csv" if os.path.exists("COMED_hourly.csv") else None

artifacts = load_artifacts()

if run_btn:
    fcst = recursive_forecast(artifacts, horizon_hours=int(horizon))

    if history_path:
        hist = load_history(history_path, lookback_days=int(lookback))
    else:
        hist = pd.DataFrame(columns=["Datetime","COMED_MW"])

    fig, ax = plt.subplots(figsize=(10,4))
    if not hist.empty:
        ax.plot(hist['Datetime'], hist['COMED_MW'], label="History")
    ax.plot(fcst['Datetime'], fcst['Forecast_MW'], label="Forecast")
    ax.set_title("COMED MW - History and Forecast")
    ax.set_xlabel("Datetime")
    ax.set_ylabel("MW")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Forecast Table")
    st.dataframe(fcst)

    csv = fcst.to_csv(index=False).encode('utf-8')
    st.download_button("Download forecast as CSV", data=csv, file_name="forecast.csv", mime="text/csv")
else:
    st.write("Select settings and click Run Forecast.")
