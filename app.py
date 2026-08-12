import numpy as np
import pandas as pd
import streamlit as st

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Bike Sharing Demand Prediction",
    page_icon="🚲",
    layout="wide",
)


@st.cache_data
def load_and_preprocess_data():
    # Load dataset
    df = pd.read_csv("1776241192-P4-Bike Sharing Demand Prediction (1).csv")

    # Parse date and extract temporal features
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    # Encode categorical features
    season_map = {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3}
    holiday_map = {"No Holiday": 0, "Holiday": 1}
    func_day_map = {"No": 0, "Yes": 1}

    df["Seasons_Encoded"] = df["Seasons"].map(season_map)
    df["Holiday_Encoded"] = df["Holiday"].map(holiday_map)
    df["Functioning_Day_Encoded"] = df["Functioning Day"].map(func_day_map)

    return df


@st.cache_resource
def train_linear_regression(df):
    feature_cols = [
        "Hour",
        "Temperature(°C)",
        "Humidity(%)",
        "Wind speed (m/s)",
        "Visibility (10m)",
        "Dew point temperature(°C)",
        "Solar Radiation (MJ/m2)",
        "Rainfall(mm)",
        "Snowfall (cm)",
        "Seasons_Encoded",
        "Holiday_Encoded",
        "Functioning_Day_Encoded",
        "Month",
        "DayOfWeek",
    ]

    # Matrix operations for Linear Regression using NumPy
    X = df[feature_cols].values
    y = df["Rented Bike Count"].values

    # Add bias column (intercept)
    X_bias = np.c_[np.ones(X.shape[0]), X]

    # Ordinary Least Squares: theta = (X^T * X)^(-1) * X^T * y
    weights = np.linalg.pinv(X_bias.T @ X_bias) @ X_bias.T @ y

    # Compute Predictions & Metrics
    y_pred = X_bias @ weights
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r2 = 1 - (ss_res / ss_tot)
    mae = np.mean(np.abs(y - y_pred))
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))

    metrics = {"r2": r2, "mae": mae, "rmse": rmse}

    return weights, metrics, feature_cols


# Load data and train model
df = load_and_preprocess_data()
weights, metrics, feature_cols = train_linear_regression(df)

# --- APP UI ---
st.title("🚲 Bike Sharing Demand Prediction")
st.markdown(
    "Predict the expected number of rented bikes based on environmental and temporal conditions."
)

st.markdown("---")

# Layout: 2 Columns
col_left, col_right = st.columns([1, 2])

with col_left:
    st.header("⚙️ Input Parameters")

    hour = st.slider("Hour of Day (0 - 23)", 0, 23, 12)
    temp = st.slider("Temperature (°C)", -20.0, 40.0, 15.0, step=0.5)
    humidity = st.slider("Humidity (%)", 0, 100, 50)
    wind_speed = st.slider("Wind Speed (m/s)", 0.0, 10.0, 2.0, step=0.1)
    visibility = st.slider("Visibility (10m)", 0, 2000, 1500, step=50)
    dew_point = st.slider(
        "Dew Point Temperature (°C)", -30.0, 30.0, 5.0, step=0.5
    )
    solar_rad = st.slider("Solar Radiation (MJ/m2)", 0.0, 4.0, 0.5, step=0.1)
    rainfall = st.slider("Rainfall (mm)", 0.0, 35.0, 0.0, step=0.1)
    snowfall = st.slider("Snowfall (cm)", 0.0, 10.0, 0.0, step=0.1)

    season = st.selectbox(
        "Season", ["Winter", "Spring", "Summer", "Autumn"], index=1
    )
    holiday = st.selectbox("Holiday Status", ["No Holiday", "Holiday"])
    func_day = st.selectbox("Functioning Day", ["Yes", "No"], index=0)
    month = st.selectbox("Month", list(range(1, 13)), index=5)
    day_of_week = st.selectbox(
        "Day of Week",
        [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ],
    )

    season_map = {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3}
    days_map = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6,
    }

    input_vector = np.array([
        1.0,  # Bias
        hour,
        temp,
        humidity,
        wind_speed,
        visibility,
        dew_point,
        solar_rad,
        rainfall,
        snowfall,
        season_map[season],
        1 if holiday == "Holiday" else 0,
        1 if func_day == "Yes" else 0,
        month,
        days_map[day_of_week],
    ])

with col_right:
    # Prediction Section
    st.header("🎯 Demand Prediction Results")

    prediction = np.dot(input_vector, weights)
    prediction = max(0, int(np.round(prediction)))

    st.metric(
        label="Predicted Rented Bike Count", value=f"{prediction:,} Bikes"
    )

    st.markdown("---")

    # Metrics
    st.subheader("📊 Model Performance Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", f"{metrics['r2']:.2%}")
    m2.metric("Mean Abs Error (MAE)", f"{metrics['mae']:.2f}")
    m3.metric("Root Mean Sq Error (RMSE)", f"{metrics['rmse']:.2f}")

    st.markdown("---")

    # Native Line Chart
    st.subheader("📈 Hourly Demand Trend in Dataset")
    hourly_avg = (
        df.groupby("Hour")["Rented Bike Count"]
        .mean()
        .rename("Average Bike Count")
    )
    st.line_chart(hourly_avg)
