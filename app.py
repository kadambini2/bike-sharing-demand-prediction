import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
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
def train_model(df):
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

    X = df[feature_cols]
    y = df["Rented Bike Count"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
    }

    return model, metrics, feature_cols


# Load data and train model
df = load_and_preprocess_data()
model, metrics, feature_cols = train_model(df)

# --- APP UI ---
st.title("🚲 Bike Sharing Demand Prediction")
st.markdown(
    "Predict the expected number of rented bikes based on environmental and temporal conditions."
)

st.markdown("---")

# Layout: 2 Columns (Sidebar Inputs + Main Display)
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
    solar_rad = st.slider(
        "Solar Radiation (MJ/m2)", 0.0, 4.0, 0.5, step=0.1
    )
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
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    )

    # Encode user selection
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

    input_data = pd.DataFrame(
        [[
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
        ]],
        columns=feature_cols,
    )

with col_right:
    # Prediction Section
    st.header("🎯 Demand Prediction Results")

    prediction = model.predict(input_data)[0]
    prediction = max(0, int(np.round(prediction)))

    st.metric(label="Predicted Rented Bike Count", value=f"{prediction:,} Bikes")

    st.markdown("---")

    # Model Evaluation Metrics Display
    st.subheader("📊 Model Performance Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", f"{metrics['r2']:.2%}")
    m2.metric("Mean Abs Error (MAE)", f"{metrics['mae']:.2f}")
    m3.metric("Root Mean Sq Error (RMSE)", f"{metrics['rmse']:.2f}")

    st.markdown("---")

    # Visual Insights
    st.subheader("📈 Hourly Demand Trend in Dataset")
    hourly_avg = (
        df.groupby("Hour")["Rented Bike Count"].mean().reset_index()
    )
    fig = px.line(
        hourly_avg,
        x="Hour",
        y="Rented Bike Count",
        title="Average Bike Demand by Hour of Day",
        markers=True,
    )
    st.plotly_chart(fig, use_container_width=True)
