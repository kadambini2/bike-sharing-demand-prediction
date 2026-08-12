import numpy as np
import pandas as pd
import streamlit as st

# 1. Page Config
st.set_page_config(
    page_title="Bike Demand AI Predictor",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Custom CSS Injection
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    
    .hero-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        color: white;
        box-shadow: 0 12px 20px -5px rgba(2, 132, 199, 0.4);
        margin-bottom: 24px;
    }
    .prediction-number {
        font-size: 52px;
        font-weight: 800;
        letter-spacing: -1px;
        margin: 10px 0;
    }
    
    .metric-box {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    
    section[data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    </style>
""",
    unsafe_allow_html=True,
)


# 3. Data Loading & Preprocessing
@st.cache_data
def load_and_preprocess_data():
    df = pd.read_csv("1776241192-P4-Bike Sharing Demand Prediction (1).csv")
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    season_map = {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3}
    holiday_map = {"No Holiday": 0, "Holiday": 1}
    func_day_map = {"No": 0, "Yes": 1}

    df["Seasons_Encoded"] = df["Seasons"].map(season_map)
    df["Holiday_Encoded"] = df["Holiday"].map(holiday_map)
    df["Functioning_Day_Encoded"] = df["Functioning Day"].map(func_day_map)
    return df


# 4. Pure Python / NumPy Model Training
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

    X = df[feature_cols].values
    y = df["Rented Bike Count"].values
    X_bias = np.c_[np.ones(X.shape[0]), X]

    weights = np.linalg.pinv(X_bias.T @ X_bias) @ X_bias.T @ y

    y_pred = X_bias @ weights
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r2 = 1 - (ss_res / ss_tot)
    mae = np.mean(np.abs(y - y_pred))
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))

    return weights, {"r2": r2, "mae": mae, "rmse": rmse}, feature_cols


# Load Data and Train Model
df = load_and_preprocess_data()
weights, metrics, feature_cols = train_model(df)

# --- SIDEBAR NAVIGATION PANEL ---
st.sidebar.title("🧭 Navigation")
nav_choice = st.sidebar.radio(
    "Go to",
    ["🔮 Real-Time Prediction", "📊 Historical Analytics", "📍 Station Map"],
)

st.sidebar.markdown("---")

# --- HERO HEADER ---
st.markdown(
    """
    <div class="hero-card">
        <h1 style="margin:0; font-size: 32px; font-weight:700;">🚲 Intelligent Bike Demand AI</h1>
        <p style="color:#94a3b8; margin-top:8px; font-size:16px;">
            Demand forecasting and fleet rebalancing dashboard driven by environmental analytics.
        </p>
    </div>
""",
    unsafe_allow_html=True,
)

# --- PAGE 1: REAL-TIME PREDICTION ---
if nav_choice == "🔮 Real-Time Prediction":
    st.sidebar.title("🎛️ Parameters")

    with st.sidebar.expander("⏰ Temporal & Calendar Factors", expanded=True):
        hour = st.slider("Hour of Day", 0, 23, 12)
        month = st.selectbox("Month", list(range(1, 13)), index=5)
        season = st.selectbox(
            "Season", ["Winter", "Spring", "Summer", "Autumn"], index=1
        )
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
        holiday = st.selectbox("Holiday Status", ["No Holiday", "Holiday"])
        func_day = st.selectbox("Functioning Day", ["Yes", "No"], index=0)

    with st.sidebar.expander("🌤️ Weather Parameters", expanded=True):
        temp = st.slider("Temperature (°C)", -20.0, 40.0, 18.0, step=0.5)
        humidity = st.slider("Humidity (%)", 0, 100, 45)
        wind_speed = st.slider("Wind Speed (m/s)", 0.0, 10.0, 1.5, step=0.1)
        visibility = st.slider("Visibility (10m)", 0, 2000, 1800, step=50)
        dew_point = st.slider("Dew Point (°C)", -30.0, 30.0, 5.0, step=0.5)
        solar_rad = st.slider(
            "Solar Radiation (MJ/m2)", 0.0, 4.0, 1.2, step=0.1
        )
        rainfall = st.slider("Rainfall (mm)", 0.0, 35.0, 0.0, step=0.1)
        snowfall = st.slider("Snowfall (cm)", 0.0, 10.0, 0.0, step=0.1)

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
        1.0,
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

    prediction = max(0, int(np.round(np.dot(input_vector, weights))))

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(
            f"""
            <div class="prediction-card">
                <span style="font-size: 14px; text-transform: uppercase; letter-spacing: 1px; opacity: 0.9;">Predicted Demand</span>
                <div class="prediction-number">{prediction:,}</div>
                <span style="font-size: 16px; opacity: 0.9;">Rented Bikes Expected</span>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("🎯 Model Performance Dashboard")
        m1, m2, m3 = st.columns(3)

        with m1:
            st.markdown(
                f"""
                <div class="metric-box">
                    <span style="color:#94a3b8; font-size:12px;">ACCURACY (R²)</span>
                    <h3 style="color:#38bdf8; margin:6px 0;">{metrics['r2']:.1%}</h3>
                </div>
            """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="metric-box">
                    <span style="color:#94a3b8; font-size:12px;">MAE</span>
                    <h3 style="color:#38bdf8; margin:6px 0;">{metrics['mae']:.1f}</h3>
                </div>
            """,
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f"""
                <div class="metric-box">
                    <span style="color:#94a3b8; font-size:12px;">RMSE</span>
                    <h3 style="color:#38bdf8; margin:6px 0;">{metrics['rmse']:.1f}</h3>
                </div>
            """,
                unsafe_allow_html=True,
            )

# --- PAGE 2: HISTORICAL ANALYTICS ---
elif nav_choice == "📊 Historical Analytics":
    st.subheader("📈 Dataset Trends & Demand Insights")

    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Average Bike Demand by Hour of Day**")
        hourly_avg = df.groupby("Hour")["Rented Bike Count"].mean()
        st.line_chart(hourly_avg)

    with col_b:
        st.write("**Average Bike Demand by Season**")
        seasonal_avg = df.groupby("Seasons")["Rented Bike Count"].mean()
        st.bar_chart(seasonal_avg)

# --- PAGE 3: STATION MAP ---
elif nav_choice == "📍 Station Map":
    st.subheader("🗺️ Seoul Bike Sharing Fleet Stations")
    st.markdown(
        "Station coordinates for fleet distribution and rebalancing networks in Seoul."
    )

    # Sample Seoul station coordinates for interactive map
    stations_data = pd.DataFrame({
        "lat": [37.5665, 37.5502, 37.5700, 37.5172, 37.5326],
        "lon": [126.9780, 126.9246, 126.9830, 127.0473, 126.9900],
    })
    st.map(stations_data)
