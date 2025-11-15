import streamlit as st
import pandas as pd
import sqlite3
import folium
import plotly.express as px
import joblib
import json
import numpy as np
from streamlit_folium import st_folium
from haversine import haversine, Unit
from datetime import datetime, timedelta
import os

# --- Configuration ---
# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, 'bikeshare.db')
MODEL_FILE = os.path.join(BASE_DIR, 'bike_model.pkl')
FEATURES_FILE = os.path.join(BASE_DIR, 'model_features.json')

# --- Page Configuration ---
st.set_page_config(
    page_title="Bike Rebalancing Dashboard",
    page_icon="🚲",
    layout="wide"
)

NYC_COORDINATES = [40.7128, -74.0060] # Lat, Lon for NYC
CRITICAL_EMPTY_THRESHOLD = 3 # Min bikes
CRITICAL_FULL_THRESHOLD = 3  # Min docks

# --- Load Model and Features ---
# Use st.cache_resource to load these only once
@st.cache_resource
def load_model_and_features():
    """Loads the saved XGBoost model and feature list."""
    try:
        model = joblib.load(MODEL_FILE)
        with open(FEATURES_FILE, 'r') as f:
            features = json.load(f)
        return model, features
    except FileNotFoundError:
        return None, None

model, features = load_model_and_features()

# --- Database Functions ---
@st.cache_data(ttl=600)
def get_live_data():
    """Fetches the MOST RECENT status log for every station from the DB."""
    try:
        with sqlite3.connect(DB_NAME) as conn:
            query = """
            WITH RankedStatus AS (
                SELECT 
                    s.station_id, s.timestamp, s.bikes_available, s.docks_available,
                    st.name, st.latitude, st.longitude,
                    ROW_NUMBER() OVER(PARTITION BY s.station_id ORDER BY s.timestamp DESC) as rn
                FROM status_log s
                JOIN stations st ON s.station_id = st.station_id
            )
            SELECT * FROM RankedStatus WHERE rn = 1
            """
            df = pd.read_sql_query(query, conn)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except Exception as e:
        st.error(f"Database error fetching live data: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=600)
def get_historical_data(station_id, hours=48):
    """Gets the last N hours of data for a specific station."""
    try:
        with sqlite3.connect(DB_NAME) as conn:
            query = f"""
            SELECT timestamp, bikes_available 
            FROM status_log
            WHERE station_id = ? 
              AND timestamp >= ?
            ORDER BY timestamp
            """
            params = (station_id, datetime.now() - timedelta(hours=hours))
            df = pd.read_sql_query(query, conn, params=params)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except Exception as e:
        st.error(f"Error fetching historical data: {e}")
        return pd.DataFrame()

# --- Model Prediction ---
@st.cache_data(ttl=600)
def get_forecast(live_data, _model, features): # <-- FIX #1: Added underscore
    """Uses the model to predict bike availability."""
    if live_data.empty or _model is None or features is None: # <-- FIX #2: Added underscore
        return live_data
    
    df_predict = live_data.copy()
    
    # 1. Engineer features for prediction
    now = pd.to_datetime(datetime.now())
    df_predict['hour_of_day'] = now.hour
    df_predict['day_of_week'] = now.dayofweek
    
    # 2. Get Lag Features (requires another DB query for accuracy)
    with sqlite3.connect(DB_NAME) as conn:
        query = """
        WITH RankedStatus AS (
            SELECT 
                station_id, bikes_available,
                ROW_NUMBER() OVER(PARTITION BY station_id ORDER BY timestamp DESC) as rn
            FROM status_log
        )
        SELECT station_id, bikes_available, rn
        FROM RankedStatus 
        WHERE rn = 2 OR rn = 3
        """
        lag_df = pd.read_sql_query(query, conn)

    if not lag_df.empty:
        lag_pivot = lag_df.pivot_table(index='station_id', columns='rn', values='bikes_available')
        lag_pivot = lag_pivot.rename(columns={2: 'lag_1_period', 3: 'lag_2_period'})
        df_predict = df_predict.join(lag_pivot, on='station_id')
    else:
        df_predict['lag_1_period'] = np.nan
        df_predict['lag_2_period'] = np.nan
    
    df_predict['lag_1_period'] = df_predict['lag_1_period'].fillna(df_predict['bikes_available'])
    df_predict['lag_2_period'] = df_predict['lag_2_period'].fillna(df_predict['lag_1_period'])

    # 3. Make Prediction
    df_predict['station_id'] = df_predict['station_id'].astype('category')
    X_predict = df_predict[features]
    
    predictions = _model.predict(X_predict) # <-- FIX #3: Added underscore
    
    # FIX #4: Use min=0 for numpy array clip, not lower=0
    df_predict['forecast_bikes'] = np.round(predictions).astype(int).clip(min=0)
    
    # 4. Calculate forecast docks
    df_predict['total_capacity'] = df_predict['bikes_available'] + df_predict['docks_available']
    df_predict['forecast_docks'] = df_predict['total_capacity'] - df_predict['forecast_bikes']
    # .clip(lower=0) is correct here because it's a Pandas Series
    df_predict['forecast_docks'] = df_predict['forecast_docks'].clip(lower=0)
    
    return df_predict

def get_color(bikes, docks):
    """Returns a color based on station status."""
    if bikes <= CRITICAL_EMPTY_THRESHOLD:
        return 'red' # Critically Empty
    if docks <= CRITICAL_FULL_THRESHOLD:
        return 'blue' # Critically Full
    return 'green' # Balanced

# --- Main App ---
if model is None:
    st.title("🚲 Bike Rebalancing Dashboard")
    st.error("Model files not found! 🔴")
    st.write("Please run `model_trainer.py` in your terminal to train the model.")
    st.write("`python model_trainer.py`")
    st.write("You must run `data_collector.py` for at least a day before you can train the model.")
    st.stop()

# --- Load and Forecast Data ---
live_data_df = get_live_data()
forecast_df = get_forecast(live_data_df, model, features)

if forecast_df.empty:
    st.title("🚲 Bike Rebalancing Dashboard")
    st.error("No data found in database! 🔴")
    st.write("Please run `data_collector.py` for a while to collect some data.")
    st.write("`python data_collector.py`")
    st.stop()

# --- Sidebar Navigation ---
st.sidebar.title("🚲 Bike Rebalancing")
page = st.sidebar.radio(
    "Select a Page",
    ("Live City-Wide Status", "Rebalancing Action Plan", "Station Deep-Dive", "About")
)
st.sidebar.markdown("---")
last_update_time = forecast_df['timestamp'].max().strftime('%Y-%m-%d %H:%M:%S')
st.sidebar.write(f"**Last Data Update:**")
st.sidebar.info(f"{last_update_time}")


# =============================================================================
# Page 1: Live City-Wide Status
# =============================================================================
if page == "Live City-Wide Status":
    st.title("🌍 Live City-Wide Status")
    
    col1, col2, col3, col4 = st.columns(4)
    total_bikes = forecast_df['bikes_available'].sum()
    empty_stations = len(forecast_df[forecast_df['bikes_available'] <= CRITICAL_EMPTY_THRESHOLD])
    full_stations = len(forecast_df[forecast_df['docks_available'] <= CRITICAL_FULL_THRESHOLD])
    
    col1.metric("Total Bikes Available", f"{int(total_bikes):,}")
    col2.metric("Total Stations", f"{len(forecast_df):,}")
    col3.metric("Critically Empty", empty_stations)
    col4.metric("Critically Full", full_stations)
    
    m = folium.Map(location=NYC_COORDINATES, zoom_start=12)
    for _, row in forecast_df.iterrows():
        
        # FIX #6: Cast location data to basic float() to ensure JSON serialization
        lat = float(row['latitude'])
        lon = float(row['longitude'])
        
        # FIX #7: Cast color/fill_color inputs to int() to be safe
        color = get_color(int(row['bikes_available']), int(row['docks_available']))
        
        folium.CircleMarker(
            location=[lat, lon],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            
            # FIX #5: Cast popup values to standard Python types (str, int) to ensure JSON serialization
            popup=f"<b>{str(row['name'])}</b><br>Bikes: {int(row['bikes_available'])}<br>Docks: {int(row['docks_available'])}"
        ).add_to(m)
        
    st.markdown("Map legend: <span style='color:green'>●</span> Balanced | <span style='color:red'>●</span> Empty | <span style='color:blue'>●</span> Full", unsafe_allow_html=True)
    st_folium(m, width=700, height=500, use_container_width=True)



# =============================================================================
# Page 2: Rebalancing Action Plan
# =============================================================================
elif page == "Rebalancing Action Plan":
    st.title("🚚 Rebalancing Action Plan (10-20 Min Forecast)")
    st.markdown("This page uses the model's forecast to recommend tasks.")
    
    empty_stations = forecast_df[forecast_df['forecast_bikes'] <= CRITICAL_EMPTY_THRESHOLD].copy()
    full_stations = forecast_df[forecast_df['forecast_docks'] <= CRITICAL_FULL_THRESHOLD].copy()
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"🔴 At Risk of Emptying ({len(empty_stations)})")
        st.dataframe(empty_stations[['name', 'forecast_bikes']], height=300)
    with col2:
        st.subheader(f"🔵 At Risk of Filling ({len(full_stations)})")
        st.dataframe(full_stations[['name', 'forecast_docks']], height=300)

    st.markdown("---")
    st.subheader("💡 Recommended Rebalancing Tasks")
    
    if empty_stations.empty or full_stations.empty:
        st.info("No rebalancing tasks recommended at this time.")
    else:
        tasks = []
        available_full_stations = full_stations.copy()
        
        for _, empty_row in empty_stations.iterrows():
            if available_full_stations.empty:
                break 
                
            empty_loc = (empty_row['latitude'], empty_row['longitude'])
            
            available_full_stations['distance_km'] = available_full_stations.apply(
                lambda r: haversine(empty_loc, (r['latitude'], r['longitude']), unit=Unit.KILOMETERS),
                axis=1
            )
            
            nearest_full_index = available_full_stations['distance_km'].idxmin()
            nearest_full = available_full_stations.loc[nearest_full_index]
            
            tasks.append({
                "Move From (Full)": nearest_full['name'],
                "Move To (Empty)": empty_row['name'],
                "Distance (km)": f"{nearest_full['distance_km']:.2f}",
            })
            
            available_full_stations = available_full_stations.drop(nearest_full_index)
        
        tasks_df = pd.DataFrame(tasks).sort_values(by="Distance (km)")
        st.dataframe(tasks_df, use_container_width=True)

# =============================================================================
# Page 3: Station Deep-Dive
# =============================================================================
elif page == "Station Deep-Dive":
    st.title("📈 Station Deep-Dive")
    station_list = forecast_df.sort_values(by='name')['name'].unique()
    selected_name = st.selectbox("Select a Station", station_list)
    
    if selected_name:
        station_data = forecast_df[forecast_df['name'] == selected_name].iloc[0]
        st.subheader(f"Status for: {selected_name}")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Current Bikes", f"{station_data['bikes_available']}")
        col2.metric("Current Docks", f"{station_data['docks_available']}")
        col3.metric("Forecast Bikes (10-20 min)", f"{station_data['forecast_bikes']}")
        col4.metric("Forecast Docks (10-20 min)", f"{station_data['forecast_docks']}")
        
        st.subheader("Recent Activity (Last 48 Hours)")
        hist_df = get_historical_data(station_data['station_id'], hours=48)
        
        if not hist_df.empty:
            fig = px.line(hist_df, x='timestamp', y='bikes_available', title='Bikes Available')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No historical data found for this station in the last 48 hours.")

# =============================================================================
# Page 4: About
# =============================================================================
elif page == "About":
    st.title("ℹ️ About This Project")
    st.markdown("""
    This dashboard is an end-to-end data science project demonstrating how to solve a real-world logistics problem: **Urban Bike-Share Rebalancing**.
    
    ### 1. Data Collection (`data_collector.py`)
    * A Python script runs on a schedule (e.g., every 10 mins).
    * It fetches live station data from the **NYC Citi Bike GBFS API**.
    * It stores this time-series data in a local **SQLite** database (`bikeshare.db`).
    
    ### 2. Predictive Modeling (`model_trainer.py`)
    * A training script loads all historical data from the database.
    * It creates time-based features (hour, day of week) and lag features (status 10/20 mins ago).
    * It trains an **XGBoost** model to predict the number of available bikes for the *next recorded snapshot*.
    * The trained model is saved as `bike_model.pkl`.
    
    ### 3. The Dashboard (`bike_app.py`)
    * This **Streamlit** app loads the trained model.
    * It fetches the *latest* data from the database to make live forecasts.
    * **Folium** is used for the "Live City-Wide Status" map.
    * **Plotly** is used for the "Station Deep-Dive" charts.
    * **Haversine** is used to calculate distances for the "Rebalancing Action Plan".
    """)