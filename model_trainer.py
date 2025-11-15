import sqlite3
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import os

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, 'bikeshare.db')
MODEL_FILE = os.path.join(BASE_DIR, 'bike_model.pkl')
FEATURES_FILE = os.path.join(BASE_DIR, 'model_features.json')

def load_data():
    """Loads all data from the SQLite database."""
    print(f"Loading all historical data from {DB_NAME}...")
    try:
        with sqlite3.connect(DB_NAME) as conn:
            # This query joins the status log with the station info
            query = """
            SELECT 
                s.log_id, s.station_id, s.timestamp, s.bikes_available,
                st.latitude, st.longitude
            FROM status_log s
            JOIN stations st ON s.station_id = st.station_id
            ORDER BY s.timestamp
            """
            df = pd.read_sql_query(query, conn)
            
        if len(df) < 1000: # Need a minimum amount of data to train
            print(f"Warning: Very little data found ({len(df)} records).")
            print("Please run data_collector.py for a while longer.")
            return None
            
        print(f"Successfully loaded {len(df)} records.")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def create_features(df):
    """Engineers time-based and lag features for the model."""
    print("Creating features (this may take a moment)...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 1. Time Features
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek  # Monday=0, Sunday=6
    
    # 2. Lag Features (bike availability in the recent past)
    # We sort by station AND time, then shift()
    df = df.sort_values(by=['station_id', 'timestamp'])
    df['lag_1_period'] = df.groupby('station_id')['bikes_available'].shift(1)
    df['lag_2_period'] = df.groupby('station_id')['bikes_available'].shift(2)
    
    # 3. Create Target Variable (y)
    # Our goal: predict bikes available in the *next* snapshot
    # Since we have gaps, we'll just predict the very next recorded snapshot.
    df['target_bikes'] = df.groupby('station_id')['bikes_available'].shift(-1)
    
    # Drop rows with NaN values (the start/end of each station's data)
    df = df.dropna()
    
    print(f"Features created. Usable data size: {len(df)} records.")
    return df

def train_model(df):
    """Trains an XGBoost model and saves it."""
    print("Training model...")
    
    # Define our features (X) and target (y)
    features = [
        'station_id', 'latitude', 'longitude', 'hour_of_day', 
        'day_of_week', 'lag_1_period', 'lag_2_period', 'bikes_available'
    ]
    target = 'target_bikes'
    
    # Convert station_id to a 'category' dtype
    # This is crucial for XGBoost to treat it as a category
    df['station_id'] = df['station_id'].astype('category')
    
    X = df[features]
    y = df[target]

    # Time-series split: Train on past, test on recent data
    # We set shuffle=False to respect the time order
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
    
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,      # Number of trees (can increase for better accuracy)
        learning_rate=0.1,
        max_depth=5,           # Depth of each tree
        enable_categorical=True, # Tells XGBoost about our 'station_id'
        random_state=42,
        n_jobs=-1 # Use all available CPU cores
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate the model
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"\n--- Model Training Complete ---")
    print(f"Model evaluation (MAE): {mae:.2f} bikes")
    print("This means, on average, the model's prediction is off by ~{mae:.2f} bikes.")
    
    # Save the model and the feature list
    joblib.dump(model, MODEL_FILE)
    with open(FEATURES_FILE, 'w') as f:
        json.dump(features, f)
        
    print(f"Model successfully saved to {MODEL_FILE}")
    print(f"Feature list saved to {FEATURES_FILE}")

# --- Main execution ---
if __name__ == "__main__":
    df = load_data()
    if df is not None and not df.empty:
        df_features = create_features(df)
        if df_features is not None and not df_features.empty:
            train_model(df_features)
        else:
            print("Could not create features. Not enough data?")
    else:
        print("Exiting. No data found or data is empty.")