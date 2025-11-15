import sqlite3
import requests
import time
from datetime import datetime
import os

# --- Configuration ---
# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Create the database file in that same directory
DB_NAME = os.path.join(BASE_DIR, 'bikeshare.db')

URL_STATION_INFO = 'https://gbfs.citibikenyc.com/gbfs/en/station_information.json'
URL_STATION_STATUS = 'https://gbfs.citibikenyc.com/gbfs/en/station_status.json'

def create_tables():
    """Establishes a connection to the SQLite DB and creates tables."""
    print(f"Connecting to database at {DB_NAME}...")
    # 'with' statement handles connection closing
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        
        # --- Stations Table (Static Info) ---
        # Stores information about each station (name, lat, lon)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS stations (
                station_id TEXT PRIMARY KEY,
                name TEXT,
                latitude REAL,
                longitude REAL
            )
        ''')
        
        # --- Status Log Table (Dynamic Info) ---
        # Logs the status (bikes, docks) of each station over time
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS status_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                station_id TEXT,
                timestamp DATETIME,
                bikes_available INTEGER,
                docks_available INTEGER,
                FOREIGN KEY (station_id) REFERENCES stations (station_id)
            )
        ''')
        
        conn.commit()
    print("Database tables are ready.")

def fetch_api_data(url):
    """Fetches JSON data from a given URL."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status() # Raise error for bad responses (404, 500)
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data from {url}: {e}")
        return None

def update_station_list():
    """Fetches the station list and adds any new stations to the database."""
    print("Fetching and updating station list...")
    data = fetch_api_data(URL_STATION_INFO)
    
    if data and 'data' in data and 'stations' in data['data']:
        stations = data['data']['stations']
        
        with sqlite3.connect(DB_NAME) as conn:
            # 'INSERT OR IGNORE' adds new stations, skips duplicates
            for station in stations:
                conn.execute('''
                    INSERT OR IGNORE INTO stations (station_id, name, latitude, longitude)
                    VALUES (?, ?, ?, ?)
                ''', (station.get('station_id'), 
                      station.get('name'), 
                      station.get('lat'), 
                      station.get('lon')))
            conn.commit()
            print(f"Station list updated. {len(stations)} stations found.")

def log_current_status():
    """Fetches the current station status and logs it to the database."""
    print("Fetching and logging current station status...")
    data = fetch_api_data(URL_STATION_STATUS)
    
    if data and 'data' in data and 'stations' in data['data']:
        status_updates = data['data']['stations']
        current_time = datetime.now()
        
        # Prepare data for a fast bulk insert
        log_entries = [
            (
                status.get('station_id'),
                current_time,
                status.get('num_bikes_available'),
                status.get('num_docks_available')
            )
            for status in status_updates
            if status.get('station_id') # Ensure station_id is not null
        ]
            
        with sqlite3.connect(DB_NAME) as conn:
            # Use 'executemany' for a much faster insert
            conn.executemany('''
                INSERT INTO status_log (station_id, timestamp, bikes_available, docks_available)
                VALUES (?, ?, ?, ?)
            ''', log_entries)
            conn.commit()
            print(f"Successfully logged status for {len(log_entries)} stations.")

# --- Main execution ---
# This code runs only when you execute the script directly
if __name__ == "__main__":
    start_time = time.time()
    
    # 1. Ensure tables exist
    create_tables()
    
    # 2. Update the station list (safe to run every time)
    update_station_list()
    
    # 3. Log the current status
    log_current_status()
    
    end_time = time.time()
    print(f"Script finished in {end_time - start_time:.2f} seconds.")

