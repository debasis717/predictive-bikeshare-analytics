🚲 Predictive Bike-Share Rebalancing Dashboard

An end-to-end data science project that collects live bike-share data, trains a predictive model, and deploys an interactive Streamlit dashboard to solve a real-world logistics problem.

Note: This is a placeholder. To add your screenshots, create an images folder in this repository, upload your screenshots there, and update the file paths in this README.

Overview

Managing a fleet of thousands of public bikes is a massive logistics challenge. Stations in residential areas are often left empty in the morning, while stations in business districts become completely full, leaving no docks for new arrivals.

This project is an end-to-end data science solution to this problem. It's a 4-page Streamlit dashboard that provides real-time, predictive, and prescriptive analytics for the NYC Citi Bike system.

The application automatically collects live data, trains a machine learning model, and presents an "Action Plan" to help logistics teams rebalance stations before they become critically empty or full.

Key Features

🌍 Live City-Wide Status: An interactive Folium map showing the current status of all 2,308 bike stations, color-coded for immediate visual alerts (Green = Balanced, Red = Empty, Blue = Full).

🚚 Rebalancing Action Plan: This is the core of the project. It uses a trained XGBoost model to forecast the station status for the next 10-20 minutes. It then generates a prioritized list of recommended tasks, matching the nearest "At Risk of Filling" stations with "At Risk of Emptying" stations.

📈 Station Deep-Dive: Allows a user to select any individual station and view its current status, its 1-hour forecast, and a Plotly chart of its recent activity.

ℹ️ About This Project: A summary page explaining the 3-phase data pipeline.

Technology Stack

This project was built entirely in Python using the following libraries:

Data Collection:

requests: To fetch live data from the Citi Bike GBFS API.

sqlite3: To create and store all historical data in a local SQL database.

Windows Task Scheduler: (Used for automating the data collection script).

Machine Learning:

pandas & numpy: For data manipulation and feature engineering.

scikit-learn: For splitting the time-series data.

xgboost: For training the predictive regression model.

joblib: For saving and loading the trained model.

Dashboard & Visualization:

streamlit: The core web application framework.

folium & streamlit-folium: For displaying the interactive map.

plotly: For interactive time-series charts.

haversine: For calculating the distance between stations.

Project Structure

BIKE_SHARE_PROJECT/
├── 📄 data_collector.py     # Script to fetch API data and log to DB
├── 📄 model_trainer.py      # Script to load DB data and train/save the ML model
├── 📄 bike_app.py           # The Streamlit dashboard application
├── 📄 requirements.txt      # All Python dependencies
|
├── 🗃️ bikeshare.db          # (Generated) The SQLite database
├── 🤖 bike_model.pkl        # (Generated) The final, trained XGBoost model
├── 📄 model_features.json   # (Generated) A helper file listing model features
└── 📁 images/
    ├── 🖼️ live_map.jpg      # (Your Screenshot)
    ├── 🖼️ action_plan.png   # (Your Screenshot)
    └── 🖼️ deep_dive.png     # (Your Screenshot)


How to Run This Project

To run this project on your local machine, follow these steps:

Clone the repository:

git clone [https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git](https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git)
cd YOUR-REPO-NAME


Install dependencies:

pip install -r requirements.txt


Step 1: Collect Data
You must collect data before you can train a model. Run the collector script.

python data_collector.py


Note: For a real deployment, you must set this script to run on a schedule (e.g., every 10 minutes) using Windows Task Scheduler or cron (Mac/Linux). Let this run for at least 1-2 days to build a good dataset.

Step 2: Train the Model
After you have collected sufficient data (e.g., 70,000+ rows), you can stop the collector and run the training script one time.

python model_trainer.py


This will create the bike_model.pkl and model_features.json files.

Step 3: Run the Streamlit App
You are now ready to launch the dashboard!

streamlit run bike_app.py


The app will open in your web browser.

Dashboard Screenshots

🚚 Rebalancing Action Plan

📈 Station Deep-Dive

Acknowledgements

This project was made possible by the free and open NYC Citi Bike GBFS API.
