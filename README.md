# ML Weather & Outdoor Activity Tracker

A desktop Python application that blends **scikit-learn Random Forest models** with live **Open-Meteo** weather forecasts to score and rank upcoming days for outdoor sports and activities.

---

## Features

- **Dual ML Forecasting (`train_model.py`):**
  - **Temperature Prediction:** `RandomForestRegressor` predicting next-day maximum temperature (°C) using seasonal, diurnal range, and 3-day rolling momentum features.
  - **Precipitation Prediction:** `RandomForestClassifier` estimating next-day probability of measurable rainfall ($\ge 1.0\text{ mm}$).
  - **Leakage-Free Validation:** Trained on multi-year historical data (2018–2026) using a strict chronological 80/20 split rather than random shuffling.
- **Activity Suitability Engine (`activity_scorer.py`):**
  - Evaluates weather conditions against custom thresholds for **Running**, **Cycling**, **Soccer / Field Sports**, and **Hiking / Camping**.
  - Outputs a normalized **0–100 suitability score** (`Great`, `Fair`, `Poor`) along with plain-English condition summaries.
- **Responsive Desktop GUI (`gui_app.py`):**
  - Built with native Python `tkinter` and `ttk` styling, KPI summary cards, and color-coded forecast tables.
  - Executes network requests on background daemon threads so the UI stays responsive during live API refreshes.
- **Zero-Cost, Zero-Key Stack:** Uses free Open-Meteo Archive and Forecast APIs with explicit IANA timezones (`America/Toronto`, `America/Vancouver`)—no API keys or paid accounts required.

---

---

## Technology Stack

- **Language:** Python 3.14
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas
- **Model Serialization:** Joblib
- **GUI:** Tkinter, ttk
- **Weather Data:** Open-Meteo API
- **Version Control:** Git, GitHub

---

## Project Structure

```text
ml-weather-activity-tracker/
├── artifacts/               # Pre-trained serialized scikit-learn models (.joblib)
│   ├── temp_model.joblib
│   └── rain_model.joblib
├── activity_scorer.py       # Activity profiles & 0–100 weather suitability scoring logic
├── train_model.py           # Historical data ingestion, feature engineering & model training
├── gui_app.py               # Native Tkinter desktop interface & live forecast blending
├── requirements.txt         # Python package dependencies
├── .gitignore
└── README.md