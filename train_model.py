from pathlib import Path
import joblib
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ARTIFACTS_DIR = Path("artifacts")


def fetch_historical_weather(
    lat: float = 44.2312,
    lon: float = -76.4860,
    start_date: str = "2018-01-01",
    end_date: str = "2026-11-30",
) -> pd.DataFrame:
    """Download historical daily weather metrics using an explicit IANA timezone."""
    resp = requests.get(
        ARCHIVE_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
            "timezone": "America/Toronto",
        },
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    if "daily" not in payload:
        raise ValueError(f"Unexpected API response: {payload}")

    df = pd.DataFrame(payload["daily"])
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values("time").reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["day_of_year"] = data["time"].dt.dayofyear
    data["temp_range"] = data["temperature_2m_max"] - data["temperature_2m_min"]
    data["temp_3d_avg"] = data["temperature_2m_max"].rolling(3).mean()
    data["precip_3d_sum"] = data["precipitation_sum"].rolling(3).sum()
    data["wind_3d_avg"] = data["wind_speed_10m_max"].rolling(3).mean()

# Shift targets backward by 1 row so day T features predict day T+1 weather
    data["target_temp_max"] = data["temperature_2m_max"].shift(-1)
    data["target_rain"] = (data["precipitation_sum"].shift(-1) >= 1.0).astype(int)

# Drop edge rows containing NaNs from rolling windows and target shifting
    return data.dropna().reset_index(drop=True)


def main() -> None:
    """Train Random Forest models and save serialized joblib files to artifacts/."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = fetch_historical_weather()
    df = build_features(raw_df)

    feature_cols = [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
        "day_of_year",
        "temp_range",
        "temp_3d_avg",
        "precip_3d_sum",
        "wind_3d_avg",
    ]

# Use a chronological 80/20 split instead of random shuffling to prevent time-series data leakage
    split_idx = int(len(df) * 0.8)
    X_train, X_test = df[feature_cols][:split_idx], df[feature_cols][split_idx:]
    y_temp_train, y_temp_test = df["target_temp_max"][:split_idx], df["target_temp_max"][split_idx:]
    y_rain_train, y_rain_test = df["target_rain"][:split_idx], df["target_rain"][split_idx:]

# Regression model for next-day high temperature (°C)
    temp_model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    temp_model.fit(X_train, y_temp_train)
    mae = mean_absolute_error(y_temp_test, temp_model.predict(X_test))

# Binary classification model for meaningful precipitation (>= 1.0 mm)
    rain_model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rain_model.fit(X_train, y_rain_train)
    acc = accuracy_score(y_rain_test, rain_model.predict(X_test))

    joblib.dump(temp_model, ARTIFACTS_DIR / "temp_model.joblib")
    joblib.dump(rain_model, ARTIFACTS_DIR / "rain_model.joblib")

    print(f"Saved models to {ARTIFACTS_DIR.resolve()}")
    print(f"Next-day Max Temp MAE: {mae:.2f} °C")
    print(f"Next-day Rain (>=1mm) Accuracy: {acc * 100:.1f}%")


if __name__ == "__main__":
    main()  