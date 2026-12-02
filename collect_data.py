import requests
import pandas as pd
from datetime import date, timedelta

# Ichalkaranji location
latitude = 16.69
longitude = 74.46

# API URL
url = "https://archive-api.open-meteo.com/v1/archive"

# Date range: Previous 5 years
end_date = date.today() - timedelta(days=1)
start_date = end_date - timedelta(days=5 * 365)

# Weather data required
params = {
    "latitude": latitude,
    "longitude": longitude,
    "start_date": start_date.isoformat(),
    "end_date": end_date.isoformat(),
    "daily": [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max"
    ],
    "timezone": "Asia/Kolkata"
}

try:
    # Get weather data
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    # Convert data into DataFrame
    df = pd.DataFrame(data["daily"])

    # Rename columns
    df = df.rename(columns={
        "time": "date",
        "temperature_2m_max": "temperature_max",
        "temperature_2m_min": "temperature_min",
        "precipitation_sum": "rainfall",
        "wind_speed_10m_max": "wind_speed"
    })

    # Remove missing values
    df = df.dropna()

    # Save dataset
    df.to_csv("weather_data.csv", index=False)

    print("Weather dataset created successfully!")
    print("Total records:", len(df))
    print("\nFirst 5 records:")
    print(df.head())

except Exception as e:
    print("Error collecting weather data:", e)
