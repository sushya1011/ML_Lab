
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load dataset and models
df = pd.read_csv("weather_data.csv")
models = joblib.load("weather_model.pkl")

temp_model = models["temperature_model"]
weather_model = models["weather_model"]

# Get latest available weather data
latest = df.iloc[-1]

X = pd.DataFrame([{
    "temperature_max": latest["temperature_max"],
    "temperature_min": latest["temperature_min"],
    "rainfall": latest["rainfall"],
    "wind_speed": latest["wind_speed"]
}])

# Predict temperature
temperature = temp_model.predict(X)[0]

# Predict weather
weather = weather_model.predict(X)[0]

if weather == 1:
    condition = "Rainy"
else:
    condition = "Sunny (No Rain)"

# Display results
print("\nWEATHER PREDICTION - ICHALKARANJI")
print("----------------------------------")

print("Latest Data Date:", latest["date"])
print("Maximum Temperature:", latest["temperature_max"], "°C")
print("Minimum Temperature:", latest["temperature_min"], "°C")
print("Rainfall:", latest["rainfall"], "mm")
print("Wind Speed:", latest["wind_speed"], "km/h")

print("\nNEXT DAY WEATHER PREDICTION")
print("----------------------------------")
print("Maximum Temperature:", round(temperature, 2), "°C")
print("Weather Condition:", condition)

# Temperature graph
plt.figure(figsize=(10, 5))
plt.plot(df["date"].tail(30),
         df["temperature_max"].tail(30))

plt.title("Temperature Analysis - Ichalkaranji")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Rainfall graph
plt.figure(figsize=(10, 5))
plt.bar(df["date"].tail(30),
        df["rainfall"].tail(30))

plt.title("Rainfall Analysis - Ichalkaranji")
plt.xlabel("Date")
plt.ylabel("Rainfall (mm)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
