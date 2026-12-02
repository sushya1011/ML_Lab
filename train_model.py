
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("weather_data.csv")

# Create next day's targets
df["next_temperature"] = df["temperature_max"].shift(-1)

df["next_weather"] = (
    df["rainfall"].shift(-1) > 0.1
).astype(int)

df = df.dropna().copy()

# Input features
X = df[[
    "temperature_max",
    "temperature_min",
    "rainfall",
    "wind_speed"
]]

# Output targets
y_temp = df["next_temperature"]
y_weather = df["next_weather"]

# Split data in chronological order
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_temp_train = y_temp.iloc[:split]
y_temp_test = y_temp.iloc[split:]

y_weather_train = y_weather.iloc[:split]
y_weather_test = y_weather.iloc[split:]

# Temperature prediction model
temp_model = LinearRegression()
temp_model.fit(X_train, y_temp_train)

temp_prediction = temp_model.predict(X_test)

print("TEMPERATURE MODEL")
print("MAE:", round(
    mean_absolute_error(y_temp_test, temp_prediction), 2
))
print("RMSE:", round(
    np.sqrt(mean_squared_error(y_temp_test, temp_prediction)), 2
))
print("R2 Score:", round(
    r2_score(y_temp_test, temp_prediction), 2
))

# Weather classification model
weather_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

weather_model.fit(X_train, y_weather_train)

weather_prediction = weather_model.predict(X_test)

print("\nWEATHER CLASSIFICATION MODEL")
print("Accuracy:", round(
    accuracy_score(y_weather_test, weather_prediction) * 100, 2
), "%")

print(classification_report(
    y_weather_test,
    weather_prediction,
    labels=[0, 1],
    target_names=["Sunny", "Rainy"],
    zero_division=0
))

# Save both models
joblib.dump(
    {
        "temperature_model": temp_model,
        "weather_model": weather_model
    },
    "weather_model.pkl"
)

print("Both models saved successfully!")
