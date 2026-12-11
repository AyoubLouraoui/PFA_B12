from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

PROCESSED.mkdir(parents=True, exist_ok=True)

# 1. Choix du bâtiment et du compteur (0 = électricité)
building_id = 0
meter_type = 0

# 2. Métadonnées du bâtiment
buildings = pd.read_csv(RAW / "building_metadata.csv")
building = buildings[buildings["building_id"] == building_id]

if building.empty:
    raise ValueError("Building ID not found")

site_id = building.iloc[0]["site_id"]

# 3. Lecture de train.csv par blocs pour limiter la mémoire
parts = []

for chunk in pd.read_csv(
    RAW / "train.csv",
    chunksize=500_000,
    usecols=["building_id", "meter", "timestamp", "meter_reading"]
):
    selected = chunk[
        (chunk["building_id"] == building_id) &
        (chunk["meter"] == meter_type)
    ]
    if not selected.empty:
        parts.append(selected)

if not parts:
    raise ValueError("No training records found for this building and meter")

energy = pd.concat(parts, ignore_index=True)
energy["timestamp"] = pd.to_datetime(energy["timestamp"])

# 4. Météo du site du bâtiment
weather = pd.read_csv(RAW / "weather_train.csv")
weather = weather[weather["site_id"] == site_id].copy()
weather["timestamp"] = pd.to_datetime(weather["timestamp"])

# 5. Fusion consommation + météo + métadonnées
data = energy.merge(
    weather,
    on="timestamp",
    how="left"
)

metadata_columns = [
    "building_id", "primary_use", "square_feet", "year_built"
]

data = data.merge(
    building[metadata_columns],
    on="building_id",
    how="left"
)

# 6. Tri chronologique et suppression des doublons
data = data.sort_values("timestamp")
data = data.drop_duplicates(
    subset=["building_id", "meter", "timestamp"]
)

# 7. Interpolation des valeurs météo manquantes
weather_columns = [
    "air_temperature",
    "cloud_coverage",
    "dew_temperature",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_direction",
    "wind_speed"
]

for col in weather_columns:
    if col in data.columns:
        data[col] = data[col].interpolate(
            limit_direction="both"
        )

# 8. Variables calendaires de base
data["hour"] = data["timestamp"].dt.hour
data["day"] = data["timestamp"].dt.day
data["month"] = data["timestamp"].dt.month
data["day_of_week"] = data["timestamp"].dt.dayofweek
data["is_weekend"] = (
    data["day_of_week"] >= 5
).astype(int)

# 9. Sauvegarde
output = PROCESSED / "building_0_processed.csv"
data.to_csv(output, index=False)

print("Processing completed!")
print("Number of rows:", len(data))
print("Number of columns:", len(data.columns))
print("Missing values:")
print(data.isnull().sum())
print("Saved to:", output)
