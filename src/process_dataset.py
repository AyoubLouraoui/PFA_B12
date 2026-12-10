
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

PROCESSED.mkdir(parents=True, exist_ok=True)

# 1. اختيار بناية واحدة
building_id = 0
meter_type = 0

# 2. معلومات البناية
buildings = pd.read_csv(RAW / "building_metadata.csv")
building = buildings[buildings["building_id"] == building_id]

if building.empty:
    raise ValueError("Building ID not found")

site_id = building.iloc[0]["site_id"]

# 3. قراءة train.csv على دفعات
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

# 4. بيانات الطقس الخاصة بموقع البناية
weather = pd.read_csv(RAW / "weather_train.csv")
weather = weather[weather["site_id"] == site_id].copy()
weather["timestamp"] = pd.to_datetime(weather["timestamp"])

# 5. دمج استهلاك الطاقة مع الطقس ومعلومات البناية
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

# 6. ترتيب البيانات وحذف التكرارات
data = data.sort_values("timestamp")
data = data.drop_duplicates(
    subset=["building_id", "meter", "timestamp"]
)

# 7. معالجة القيم الناقصة في قياسات الطقس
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

# 8. إنشاء متغيرات زمنية
data["hour"] = data["timestamp"].dt.hour
data["day"] = data["timestamp"].dt.day
data["month"] = data["timestamp"].dt.month
data["day_of_week"] = data["timestamp"].dt.dayofweek
data["is_weekend"] = (
    data["day_of_week"] >= 5
).astype(int)

# 9. حفظ البيانات المعالجة
output = PROCESSED / "building_0_processed.csv"
data.to_csv(output, index=False)

print("Processing completed!")
print("Number of rows:", len(data))
print("Number of columns:", len(data.columns))
print("Missing values:")
print(data.isnull().sum())
print("Saved to:", output)
