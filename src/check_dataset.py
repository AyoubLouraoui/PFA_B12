import pandas as pd
from pathlib import Path

data_path = Path("data/raw")

files = [
    "building_metadata.csv",
    "weather_train.csv",
    "train.csv"
]

for file in files:
    print("\n" + "=" * 50)
    print("FILE:", file)

    df = pd.read_csv(data_path / file, nrows=5)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())