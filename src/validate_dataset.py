
import pandas as pd

df = pd.read_csv("data/processed/building_0_processed.csv")

print("Number of duplicates:")
print(df.duplicated().sum())

print("\nEnergy consumption statistics:")
print(df["meter_reading"].describe())

print("\nEnergy values below zero:")
print((df["meter_reading"] < 0).sum())

print("\nNumber of unique timestamps:")
print(df["timestamp"].nunique())

print("\nDataset validation completed!")
