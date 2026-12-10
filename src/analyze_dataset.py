
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/building_0_processed.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

# 1. Energy consumption over time
plt.figure(figsize=(14, 5))
plt.plot(df["timestamp"], df["meter_reading"])
plt.title("Energy Consumption Over Time")
plt.xlabel("Date")
plt.ylabel("Meter Reading")
plt.tight_layout()
plt.savefig("data/processed/consumption_over_time.png")
plt.show()

# 2. Average consumption by hour
hourly = df.groupby("hour")["meter_reading"].mean()

plt.figure(figsize=(10, 5))
hourly.plot(kind="bar")
plt.title("Average Energy Consumption by Hour")
plt.xlabel("Hour")
plt.ylabel("Average Meter Reading")
plt.tight_layout()
plt.savefig("data/processed/consumption_by_hour.png")
plt.show()

# 3. Average consumption by month
monthly = df.groupby("month")["meter_reading"].mean()

plt.figure(figsize=(10, 5))
monthly.plot(kind="bar")
plt.title("Average Energy Consumption by Month")
plt.xlabel("Month")
plt.ylabel("Average Meter Reading")
plt.tight_layout()
plt.savefig("data/processed/consumption_by_month.png")
plt.show()

print("Data analysis completed!")
