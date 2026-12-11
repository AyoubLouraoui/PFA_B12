"""Analyse exploratoire sur la série nettoyée (building_0_features.csv).

Les graphiques utilisent target_kwh : la période où le compteur n'enregistrait pas
(janvier - mai 2016) est exclue, elle fausserait les moyennes.
"""

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/processed/building_0_features.csv", parse_dates=["timestamp"])

# 1. Consommation dans le temps
plt.figure(figsize=(14, 5))
plt.plot(df["timestamp"], df["target_kwh"], linewidth=0.6)
plt.title("Consommation électrique horaire, bâtiment 0 (période valide)")
plt.xlabel("Date")
plt.ylabel("Consommation (kWh)")
plt.tight_layout()
plt.savefig("data/processed/consumption_over_time.png")
plt.close()

# 2. Profil journalier : semaine vs week-end
profile = df.groupby(["is_weekend", "hour"])["target_kwh"].mean().unstack(0)
profile.columns = ["Semaine", "Week-end"]

plt.figure(figsize=(10, 5))
profile.plot(ax=plt.gca())
plt.title("Consommation moyenne par heure")
plt.xlabel("Heure")
plt.ylabel("Consommation moyenne (kWh)")
plt.xticks(range(0, 24, 2))
plt.tight_layout()
plt.savefig("data/processed/consumption_by_hour.png")
plt.close()

# 3. Moyenne mensuelle (juin - décembre ; mai est partiel)
monthly = df.groupby("month")["target_kwh"].mean()

plt.figure(figsize=(10, 5))
monthly.plot(kind="bar")
plt.title("Consommation moyenne par mois (mai partiel)")
plt.xlabel("Mois")
plt.ylabel("Consommation moyenne (kWh)")
plt.tight_layout()
plt.savefig("data/processed/consumption_by_month.png")
plt.close()

print("Analyse terminée : 3 graphiques dans data/processed/")
