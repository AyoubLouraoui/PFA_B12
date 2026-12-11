"""Nettoyage de la cible et feature engineering pour la prévision à J+1.

Entrée  : data/processed/building_0_processed.csv (sortie de process_dataset.py)
Sortie  : data/processed/building_0_features.csv

Étapes :
1. Remplacer par NaN les relevés invalides :
   - toute la période initiale où le compteur n'enregistrait pas (zéros jusqu'au
     premier bloc de 48 h consécutives non nulles) ;
   - toute autre suite d'au moins 24 h de zéros.
2. Convertir en kWh (le site 0 d'ASHRAE est réputé relever l'électricité en kBTU).
3. Ajouter jours fériés, degrés-heures, lags et moyennes glissantes, calculés
   uniquement sur le passé (pas de fuite de données).
4. Supprimer les lignes dont la cible ou un lag est inconnu.
"""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

PROCESSED = Path("data/processed")
INPUT = PROCESSED / "building_0_processed.csv"
OUTPUT = PROCESSED / "building_0_features.csv"

# Conversion kBTU -> kWh pour le compteur électrique du site 0.
# Problème connu du jeu ASHRAE GEPIII ; mettre à False si l'encadrant le juge inutile.
CONVERT_SITE0_KBTU_TO_KWH = True
KBTU_TO_KWH = 0.2931

MIN_ZERO_RUN_HOURS = 24      # suite de zéros considérée comme une panne de compteur
SUSTAINED_HOURS = 48         # début de la période valide
BASE_TEMP_C = 18.0           # température de base des degrés-heures
HOLIDAY_COUNTRY = "US"       # le site 0 d'ASHRAE est situé aux États-Unis


def mark_invalid_readings(y: pd.Series) -> pd.Series:
    """Remplace par NaN les zéros qui traduisent une panne d'enregistrement."""
    y = y.copy()

    # Période initiale : tout ce qui précède le premier bloc de 48 h non nulles.
    positive = (y > 0).astype(int)
    sustained = positive.rolling(SUSTAINED_HOURS).sum() == SUSTAINED_HOURS
    if sustained.any():
        start = sustained.idxmax() - pd.Timedelta(hours=SUSTAINED_HOURS - 1)
        y[y.index < start] = np.nan

    # Suites de zéros >= 24 h dans le reste de la série.
    is_zero = y.eq(0)
    run_id = (is_zero != is_zero.shift()).cumsum()
    run_len = is_zero.groupby(run_id).transform("sum")
    y[is_zero & (run_len >= MIN_ZERO_RUN_HOURS)] = np.nan
    return y


def main() -> None:
    df = pd.read_csv(INPUT, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")

    # Série horaire complète, pour que shift(24) signifie bien "24 h avant".
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_index)
    df.index.name = "timestamp"

    raw_zeros = int(df["meter_reading"].eq(0).sum())
    y = mark_invalid_readings(df["meter_reading"])
    invalid = int(y.isna().sum() - df["meter_reading"].isna().sum())

    if CONVERT_SITE0_KBTU_TO_KWH and (df["site_id"].dropna() == 0).all():
        y = y * KBTU_TO_KWH
    df["target_kwh"] = y

    # Calendrier
    ts = df.index
    df["hour"] = ts.hour
    df["day_of_week"] = ts.day_of_week
    df["month"] = ts.month
    df["day_of_year"] = ts.day_of_year
    df["is_weekend"] = (ts.day_of_week >= 5).astype(int)
    country_holidays = holidays.country_holidays(HOLIDAY_COUNTRY, years=ts.year.unique())
    df["is_holiday"] = pd.Series(ts.date, index=ts).map(lambda d: d in country_holidays).astype(int)
    # Encodage cyclique de l'heure (23 h est proche de 0 h)
    df["hour_sin"] = np.sin(2 * np.pi * ts.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * ts.hour / 24)

    # Météo : degrés-heures de chauffage et de climatisation
    df["hdh"] = (BASE_TEMP_C - df["air_temperature"]).clip(lower=0)
    df["cdh"] = (df["air_temperature"] - BASE_TEMP_C).clip(lower=0)

    # Lags et statistiques glissantes : uniquement des valeurs passées.
    # Horizon J+1 : on ne s'autorise que des informations d'au moins 24 h.
    df["lag_24h"] = df["target_kwh"].shift(24)
    df["lag_48h"] = df["target_kwh"].shift(48)
    df["lag_168h"] = df["target_kwh"].shift(168)
    past = df["target_kwh"].shift(24)
    df["rolling_mean_24h"] = past.rolling(24, min_periods=18).mean()
    df["rolling_mean_168h"] = past.rolling(168, min_periods=120).mean()
    df["rolling_std_24h"] = past.rolling(24, min_periods=18).std()

    before = len(df)
    needed = ["target_kwh", "lag_24h", "lag_168h", "rolling_mean_168h"]
    df = df.dropna(subset=needed)

    df = df.drop(columns=["meter_reading", "day"], errors="ignore")
    df.reset_index().to_csv(OUTPUT, index=False)

    print(f"Zéros bruts                     : {raw_zeros}")
    print(f"Relevés marqués invalides       : {invalid}")
    print(f"Unité de la cible               : {'kWh (converti depuis kBTU)' if CONVERT_SITE0_KBTU_TO_KWH else 'brute'}")
    print(f"Lignes conservées               : {len(df)} / {before}")
    print(f"Période                         : {df.index.min()} -> {df.index.max()}")
    print(f"Jours fériés dans la période    : {int(df['is_holiday'].sum() / 24)}")
    print(f"Valeurs manquantes restantes    : {int(df.isna().sum().sum())}")
    print(f"Sauvegardé dans                 : {OUTPUT}")


if __name__ == "__main__":
    main()
