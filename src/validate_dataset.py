"""Contrôle qualité des jeux traités.

1. building_0_processed.csv : doublons, valeurs négatives, horodatages,
   et détection des longues suites de zéros (panne de compteur).
2. building_0_features.csv : absence de valeurs manquantes et de zéros suspects,
   et test anti-fuite sur les lags.
Le script s'arrête avec une erreur si un contrôle bloquant échoue.
"""

from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed")
MIN_ZERO_RUN_HOURS = 24


def long_zero_runs(values: pd.Series, timestamps: pd.Series) -> pd.DataFrame:
    """Liste les suites de zéros d'au moins MIN_ZERO_RUN_HOURS heures."""
    values = values.reset_index(drop=True)
    timestamps = timestamps.reset_index(drop=True)
    is_zero = values.eq(0)
    run_id = (is_zero != is_zero.shift()).cumsum()
    runs = (
        pd.DataFrame({"ts": timestamps, "zero": is_zero, "run": run_id})
        .loc[lambda d: d["zero"]]
        .groupby("run")["ts"]
        .agg(start="min", end="max", hours="count")
    )
    return runs[runs["hours"] >= MIN_ZERO_RUN_HOURS].reset_index(drop=True)


def check_processed() -> None:
    df = pd.read_csv(PROCESSED / "building_0_processed.csv", parse_dates=["timestamp"])
    print("=== building_0_processed.csv")
    print("Doublons                :", df.duplicated().sum())
    print("Valeurs négatives       :", (df["meter_reading"] < 0).sum())
    print("Horodatages uniques     :", df["timestamp"].nunique(), "/", len(df))
    print("\nStatistiques de meter_reading :")
    print(df["meter_reading"].describe())

    runs = long_zero_runs(df["meter_reading"], df["timestamp"])
    if runs.empty:
        print("\nAucune suite de zéros >= 24 h.")
    else:
        total = int(runs["hours"].sum())
        print(f"\nATTENTION : {len(runs)} suite(s) de zéros >= 24 h, soit {total} h "
              f"({total / len(df):.0%} de la série). Exclues par build_features.py :")
        print(runs.to_string(index=False))


def check_features() -> None:
    path = PROCESSED / "building_0_features.csv"
    print("\n=== building_0_features.csv")
    if not path.exists():
        print("Absent : lancer d'abord python src/build_features.py")
        return

    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    errors = []

    missing = int(df.isna().sum().sum())
    print("Valeurs manquantes      :", missing)
    if missing:
        errors.append("valeurs manquantes dans le jeu de features")

    zero_runs = long_zero_runs(df["target_kwh"], df.index.to_series())
    print("Suites de zéros >= 24 h :", len(zero_runs))
    if not zero_runs.empty:
        errors.append("suites de zéros restantes dans la cible")

    # Test anti-fuite : lag_24h doit valoir la cible observée exactement 24 h plus tôt.
    earlier = df["target_kwh"].reindex(df.index - pd.Timedelta(hours=24)).to_numpy()
    known = ~pd.isna(earlier)
    leak_ok = bool((abs(df["lag_24h"].to_numpy()[known] - earlier[known]) < 1e-9).all())
    print("Test anti-fuite lag_24h :", "OK" if leak_ok else "ÉCHEC", f"({int(known.sum())} heures comparées)")
    if not leak_ok:
        errors.append("lag_24h ne correspond pas à la cible 24 h avant")

    print(f"Période                 : {df.index.min()} -> {df.index.max()} ({len(df)} h)")

    if errors:
        raise SystemExit("Validation échouée : " + " ; ".join(errors))


if __name__ == "__main__":
    check_processed()
    check_features()
    print("\nValidation terminée.")
