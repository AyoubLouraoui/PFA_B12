"""Data loading and KPI calculation utilities using the existing processed CSV."""

from pathlib import Path
from typing import Dict, Any
import pandas as pd
import streamlit as st

DATA_PATH = Path("data/processed/building_0_processed.csv")


@st.cache_data(show_spinner=False)
def load_processed_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the existing processed dataset as the single source of truth.

    Preserves zero consumption values and safely handles missing values.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{path}'. "
            "Run `python src/process_dataset.py` from the project root first."
        )

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Ensure meter_reading is numeric while preserving exact zero readings
    df["meter_reading"] = pd.to_numeric(df["meter_reading"], errors="coerce")

    # Derive/verify temporal columns if missing
    if "hour" not in df.columns:
        df["hour"] = df["timestamp"].dt.hour
    if "day" not in df.columns:
        df["day"] = df["timestamp"].dt.day
    if "month" not in df.columns:
        df["month"] = df["timestamp"].dt.month
    if "day_of_week" not in df.columns:
        df["day_of_week"] = df["timestamp"].dt.dayofweek
    if "is_weekend" not in df.columns:
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    return df


def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Dynamically compute core energy consumption KPIs from the given DataFrame."""
    valid_readings = df["meter_reading"].dropna()
    n_obs = int(len(df))
    zero_count = int((valid_readings == 0).sum())

    if valid_readings.empty:
        return {
            "total": 0.0,
            "mean": 0.0,
            "max": 0.0,
            "min": 0.0,
            "n_obs": n_obs,
            "zero_count": zero_count,
            "zero_pct": 0.0,
            "max_timestamp": None,
        }

    max_idx = valid_readings.idxmax()
    max_ts = df.loc[max_idx, "timestamp"]

    return {
        "total": float(valid_readings.sum()),
        "mean": float(valid_readings.mean()),
        "max": float(valid_readings.max()),
        "min": float(valid_readings.min()),
        "n_obs": n_obs,
        "zero_count": zero_count,
        "zero_pct": (zero_count / len(valid_readings)) * 100.0,
        "max_timestamp": max_ts,
    }


def get_building_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract static building metadata from the first valid row."""
    if df.empty:
        return {}
    row = df.iloc[0]
    return {
        "building_id": int(row["building_id"]) if pd.notna(row.get("building_id")) else "N/A",
        "meter": int(row["meter"]) if pd.notna(row.get("meter")) else "N/A",
        "site_id": int(row["site_id"]) if pd.notna(row.get("site_id")) else "N/A",
        "primary_use": str(row.get("primary_use", "N/A")),
        "square_feet": int(row["square_feet"]) if pd.notna(row.get("square_feet")) else "N/A",
        "year_built": int(row["year_built"]) if pd.notna(row.get("year_built")) else "N/A",
    }
