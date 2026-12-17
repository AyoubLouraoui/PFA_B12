"""Anomaly detection utilities using Isolation Forest."""

from typing import Tuple, Dict, Any
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.02,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run Isolation Forest on energy and contextual weather/time features.

    Returns the full DataFrame annotated with `is_anomaly` and `anomaly_score`,
    plus summary statistics.
    """
    feature_cols = ["meter_reading", "air_temperature", "hour", "day_of_week", "is_weekend"]
    available_cols = [c for c in feature_cols if c in df.columns]

    work_df = df.copy()
    valid_mask = work_df[available_cols].notna().all(axis=1)
    model_df = work_df.loc[valid_mask, available_cols]

    work_df["is_anomaly"] = False
    work_df["anomaly_score"] = 0.0

    if len(model_df) < 20:
        return work_df, {"total_anomalies": 0, "anomaly_rate": 0.0, "features_used": available_cols}

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(model_df)

    iso = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=150,
    )
    preds = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)

    work_df.loc[valid_mask, "is_anomaly"] = preds == -1
    work_df.loc[valid_mask, "anomaly_score"] = scores

    total_anomalies = int(work_df["is_anomaly"].sum())
    anomaly_rate = (total_anomalies / len(work_df)) * 100.0 if len(work_df) else 0.0

    summary = {
        "total_anomalies": total_anomalies,
        "anomaly_rate": anomaly_rate,
        "features_used": available_cols,
    }
    return work_df, summary
