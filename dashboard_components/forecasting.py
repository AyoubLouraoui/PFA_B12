"""Baseline forecasting module and extensible ML forecaster architecture."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler


class BaseForecaster(ABC):
    """Abstract interface for energy consumption forecasters.

    Future advanced ML models (e.g., LightGBM, XGBoost, LSTM) can implement
    this interface and plug directly into the Consumption Forecast page.
    """

    name: str = "BaseForecaster"
    is_baseline: bool = True

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseForecaster":
        """Fit the model on historical observations."""

    @abstractmethod
    def predict(self, future_df: pd.DataFrame) -> np.ndarray:
        """Generate predictions for the provided feature DataFrame."""


class SeasonalProfileBaseline(BaseForecaster):
    """Baseline forecaster using historical (is_weekend, hour) mean profiles."""

    name = "Seasonal Hourly-Weekday Baseline"
    is_baseline = True

    def __init__(self) -> None:
        self.profile_: pd.Series = pd.Series(dtype=float)
        self.global_mean_: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> "SeasonalProfileBaseline":
        clean = train_df.dropna(subset=["meter_reading"])
        self.global_mean_ = float(clean["meter_reading"].mean()) if not clean.empty else 0.0
        self.profile_ = clean.groupby(["is_weekend", "hour"])["meter_reading"].mean()
        return self

    def predict(self, future_df: pd.DataFrame) -> np.ndarray:
        keys = list(zip(future_df["is_weekend"], future_df["hour"]))
        preds = [float(self.profile_.get(k, self.global_mean_)) for k in keys]
        return np.clip(np.array(preds, dtype=float), 0.0, None)


class RidgeTemporalBaseline(BaseForecaster):
    """Linear Ridge baseline using cyclical time features and air temperature."""

    name = "Ridge Regression Baseline (Temporal + Temperature)"
    is_baseline = True

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)
        self.feature_cols = [
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "is_weekend",
            "air_temperature",
        ]
        self.temp_median_: float = 20.0

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = pd.DataFrame(index=df.index)
        feats["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        feats["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
        feats["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
        feats["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
        feats["is_weekend"] = df["is_weekend"].astype(float)
        temp = pd.to_numeric(df.get("air_temperature"), errors="coerce")
        feats["air_temperature"] = temp.fillna(self.temp_median_)
        return feats[self.feature_cols]

    def fit(self, train_df: pd.DataFrame) -> "RidgeTemporalBaseline":
        clean = train_df.dropna(subset=["meter_reading"]).copy()
        if "air_temperature" in clean.columns and clean["air_temperature"].notna().any():
            self.temp_median_ = float(clean["air_temperature"].median())
        X = self._build_features(clean)
        y = clean["meter_reading"].to_numpy(dtype=float)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, future_df: pd.DataFrame) -> np.ndarray:
        X = self._build_features(future_df)
        X_scaled = self.scaler.transform(X)
        preds = self.model.predict(X_scaled)
        return np.clip(preds, 0.0, None)


def evaluate_baseline_holdout(
    df: pd.DataFrame,
    horizon_hours: int,
    model_choice: str = "seasonal",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate a baseline model on the final `horizon_hours` of the dataset.

    Returns a DataFrame with actuals vs. baseline predictions and real error metrics.
    """
    if len(df) <= horizon_hours + 24:
        raise ValueError("Dataset is too short for the requested holdout horizon.")

    train_df = df.iloc[:-horizon_hours].copy()
    test_df = df.iloc[-horizon_hours:].copy()

    forecaster: BaseForecaster
    if model_choice == "ridge":
        forecaster = RidgeTemporalBaseline()
    else:
        forecaster = SeasonalProfileBaseline()

    forecaster.fit(train_df)
    preds = forecaster.predict(test_df)

    eval_df = test_df[["timestamp", "meter_reading", "air_temperature"]].copy()
    eval_df["baseline_pred"] = preds

    mae = float(mean_absolute_error(eval_df["meter_reading"], eval_df["baseline_pred"]))
    rmse = float(root_mean_squared_error(eval_df["meter_reading"], eval_df["baseline_pred"]))

    metrics = {
        "model_name": forecaster.name,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "mae": mae,
        "rmse": rmse,
    }
    return eval_df, metrics


def project_forward_baseline(df: pd.DataFrame, horizon_hours: int) -> pd.DataFrame:
    """Project `horizon_hours` beyond the last timestamp using the Seasonal Baseline.

    Note: Uses historical (is_weekend, hour) averages only because future weather
    observations are not available beyond the dataset end date.
    """
    forecaster = SeasonalProfileBaseline().fit(df)
    last_ts = df["timestamp"].max()
    future_timestamps = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=horizon_hours,
        freq="h",
    )
    future_df = pd.DataFrame({"timestamp": future_timestamps})
    future_df["hour"] = future_df["timestamp"].dt.hour
    future_df["day_of_week"] = future_df["timestamp"].dt.dayofweek
    future_df["is_weekend"] = (future_df["day_of_week"] >= 5).astype(int)
    future_df["baseline_forecast"] = forecaster.predict(future_df)
    return future_df
