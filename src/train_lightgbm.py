"""Modèle LightGBM de prévision horaire à J+1 (livrable S5).

- Entraînement : données jusqu'au 31 octobre 2016 ; cible = écart à la veille (y - lag_24h).
- Réglage      : Optuna, validation croisée temporelle (TimeSeriesSplit, 5 plis)
                 sur la seule période d'entraînement.
- Test         : 1er novembre - 31 décembre 2016, évalué une seule fois.
- Suivi        : paramètres, métriques et modèle enregistrés dans MLflow (mlflow.db).
                 Interface : mlflow ui --backend-store-uri sqlite:///mlflow.db
- Sorties      : models/lightgbm.txt, data/processed/predictions.parquet,
                 data/processed/lightgbm_metrics.json

Toutes les features sont connues au moment de prévoir J+1 : calendrier, météo
(observée, hypothèse H2 du cahier des charges) et valeurs passées d'au moins 24 h.
"""

import gc
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from baseline import TEST_START, metrics

PROCESSED = Path("data/processed")
MODELS = Path("models")
N_TRIALS = 40
SEED = 42

# month et day_of_year sont exclus : les mois de test (nov.-déc.) n'existent pas dans
# l'entraînement, un modèle à arbres ne peut pas extrapoler ces valeurs.
FEATURES = [
    "hour", "day_of_week", "is_weekend", "is_holiday",
    "hour_sin", "hour_cos",
    "air_temperature", "dew_temperature", "cloud_coverage", "precip_depth_1_hr",
    "sea_level_pressure", "wind_direction", "wind_speed", "hdh", "cdh",
    "lag_24h", "lag_48h", "lag_168h",
    "rolling_mean_24h", "rolling_mean_168h", "rolling_std_24h",
]
TARGET = "target_kwh"

# Creux anormal observé début décembre 2016 (consommation divisée par ~3) :
# les métriques sont aussi données hors de cette fenêtre, pour l'analyse.
ANOMALY_START, ANOMALY_END = "2016-12-06", "2016-12-15"


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def objective(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series) -> float:
    params = {
        "objective": "regression",
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "random_state": SEED,
        "verbose": -1,
    }
    scores = []
    for train_idx, valid_idx in TimeSeriesSplit(n_splits=5).split(X):
        model = lgb.LGBMRegressor(**params)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        scores.append(rmse(y.iloc[valid_idx], model.predict(X.iloc[valid_idx])))
        del model
        gc.collect()
    return float(np.mean(scores))


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = pd.read_csv(PROCESSED / "building_0_features.csv", parse_dates=["timestamp"])
    train = df[df["timestamp"] < TEST_START].reset_index(drop=True)
    test = df[df["timestamp"] >= TEST_START].reset_index(drop=True)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # Le modèle apprend l'écart à la veille (y - lag_24h) plutôt que le niveau :
    # la consommation baisse de ~75 kWh (été-automne) à ~55 kWh (hiver), et un modèle
    # à arbres ne prédit jamais hors des valeurs vues. La RMSE sur l'écart est égale
    # à la RMSE sur la consommation, puisque lag_24h est connu.
    delta_train = y_train - train["lag_24h"]

    # 1. Réglage des hyperparamètres
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    # catch : un essai isolé en échec (MemoryError ponctuelle de LightGBM) n'arrête pas la recherche.
    study.optimize(lambda t: objective(t, X_train, delta_train), n_trials=N_TRIALS,
                   catch=(MemoryError,), gc_after_trial=True)
    failed = sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials)
    best = {**study.best_params, "objective": "regression", "bagging_freq": 1,
            "random_state": SEED, "verbose": -1}

    # 2. Entraînement final sur toute la période d'entraînement
    model = lgb.LGBMRegressor(**best)
    model.fit(X_train, delta_train)
    y_pred = pd.Series(test["lag_24h"].to_numpy() + model.predict(X_test), index=test.index)

    # 3. Évaluation sur le test, comparée aux baselines
    results = {
        "cv_rmse_train_kWh": round(study.best_value, 3),
        "optuna_trials_failed": failed,
        "lightgbm": metrics(y_test, y_pred),
        "baseline_J-1": metrics(y_test, test["lag_24h"]),
        "baseline_J-7": metrics(y_test, test["lag_168h"]),
    }
    normal = ~test["timestamp"].between(ANOMALY_START, ANOMALY_END)
    results["hors_anomalie_decembre"] = {
        "lightgbm": metrics(y_test[normal], y_pred[normal]),
        "baseline_J-1": metrics(y_test[normal], test.loc[normal, "lag_24h"]),
        "baseline_J-7": metrics(y_test[normal], test.loc[normal, "lag_168h"]),
    }
    for ref in ("J-1", "J-7"):
        base = results[f"baseline_{ref}"]["RMSE_kWh"]
        gain = 100 * (base - results["lightgbm"]["RMSE_kWh"]) / base
        results[f"gain_RMSE_vs_{ref}_pct"] = round(gain, 1)

    importance = (
        pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
        .sort_values(ascending=False)
    )
    results["top_features_gain"] = (importance / importance.sum()).round(3).head(8).to_dict()
    results["best_params"] = study.best_params

    # 4. Sauvegardes
    MODELS.mkdir(exist_ok=True)
    model.booster_.save_model(str(MODELS / "lightgbm.txt"))
    pd.DataFrame({
        "timestamp": test["timestamp"],
        "building_id": test["building_id"],
        "y_true_kwh": y_test,
        "y_pred_kwh": y_pred,
        "baseline_j1_kwh": test["lag_24h"],
        "baseline_j7_kwh": test["lag_168h"],
        "model": "lightgbm",
    }).to_parquet(PROCESSED / "predictions.parquet", index=False)
    (PROCESSED / "lightgbm_metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Suivi MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("PFA_B12_building_0")
    with mlflow.start_run(run_name="lightgbm_optuna"):
        mlflow.log_params({**study.best_params, "n_trials": N_TRIALS, "test_start": TEST_START})
        mlflow.log_metrics({f"test_{k}": v for k, v in results["lightgbm"].items()})
        mlflow.log_metric("cv_rmse_train_kWh", study.best_value)
        mlflow.log_artifact(str(MODELS / "lightgbm.txt"))

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
