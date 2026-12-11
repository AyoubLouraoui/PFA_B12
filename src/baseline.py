"""Baselines naïves et métriques de référence (livrable S4 / jalon J2).

Découpage chronologique sur building_0_features.csv :
- entraînement : jusqu'au 31 octobre 2016 (sert aux futurs modèles) ;
- test         : 1er novembre - 31 décembre 2016, jamais utilisé pour régler un modèle.

Baselines évaluées sur le test :
- J-7 (saisonnière hebdomadaire) : même heure, 7 jours avant  -> lag_168h
- J-1                            : même heure, la veille       -> lag_24h

Tout modèle devra battre la baseline J-7 d'au moins 20 % en RMSE (cahier des charges).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path("data/processed")
TEST_START = "2016-11-01"


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mean = float(y_true.mean())
    return {
        "MAE_kWh": round(float(np.mean(np.abs(err))), 3),
        "RMSE_kWh": round(rmse, 3),
        "CV_RMSE_pct": round(100 * rmse / mean, 2),
        "NMBE_pct": round(100 * float(err.sum()) / (len(y_true) * mean), 2),
        "MAPE_pct": round(100 * float(np.mean(np.abs(err) / y_true)), 2),
    }


def main() -> None:
    df = pd.read_csv(PROCESSED / "building_0_features.csv", parse_dates=["timestamp"])
    train = df[df["timestamp"] < TEST_START]
    test = df[df["timestamp"] >= TEST_START]

    results = {
        "split": {
            "train": f"{train['timestamp'].min()} -> {train['timestamp'].max()} ({len(train)} h)",
            "test": f"{test['timestamp'].min()} -> {test['timestamp'].max()} ({len(test)} h)",
        },
        "baseline_J-7": metrics(test["target_kwh"], test["lag_168h"]),
        "baseline_J-1": metrics(test["target_kwh"], test["lag_24h"]),
    }
    target_rmse = results["baseline_J-7"]["RMSE_kWh"] * 0.8
    results["objectif_RMSE_modele_kWh"] = round(target_rmse, 3)

    out = PROCESSED / "baseline_metrics.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nObjectif : un modèle doit obtenir une RMSE <= {target_rmse:.2f} kWh sur le test.")
    print("Sauvegardé dans", out)


if __name__ == "__main__":
    main()
