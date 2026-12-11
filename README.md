# PFA_B12 — Préparation et Analyse de la Consommation Énergétique d'un Bâtiment

Ce dépôt contient l'avancement du Projet de Fin d'Année (**PFA**) portant sur l'analyse et la préparation des données de consommation énergétique à partir du dataset ASHRAE (`train.csv`, `building_metadata.csv`, `weather_train.csv`).

---

## 📍 État d'avancement actuel (Où je me suis arrêté)

- [x] **1. Inspection des données brutes** (`src/check_dataset.py`)
- [x] **2. Préparation, fusion et feature engineering** (`src/process_dataset.py`) -> génère `data/processed/building_0_processed.csv`
- [x] **3. Nettoyage de la cible et feature engineering** (`src/build_features.py`) -> génère `data/processed/building_0_features.csv`
- [x] **4. Validation des jeux traités** (`src/validate_dataset.py`), dont test anti-fuite des lags
- [x] **5. Analyse exploratoire et visualisations** (`src/analyze_dataset.py`) -> 3 graphiques sur la série nettoyée
- [x] **6. Baselines J-7 et J-1** (`src/baseline.py`) -> `data/processed/baseline_metrics.json`
- [x] **7. Modèle LightGBM** (`src/train_lightgbm.py`) : réglage Optuna (40 essais, CV temporelle 5 plis), suivi MLflow, prévisions dans `data/processed/predictions.parquet`
- [ ] **8. Prochaine étape** : Prophet comparatif, analyse des erreurs, puis tableau de bord Streamlit.

### Points d'attention sur les données

- Du 1er janvier au 20 mai 2016, le compteur du bâtiment 0 vaut 0 (3 342 h de zéros consécutifs, 38 % de la série) : panne d'enregistrement, période exclue par `build_features.py`. Série valide retenue : 27 mai - 31 décembre 2016 (5 238 h).
- Le site 0 d'ASHRAE relève l'électricité en kBTU : la cible est convertie en kWh (× 0,2931). Option `CONVERT_SITE0_KBTU_TO_KWH` dans `build_features.py`.
- ASHRAE ne publie les relevés que pour 2016 : test sur novembre - décembre 2016 (1 464 h), entraînement avant.
- Creux anormal début décembre 2016 (consommation divisée par ~3) : conservé, à analyser.

### Résultats des baselines (test : nov. - déc. 2016)

| Baseline | MAE (kWh) | RMSE (kWh) | CV(RMSE) | NMBE |
| --- | --- | --- | --- | --- |
| J-7 (même heure, semaine précédente) | 11,83 | 17,03 | 30,8 % | -0,9 % |
| J-1 (même heure, veille) | 7,03 | 11,95 | 21,6 % | -0,2 % |
| **LightGBM** | **7,43** | **10,99** | **19,8 %** | **+1,9 %** |

LightGBM réduit la RMSE de 8,1 % par rapport à J-1 et de 35,5 % par rapport à J-7. Hors du creux anormal du 6 au 15 décembre : RMSE 7,00 kWh contre 7,75 (J-1) et 13,61 (J-7).

Choix de modélisation :
- Le modèle prédit l'écart à la veille (y − lag_24h) : la consommation baisse de ~75 kWh à l'entraînement à ~55 kWh sur le test, et un modèle à arbres ne prédit pas hors des valeurs vues.
- `month` et `day_of_year` sont exclus : les mois de test n'existent pas dans l'entraînement.
- Variables les plus utiles (gain) : `lag_24h`, `rolling_mean_168h`, `dew_temperature`, `rolling_mean_24h`.
- Suivi des expériences : `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

---

## 📂 Structure du projet

```text
PFA_B12/
├── data/
│   ├── raw/                  # Données brutes (ignorées par Git car > 100 MB)
│   └── processed/
│       ├── building_0_processed.csv
│       ├── building_0_features.csv
│       ├── baseline_metrics.json
│       ├── consumption_over_time.png
│       ├── consumption_by_hour.png
│       └── consumption_by_month.png
├── notebooks/
│   └── 01_preparation_dataset.ipynb   # Notebook initialisé (vide pour l'instant)
├── src/
│   ├── check_dataset.py      # Aperçu des colonnes, 5 premières lignes et valeurs manquantes
│   ├── process_dataset.py    # Pipeline complet de préparation pour building_id=0, meter=0
│   ├── build_features.py     # Exclusion des pannes de compteur, kWh, fériés, degrés-heures, lags
│   ├── validate_dataset.py   # Contrôle qualité (doublons, zéros, valeurs manquantes, anti-fuite)
│   ├── analyze_dataset.py    # Graphiques d'analyse exploratoire
│   ├── baseline.py           # Baselines J-7 / J-1 et métriques de référence
│   └── train_lightgbm.py     # LightGBM + Optuna + MLflow, prévisions sur le test
├── models/lightgbm.txt       # Modèle entraîné
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔧 Détails du pipeline déjà réalisé

1. **Filtrage et lecture par blocs (`src/process_dataset.py`)** :
   - Sélection du bâtiment `building_id = 0` et du compteur `meter_type = 0`.
   - Lecture de `data/raw/train.csv` par morceaux (`chunksize = 500_000`) pour optimiser la mémoire.
2. **Fusion des sources** :
   - Jointure avec `weather_train.csv` (selon `site_id` et `timestamp`) et `building_metadata.csv` (`primary_use`, `square_feet`, `year_built`).
3. **Nettoyage & Interpolation** :
   - Tri chronologique et suppression des doublons sur `(building_id, meter, timestamp)`.
   - Interpolation des valeurs manquantes météo (`air_temperature`, `cloud_coverage`, `dew_temperature`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`, `wind_speed`).
4. **Feature Engineering temporel** :
   - Ajout des variables `hour`, `day`, `month`, `day_of_week` et `is_weekend`.
5. **Validation & Visualisation (`src/validate_dataset.py`, `src/analyze_dataset.py`)** :
   - Vérification de l'absence de doublons et de valeurs négatives sur `meter_reading`.
   - Génération des graphiques : consommation dans le temps, moyenne par heure et moyenne par mois.

---

## ▶️ Exécution

> **Note :** Les fichiers bruts (`train.csv`, `test.csv`, `sample_submission.csv`, etc.) doivent être placés localement dans `data/raw/` avant de ré-exécuter les scripts de préparation.

Installation (une fois, depuis la racine du projet) :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Exécution, toujours depuis la racine du projet :

```bash
python src/check_dataset.py      # nécessite data/raw/
python src/process_dataset.py    # nécessite data/raw/
python src/build_features.py
python src/validate_dataset.py
python src/analyze_dataset.py
python src/baseline.py
python src/train_lightgbm.py     # ~3 min
```
