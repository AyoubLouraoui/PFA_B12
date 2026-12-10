# PFA_B12 — Préparation et Analyse de la Consommation Énergétique d'un Bâtiment

Ce dépôt contient l'avancement du Projet de Fin d'Année (**PFA**) portant sur l'analyse et la préparation des données de consommation énergétique à partir du dataset ASHRAE (`train.csv`, `building_metadata.csv`, `weather_train.csv`).

---

## 📍 État d'avancement actuel (Où je me suis arrêté)

- [x] **1. Inspection des données brutes** (`src/check_dataset.py`)
- [x] **2. Préparation, fusion et feature engineering** (`src/process_dataset.py`) -> génère `data/processed/building_0_processed.csv`
- [x] **3. Validation du dataset nettoyé** (`src/validate_dataset.py`)
- [x] **4. Analyse exploratoire et visualisations** (`src/analyze_dataset.py`) -> génère 3 graphiques dans `data/processed/`
- [ ] **5. Modélisation prédictive (Prochaine étape)** : Entraînement et évaluation des modèles de prédiction de consommation énergétique sur `building_0_processed.csv`, puis extension éventuelle à d'autres bâtiments.

---

## 📂 Structure du projet

```text
PFA_B12/
├── data/
│   ├── raw/                  # Données brutes (ignorées par Git car > 100 MB)
│   └── processed/
│       ├── building_0_processed.csv
│       ├── consumption_over_time.png
│       ├── consumption_by_hour.png
│       └── consumption_by_month.png
├── notebooks/
│   └── 01_preparation_dataset.ipynb   # Notebook initialisé (vide pour l'instant)
├── src/
│   ├── check_dataset.py      # Aperçu des colonnes, 5 premières lignes et valeurs manquantes
│   ├── process_dataset.py    # Pipeline complet de préparation pour building_id=0, meter=0
│   ├── validate_dataset.py   # Contrôle qualité (doublons, valeurs négatives, timestamps)
│   └── analyze_dataset.py    # Génération des graphiques d'analyse exploratoire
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

```bash
python src/check_dataset.py
python src/process_dataset.py
python src/validate_dataset.py
python src/analyze_dataset.py
```
