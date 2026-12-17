# PFA_B12 — Prévision et Intelligence Énergétique d'un Bâtiment

Ce dépôt contient l'avancement du Projet de Fin d'Année (**PFA**) portant sur l'analyse, la préparation des données, la détection d'anomalies et la prévision de la consommation énergétique d'un bâtiment à partir du dataset ASHRAE Great Energy Predictor III (`train.csv`, `building_metadata.csv`, `weather_train.csv`).

---

## 📍 État d'avancement actuel (Où je me suis arrêté)

- [x] **1. Inspection des données brutes** (`src/check_dataset.py`)
- [x] **2. Préparation, fusion et feature engineering** (`src/process_dataset.py`) -> génère `data/processed/building_0_processed.csv` (`8 784` observations horaires, `20` colonnes)
- [x] **3. Validation du dataset nettoyé** (`src/validate_dataset.py`)
- [x] **4. Analyse exploratoire et visualisations** (`src/analyze_dataset.py`) -> génère 3 graphiques dans `data/processed/`
- [x] **5. Dashboard interactif Streamlit (`SMART BUILDING — ENERGY INTELLIGENCE`)** (`dashboard.py`) :
  - **Overview** : KPIs dynamiques et graphiques temporels (global, horaire, mensuel).
  - **Energy Monitoring** : Filtrage par date, granularité (horaire / journalière / mensuelle) et corrélation température-consommation.
  - **Consumption Forecast (Baseline)** : Modèles baseline (`SeasonalProfileBaseline`, `RidgeTemporalBaseline`) sur fenêtres de 24h et 7 jours + interface `BaseForecaster` prête pour les futurs modèles ML avancés.
  - **Anomaly Detection** : Détection non supervisée via `IsolationForest` avec sensibilité configurable.
  - **Energy Recommendations** : Recommandations basées sur les données (charge nocturne, heures de pointe, valeurs nulles).
  - **Reports** : Résumés mensuels / semaine vs week-end et export CSV / rapport Markdown.
- [ ] **6. Modélisation ML avancée (Prochaine étape)** : Entraînement et comparaison de modèles avancés (ex. LightGBM / XGBoost) via l'interface `BaseForecaster` dans `dashboard_components/forecasting.py`.

---

## 📂 Structure du projet

```text
PFA_B12/
├── assets/
│   └── style.css                          # Thème sombre SaaS (navy / cyan / electric blue)
├── dashboard.py                           # Point d'entrée principal Streamlit
├── dashboard_components/
│   ├── __init__.py
│   ├── anomaly.py                         # Détection d'anomalies (Isolation Forest)
│   ├── data_loader.py                     # Chargement CSV unique & calcul dynamique des KPIs
│   ├── forecasting.py                     # Modèles baseline & architecture BaseForecaster
│   └── ui_components.py                   # Cartes KPI, en-têtes & thème Plotly
├── dashboard_pages/
│   ├── __init__.py
│   ├── anomalies.py                       # Page D : Anomaly Detection
│   ├── forecast.py                        # Page C : Consumption Forecast
│   ├── monitoring.py                      # Page B : Energy Monitoring
│   ├── overview.py                        # Page A : Overview
│   ├── recommendations.py                 # Page E : Energy Recommendations
│   └── reports.py                         # Page F : Reports & Export
├── data/
│   ├── raw/                               # Données brutes (ignorées par Git car > 100 MB)
│   └── processed/
│       ├── building_0_processed.csv
│       ├── consumption_over_time.png
│       ├── consumption_by_hour.png
│       └── consumption_by_month.png
├── notebooks/
│   └── 01_preparation_dataset.ipynb       # Notebook initialisé
├── src/
│   ├── check_dataset.py                   # Aperçu des colonnes et valeurs manquantes
│   ├── process_dataset.py                 # Pipeline de préparation pour building_id=0, meter=0
│   ├── validate_dataset.py                # Contrôle qualité (doublons, valeurs négatives)
│   └── analyze_dataset.py                 # Génération des graphiques exploratoires
├── requirements-dashboard.txt
├── .gitignore
└── README.md
```

---

## ▶️ Exécution

### 1. Lancer le dashboard (PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
streamlit run dashboard.py
```

### 2. Ré-exécuter le pipeline de préparation (optionnel)

> **Note :** Les fichiers bruts (`train.csv`, `building_metadata.csv`, `weather_train.csv`) doivent être placés localement dans `data/raw/`.

```powershell
python src/check_dataset.py
python src/process_dataset.py
python src/validate_dataset.py
python src/analyze_dataset.py
```
