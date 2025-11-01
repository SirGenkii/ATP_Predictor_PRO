# ATP Predictor PRO — Total Games

Projet de reconstruction complète d'un pipeline de machine learning pour prédire le nombre total de jeux avant un match ATP. Le dépôt suit une architecture "bronze → silver → gold" avec un magasin de features Feast, un orchestrateur Prefect, un suivi d'expériences MLflow et des contrats de données Pandera.

## Structure principale

- `scripts/` : scripts d'ingestion historique (hérités de l'ancien projet).
- `src/bronze/` : ingestion et parsing des données brutes (Flashscore, TML, providers d'odds).
- `src/dim/` : construction des dimensions SCD2 (tournois, surfaces, overrides).
- `src/snapshots/` : calcul des snapshots joueurs par surface (rolling 30/90/365 jours).
- `src/features/` : features match-up matérialisées dans Feast.
- `feature_repo/` : définition des entités, sources et feature views Feast.
- `flows/` : flows Prefect (offline, pré-match online).
- `src/modeling/` : entraînement et inférence des modèles (baseline NB + modèle structurel).

### Hiérarchie data

- `data/00_raw/` : sources externes non transformées (TML git, scrapes Flashscore, odds, rankings, etc.).
- `data/01_bronze/` : exports d’ingestion (`generate_bronze_dataset.py`) et artefacts debug.
- `data/02_silver/` : couche de normalisation (à implémenter).
- `data/03_gold/` : tables gold prêtes pour Feast (tournois SCD2, snapshots, features).

## Démarrage rapide

1. Créer et activer un environnement Python 3.11 (`python3 -m venv .venv && source .venv/bin/activate`).
2. `make install` pour installer le dépôt en mode editable (`.[dev]` + `requirements.txt`) et initialiser la venv.
3. Optionnel : `make kernel` afin d'exposer la venv dans Jupyter (utilisé par les notebooks du dossier `notebooks/`).
4. Copier `configs/settings.yaml` en `.env`/overrides si besoin et ajuster les chemins (`bronze_ingest`, `odds`, `rankings`, etc.).
5. Déclencher la chaîne offline : `make bronze` (ingestion TML) puis `make offline` pour exécuter le flow Prefect bronze → gold → Feast.
   - Pour activer l’enrichissement odds, relancer `make bronze RUN_ODDS_ENRICH=1`.
   - Pour lancer le scraper Flashscore, fournir `RUN_FLASHSCORE_SCRAPE=1 FLASHSCORE_INPUT=... FLASHSCORE_OUTPUT=...`.

## Configuration

- Tous les chemins et paramètres temporels sont centralisés dans `configs/settings.yaml`.
- Sections principales :
  - `paths.*` : data lake local (`bronze`, `silver`, `gold`, `feast_store`, `feature_repo`, `notebooks`).
  - `bronze_ingest.*` : repo TML, répertoires Flashscore, overrides, dossiers debug odds.
  - `odds.*` : emplacements des scrapes tennis-data / OddsPortal et flag `fetch_use_current_year`.
  - `model.*` : options modèle (distribution baseline, registry MLflow).
- Rafraîchir la config à chaud dans un notebook via `from src.utils.config import refresh_settings`.

## Flows & Notebooks

- `flows/offline_daily.py` exécute :
  1. Optionnellement `scripts/generate_bronze_dataset.py`.
  2. `build_tournament_dim` → `build_player_snapshots` → `build_matchup_features`.
  3. Optionnel `feast materialize-incremental`.
  Paramètres du flow `offline_daily(run_bronze=True, materialize_feast=True)` pour tout activer.
- `flows/prematch_predict.py` prépare la prédiction en ligne (Feast + MLflow) avec gestion des erreurs si les services ne sont pas encore prêts.
- `notebooks/01_bronze_to_gold.ipynb` sert de console manuelle : chargement de la config, run snapshots/features et inspection des DataFrames.

## Tests

- Tests unitaires disponibles dans `tests/` (`test_player_snapshots.py`, `test_matchup_features.py`, `test_snapshots_schema.py`, `test_anti_leak.py`).
- Lancer `make tests` (via la venv initialisée) pour valider les fenêtres temporelles et la conformité Pandera.

Consulte `tennis_total_games_roadmap.md` pour la feuille de route détaillée et les snippets prêts à l'emploi.
