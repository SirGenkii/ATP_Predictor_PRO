"""Chargement du modèle depuis MLflow pour l'inférence pré-match."""

from __future__ import annotations

import mlflow


def load_production_model(model_name: str):
    """Récupère la dernière version en Production depuis le registre MLflow."""
    client = mlflow.tracking.MlflowClient()
    latest = client.get_latest_versions(model_name, stages=["Production"])
    if not latest:
        raise RuntimeError(f"Aucune version Production pour {model_name}")
    model_uri = latest[0].source
    return mlflow.sklearn.load_model(model_uri)


def predict_total_games(model, features):
    """Prédit la PMF du total de jeux (placeholder)."""
    preds = model.predict(features)
    return preds
