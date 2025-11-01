"""Modèle baseline (Normal/Négative Binomiale) pour le total de jeux."""

from __future__ import annotations

from dataclasses import dataclass

import mlflow
import numpy as np
from sklearn.linear_model import LinearRegression


@dataclass
class NBBaselineConfig:
    distribution: str = "neg_bin"


def train_nb_baseline(features, targets, config: NBBaselineConfig | None = None):
    """Entraîne un modèle baseline et logge la run dans MLflow (placeholder)."""
    config = config or NBBaselineConfig()
    mlflow.set_experiment("total_games_nb")
    with mlflow.start_run(run_name="nb_baseline"):
        model = LinearRegression()
        model.fit(features, targets)
        preds = model.predict(features)
        mlflow.log_metric("rmse", float(np.sqrt(np.mean((preds - targets) ** 2))))
        mlflow.sklearn.log_model(model, artifact_path="model")
        return model
