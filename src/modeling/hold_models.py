"""Modèles de probabilité de hold par joueur."""

from __future__ import annotations

from sklearn.linear_model import Ridge


def train_hold_model(features, targets):
    """Entraîne un modèle de probabilité de hold (placeholder)."""
    model = Ridge()
    model.fit(features, targets)
    return model
