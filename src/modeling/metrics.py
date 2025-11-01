"""Métriques d'évaluation pour le total de jeux."""

from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def crps(pmf, y_true) -> float:
    """Placeholder CRPS, à remplacer par une vraie implémentation."""
    return float(np.nan)
