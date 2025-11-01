"""Simulation Markov / Monte-Carlo pour la distribution du total de jeux."""

from __future__ import annotations

import numpy as np


def simulate_match(p_hold_a: float, p_hold_b: float, n_sim: int = 10000) -> np.ndarray:
    """Renvoie une distribution simulée du nombre total de jeux (placeholder)."""
    # TODO: implémentation réelle basée sur un modèle de set complet
    return np.random.poisson(lam=40, size=n_sim)
