"""Parsing des scores et calcul du total de jeux à partir des datasets bruts."""

from __future__ import annotations

import polars as pl


def parse_matches(raw_matches: pl.DataFrame) -> pl.DataFrame:
    """Nettoie les scores set par set et calcule les totaux."""
    # TODO: implémentation réelle
    return raw_matches
