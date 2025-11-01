"""Agrégation des odds externes sur le dataset bronze."""

from __future__ import annotations

import polars as pl


def merge_odds(bronze_df: pl.DataFrame, odds: pl.DataFrame) -> pl.DataFrame:
    """Joint les odds à la table bronze en respectant l'instantané temporel."""
    # TODO: implémentation réelle
    return bronze_df
