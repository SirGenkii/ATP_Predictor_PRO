"""Helpers Pandera pour valider les DataFrames."""

from __future__ import annotations

import pandera.polars as pa


def validate(df, schema: pa.DataFrameModel) -> None:
    """Valide un DataFrame contre un schema Pandera."""
    schema.validate(df)
