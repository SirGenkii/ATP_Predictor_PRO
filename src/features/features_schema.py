"""Schéma Pandera pour la table de features match-up."""

import pandera.polars as pa


class MatchupFeatureSchema(pa.DataFrameModel):
    match_id: pa.Series[str]
    event_ts: pa.Series[pa.DateTime]
    delta_hold_90: pa.Series[float] = pa.Field(nullable=True)
    delta_break_90: pa.Series[float] = pa.Field(nullable=True)
    delta_serve_points_won_90: pa.Series[float] = pa.Field(nullable=True)
    fatigue_diff: pa.Series[float] = pa.Field(nullable=True)
    created_ts: pa.Series[pa.DateTime]

    class Config:
        coerce = True
