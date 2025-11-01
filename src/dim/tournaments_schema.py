"""Schéma Pandera pour la dimension tournois."""

import pandera.polars as pa


class TournamentSchema(pa.DataFrameModel):
    tournament_id: pa.Series[str]
    tournament_name: pa.Series[str]
    level: pa.Series[str]
    surface: pa.Series[str]
    indoor: pa.Series[bool]
    draw_size: pa.Series[int] = pa.Field(nullable=True)
    best_of: pa.Series[int] = pa.Field(nullable=True)
    match_count: pa.Series[int]
    unique_seeds: pa.Series[int] = pa.Field(nullable=True)
    start_date: pa.Series[pa.DateTime]
    end_date: pa.Series[pa.DateTime]
    season: pa.Series[int]
    event_ts: pa.Series[pa.DateTime]
    valid_from: pa.Series[pa.DateTime]
    valid_to: pa.Series[pa.DateTime]
    created_ts: pa.Series[pa.DateTime]

    class Config:
        coerce = True
