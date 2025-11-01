"""Schema Pandera pour les snapshots joueurs."""

import pandera.polars as pa


class PlayerSnapshotSchema(pa.DataFrameModel):
    match_id: pa.Series[str]
    player_id: pa.Series[str]
    surface: pa.Series[str]
    event_ts: pa.Series[pa.DateTime]
    hold_pct_30: pa.Series[float] = pa.Field(nullable=True)
    hold_pct_90: pa.Series[float] = pa.Field(nullable=True)
    hold_pct_365: pa.Series[float] = pa.Field(nullable=True)
    break_pct_30: pa.Series[float] = pa.Field(nullable=True)
    break_pct_90: pa.Series[float] = pa.Field(nullable=True)
    break_pct_365: pa.Series[float] = pa.Field(nullable=True)
    serve_points_won_pct_30: pa.Series[float] = pa.Field(nullable=True)
    serve_points_won_pct_90: pa.Series[float] = pa.Field(nullable=True)
    serve_points_won_pct_365: pa.Series[float] = pa.Field(nullable=True)
    return_points_won_pct_30: pa.Series[float] = pa.Field(nullable=True)
    return_points_won_pct_90: pa.Series[float] = pa.Field(nullable=True)
    return_points_won_pct_365: pa.Series[float] = pa.Field(nullable=True)
    fatigue_minutes_14: pa.Series[float] = pa.Field(nullable=True)
    created_ts: pa.Series[pa.DateTime]

    class Config:
        coerce = True
