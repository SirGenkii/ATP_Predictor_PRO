"""Tests de validation de schema."""

import polars as pl

from src.snapshots.snapshots_schema import PlayerSnapshotSchema


def test_player_snapshot_schema():
    df = pl.DataFrame(
        {
            "match_id": ["A-1"],
            "player_id": ["test"],
            "surface": ["Hard"],
            "event_ts": [pl.datetime(2023, 1, 1)],
            "hold_pct_30": [0.6],
            "hold_pct_90": [0.6],
            "hold_pct_365": [0.6],
            "break_pct_30": [0.4],
            "break_pct_90": [0.4],
            "break_pct_365": [0.4],
            "serve_points_won_pct_30": [0.65],
            "serve_points_won_pct_90": [0.65],
            "serve_points_won_pct_365": [0.65],
            "return_points_won_pct_30": [0.35],
            "return_points_won_pct_90": [0.35],
            "return_points_won_pct_365": [0.35],
            "fatigue_minutes_14": [180.0],
            "created_ts": [pl.datetime(2023, 1, 2)],
        }
    )
    PlayerSnapshotSchema.validate(df)
