"""Construction des features match-up à partir des snapshots joueurs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from src.features.features_schema import MatchupFeatureSchema
from src.snapshots.player_surface_snapshots import build_player_snapshots
from src.utils.config import load_settings
from src.utils.matches import load_raw_matches, prepare_match_pairs
from src.utils.quality import validate


def _load_snapshots(snapshots: pl.DataFrame | None, raw_matches: pl.DataFrame) -> pl.DataFrame:
    if snapshots is not None:
        return snapshots
    settings = load_settings()
    gold_path = Path(settings["paths"]["gold"]) / "player_surface_snapshots.parquet"
    if gold_path.exists():
        return pl.read_parquet(gold_path)
    return build_player_snapshots(raw_matches)


def _select_snapshot_columns(df: pl.DataFrame, suffix: str) -> pl.DataFrame:
    return df.select(
        [
            pl.col("match_id"),
            pl.col("player_id").alias(f"player_{suffix}_id"),
            pl.col("hold_pct_90").alias(f"hold_pct_90_{suffix}"),
            pl.col("break_pct_90").alias(f"break_pct_90_{suffix}"),
            pl.col("serve_points_won_pct_90").alias(f"serve_points_won_pct_90_{suffix}"),
            pl.col("fatigue_minutes_14").alias(f"fatigue_minutes_14_{suffix}"),
        ]
    )


def build_matchup_features(
    matches: pl.DataFrame | None = None,
    snapshots: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Combine les snapshots joueurs pour générer les features delta."""
    raw_matches = matches if matches is not None else load_raw_matches()
    if raw_matches.is_empty():
        return raw_matches

    match_pairs = prepare_match_pairs(raw_matches)
    snapshots_df = _load_snapshots(snapshots, raw_matches)

    if snapshots_df.is_empty():
        return snapshots_df

    required_snapshot_cols = {
        "match_id",
        "player_id",
        "hold_pct_90",
        "break_pct_90",
        "serve_points_won_pct_90",
        "fatigue_minutes_14",
    }
    missing = required_snapshot_cols - set(snapshots_df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans les snapshots: {', '.join(sorted(missing))}")

    snapshots_a = _select_snapshot_columns(snapshots_df, "a")
    snapshots_b = _select_snapshot_columns(snapshots_df, "b")

    features = match_pairs.join(
        snapshots_a,
        on=["match_id", "player_a_id"],
        how="left",
    )

    features = features.join(
        snapshots_b,
        on=["match_id", "player_b_id"],
        how="left",
    )

    features = features.with_columns(
        [
            (pl.col("hold_pct_90_a") - pl.col("hold_pct_90_b")).alias("delta_hold_90"),
            (pl.col("break_pct_90_a") - pl.col("break_pct_90_b")).alias("delta_break_90"),
            (
                pl.col("serve_points_won_pct_90_a") - pl.col("serve_points_won_pct_90_b")
            ).alias("delta_serve_points_won_90"),
            (
                pl.col("fatigue_minutes_14_a") - pl.col("fatigue_minutes_14_b")
            ).alias("fatigue_diff"),
        ]
    )

    features = features.with_columns(pl.lit(datetime.utcnow()).alias("created_ts"))
    features = features.select(
        [
            pl.col("match_id"),
            pl.col("event_ts"),
            pl.col("delta_hold_90"),
            pl.col("delta_break_90"),
            pl.col("delta_serve_points_won_90"),
            pl.col("fatigue_diff"),
            pl.col("created_ts"),
        ]
    )

    validate(features, MatchupFeatureSchema)

    settings = load_settings()
    gold_path = Path(settings["paths"]["gold"]) / "match_features.parquet"
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    features.write_parquet(gold_path)
    return features
