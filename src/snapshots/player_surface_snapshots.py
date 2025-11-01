"""Calcul des snapshots joueurs par surface avec Polars."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

import polars as pl

from src.snapshots.snapshots_schema import PlayerSnapshotSchema
from src.utils.matches import load_raw_matches, prepare_player_matches
from src.utils.config import load_settings
from src.utils.quality import validate


def _rolling_aggregations(
    df: pl.DataFrame,
    windows: Iterable[int],
    fatigue_days: int,
) -> pl.DataFrame:
    snapshots = df.select(["match_id", "player_id", "surface", "event_ts"])

    metrics = {
        "hold_pct_proxy": "hold_pct",
        "break_pct_proxy": "break_pct",
        "serve_points_won_pct": "serve_points_won_pct",
        "return_points_won_pct": "return_points_won_pct",
    }

    for window in windows:
        period = f"{window}d"
        agg = (
            df.groupby_rolling(
                index_column="event_ts",
                period=period,
                closed="left",
                by=["player_id", "surface"],
            )
            .agg(
                [
                    pl.col(metric).mean().alias(f"{alias}_{window}")
                    for metric, alias in metrics.items()
                ]
            )
        )
        snapshots = snapshots.join(agg, on=["player_id", "surface", "event_ts"], how="left")

    fatigue_period = f"{fatigue_days}d"
    fatigue = (
        df.groupby_rolling(
            index_column="event_ts",
            period=fatigue_period,
            closed="left",
            by=["player_id"],
        )
        .agg(pl.col("match_minutes").sum().alias(f"fatigue_minutes_{fatigue_days}"))
    )
    fatigue = fatigue.with_columns(pl.col(f"fatigue_minutes_{fatigue_days}").fill_null(0.0))
    snapshots = snapshots.join(fatigue, on=["player_id", "event_ts"], how="left")

    snapshots = snapshots.with_columns(pl.lit(datetime.utcnow()).alias("created_ts"))
    return snapshots


def build_player_snapshots(matches: pl.DataFrame | None = None) -> pl.DataFrame:
    """Produit les statistiques rolling 30/90/365 jours par surface."""
    raw_matches = matches if matches is not None else load_raw_matches()
    if raw_matches.is_empty():
        return raw_matches

    player_matches = prepare_player_matches(raw_matches)
    settings = load_settings()
    windows = settings.get("windows", {}).get("rolling_days", [30, 90, 365])
    fatigue_days = settings.get("windows", {}).get("fatigue_days", 14)
    snapshots = _rolling_aggregations(player_matches, windows, fatigue_days)

    validate(snapshots, PlayerSnapshotSchema)

    gold_path = Path(settings["paths"]["gold"]) / "player_surface_snapshots.parquet"
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    snapshots.write_parquet(gold_path)
    return snapshots
