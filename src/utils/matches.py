"""Utilitaires communs pour préparer les données de matchs."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.utils.config import load_settings
from src.utils.paths import resolve_bronze_results


def _parse_event_ts_expr(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .cast(pl.Utf8)
        .str.strip_chars()
        .str.strptime(pl.Datetime, format="%Y%m%d", strict=False)
    )


def load_raw_matches() -> pl.DataFrame:
    settings = load_settings()
    bronze_dir = Path(settings["paths"]["bronze"])
    source_path = resolve_bronze_results(bronze_dir)
    if source_path.suffix == ".parquet":
        return pl.read_parquet(source_path)
    return pl.read_csv(source_path, try_parse_dates=True)


def prepare_match_index(raw: pl.DataFrame) -> pl.DataFrame:
    base = raw.with_row_count("row_idx")
    base = base.with_columns(
        [
            _parse_event_ts_expr("tourney_date").alias("event_ts"),
            pl.col("tourney_id").cast(pl.Utf8).alias("tournament_id"),
            (
                pl.coalesce(pl.col("match_num").cast(pl.Utf8), pl.col("row_idx").cast(pl.Utf8))
            ).alias("_match_seq"),
        ]
    )
    base = base.with_columns(
        (pl.col("tournament_id") + pl.lit("-") + pl.col("_match_seq")).alias("match_id")
    )
    return base


def prepare_player_matches(raw: pl.DataFrame) -> pl.DataFrame:
    required = {"tourney_id", "tourney_date", "surface", "winner_id", "loser_id"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Colonnes indispensables manquantes pour les snapshots: {', '.join(missing)}")

    base = prepare_match_index(raw)
    base = base.with_columns(pl.col("surface").cast(pl.Utf8).str.to_titlecase().alias("surface"))

    def _col_or_null(column: str, alias: str, dtype: pl.DataType | None = None) -> pl.Expr:
        if column in base.columns:
            expr = pl.col(column)
        else:
            expr = pl.lit(None)
        if dtype is not None:
            expr = expr.cast(dtype, strict=False)
        return expr.alias(alias)

    def _player_view(prefix: str, opponent_prefix: str, is_winner: bool) -> pl.DataFrame:
        exprs = [
            pl.col("match_id"),
            pl.col("event_ts"),
            pl.col("surface"),
            pl.col("tournament_id"),
            _col_or_null(f"{prefix}_id", "player_id", pl.Utf8),
            _col_or_null(f"{opponent_prefix}_id", "opponent_id", pl.Utf8),
            pl.lit(is_winner).alias("is_winner"),
            _col_or_null(f"{prefix}_ace", "player_aces", pl.Float64),
            _col_or_null(f"{prefix}_df", "player_double_faults", pl.Float64),
            _col_or_null(f"{prefix}_svpt", "player_svpt", pl.Float64),
            _col_or_null(f"{prefix}_1stIn", "player_first_in", pl.Float64),
            _col_or_null(f"{prefix}_1stWon", "player_first_won", pl.Float64),
            _col_or_null(f"{prefix}_2ndWon", "player_second_won", pl.Float64),
            _col_or_null(f"{prefix}_bpSaved", "player_bp_saved", pl.Float64),
            _col_or_null(f"{prefix}_bpFaced", "player_bp_faced", pl.Float64),
            _col_or_null(f"{opponent_prefix}_svpt", "opponent_svpt", pl.Float64),
            _col_or_null(f"{opponent_prefix}_1stWon", "opponent_first_won", pl.Float64),
            _col_or_null(f"{opponent_prefix}_2ndWon", "opponent_second_won", pl.Float64),
            _col_or_null(f"{opponent_prefix}_bpSaved", "opponent_bp_saved", pl.Float64),
            _col_or_null(f"{opponent_prefix}_bpFaced", "opponent_bp_faced", pl.Float64),
            _col_or_null("minutes", "match_minutes", pl.Float64),
        ]
        return base.select(exprs)

    winner_view = _player_view("winner", "loser", True)
    loser_view = _player_view("loser", "winner", False)

    players = pl.concat([winner_view, loser_view], how="vertical", rechunk=True)
    players = players.filter(pl.col("player_id").is_not_null())
    players = players.sort(["player_id", "surface", "event_ts"])

    players = players.with_columns(
        [
            (pl.col("player_first_won").fill_null(0) + pl.col("player_second_won").fill_null(0)).alias("serve_points_won"),
            pl.col("player_svpt").fill_null(0).alias("serve_points_played"),
            pl.col("opponent_svpt").fill_null(0).alias("return_points_played"),
            (
                pl.col("opponent_svpt").fill_null(0)
                - (pl.col("opponent_first_won").fill_null(0) + pl.col("opponent_second_won").fill_null(0))
            ).clip_min(0).alias("return_points_won"),
        ]
    )

    players = players.with_columns(
        [
            pl.when(pl.col("serve_points_played") > 0)
            .then(pl.col("serve_points_won") / pl.col("serve_points_played"))
            .otherwise(None)
            .alias("serve_points_won_pct"),
            pl.when(pl.col("return_points_played") > 0)
            .then(pl.col("return_points_won") / pl.col("return_points_played"))
            .otherwise(None)
            .alias("return_points_won_pct"),
            pl.when(pl.col("player_bp_faced") > 0)
            .then(pl.col("player_bp_saved") / pl.col("player_bp_faced"))
            .otherwise(1.0)
            .alias("hold_pct_proxy"),
            pl.when(pl.col("opponent_bp_faced") > 0)
            .then((pl.col("opponent_bp_faced") - pl.col("opponent_bp_saved")) / pl.col("opponent_bp_faced"))
            .otherwise(0.0)
            .alias("break_pct_proxy"),
            pl.when(pl.col("player_svpt") > 0)
            .then(pl.col("player_aces") / pl.col("player_svpt"))
            .otherwise(None)
            .alias("aces_per_svpt"),
            pl.when(pl.col("player_svpt") > 0)
            .then(pl.col("player_double_faults") / pl.col("player_svpt"))
            .otherwise(None)
            .alias("double_faults_per_svpt"),
        ]
    )

    return players


def prepare_match_pairs(raw: pl.DataFrame) -> pl.DataFrame:
    base = prepare_match_index(raw)
    cols = {
        "player_a_id": "winner_id",
        "player_b_id": "loser_id",
    }
    exprs = [pl.col("match_id"), pl.col("event_ts"), pl.col("surface").cast(pl.Utf8).str.to_titlecase().alias("surface")]
    for alias, src in cols.items():
        if src in base.columns:
            exprs.append(pl.col(src).cast(pl.Utf8).alias(alias))
        else:
            exprs.append(pl.lit(None).alias(alias))
    return base.select(exprs)
