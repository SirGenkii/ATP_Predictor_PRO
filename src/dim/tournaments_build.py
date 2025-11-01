"""Construction de la dimension tournois (SCD2) à partir des sources bronze."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, List

import polars as pl

from src.dim.tournaments_schema import TournamentSchema
from src.utils.config import load_settings
from src.utils.paths import resolve_bronze_results
from src.utils.quality import validate


LOGGER = logging.getLogger("tournaments_build")


def _configure_logger() -> None:
    if LOGGER.handlers:
        return
    settings = load_settings()
    logs_root = Path(settings["paths"].get("logs", "logs"))
    if not logs_root.is_absolute():
        project_root = Path(settings["paths"].get("project_root", "."))
        logs_root = (project_root / logs_root).resolve()
    logs_root.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(logs_root / "tournaments_build.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


_configure_logger()


def _parse_yyyymmdd_expr(column: str) -> pl.Expr:
    """Expression Polars convertissant YYYYMMDD (str|int) en datetime naïf."""
    return (
        pl.col(column)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.strptime(pl.Datetime, format="%Y%m%d", strict=False)
    )


def _ensure_column(df: pl.DataFrame, name: str, dtype: pl.DataType, default: Any = None) -> pl.DataFrame:
    if name in df.columns:
        return df
    if default is None:
        expr = pl.lit(None, dtype=dtype).alias(name)
    else:
        expr = pl.lit(default).cast(dtype).alias(name)
    return df.with_columns(expr)


def _resolve_bronze_file(bronze_dir: Path) -> Path:
    parquet_path = bronze_dir / "tournaments.parquet"
    if parquet_path.exists():
        return parquet_path
    return resolve_bronze_results(bronze_dir)


def _load_bronze_dataset() -> pl.DataFrame:
    settings = load_settings()
    bronze_dir = Path(settings["paths"]["bronze"]).resolve()
    source_path = _resolve_bronze_file(bronze_dir)
    LOGGER.info("Loading bronze tournaments from %s", source_path)
    if source_path.suffix == ".parquet":
        df = pl.read_parquet(source_path)
    else:
        df = pl.read_csv(source_path, try_parse_dates=True)

    required_cols = {"tourney_id", "tourney_name", "tourney_level", "surface", "tourney_date"}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Colonnes manquantes dans le bronze pour les tournois: {', '.join(missing)}")

    df = _ensure_column(df, "match_date", pl.Utf8)
    df = _ensure_column(df, "draw_size", pl.Int64)
    df = _ensure_column(df, "best_of", pl.Int64)
    df = _ensure_column(df, "winner_seed", pl.Int64)
    df = _ensure_column(df, "winner_entry", pl.Utf8)
    df = _ensure_column(df, "loser_entry", pl.Utf8)

    df = df.with_columns(
        [
            pl.col("tourney_name").cast(pl.Utf8, strict=False).str.strip_chars().alias("tourney_name"),
            pl.col("tourney_level").cast(pl.Utf8, strict=False).str.strip_chars().alias("tourney_level"),
            pl.col("surface").cast(pl.Utf8, strict=False).str.strip_chars().alias("surface"),
            pl.col("match_date")
            .cast(pl.Utf8, strict=False)
            .str.strptime(pl.Datetime, strict=False)
            .alias("match_date_dt"),
            _parse_yyyymmdd_expr("tourney_date").alias("tourney_date_dt"),
        ]
    )
    return df


def _aggregate_tournaments(df: pl.DataFrame) -> pl.DataFrame:
    aggregated = df.group_by("tourney_id").agg(
        pl.col("tourney_name").drop_nulls().last().alias("tournament_name"),
        pl.col("tourney_level").drop_nulls().last().alias("level"),
        pl.col("surface").drop_nulls().last().alias("surface"),
        pl.col("draw_size").drop_nulls().max().alias("draw_size"),
        pl.col("best_of").drop_nulls().max().alias("best_of"),
        pl.col("match_date_dt").drop_nulls().min().alias("start_date"),
        pl.col("match_date_dt").drop_nulls().max().alias("end_date"),
        pl.col("tourney_date_dt").drop_nulls().min().alias("tourney_date"),
        pl.count().alias("match_count"),
        pl.col("winner_seed").drop_nulls().n_unique().alias("unique_seeds"),
    )

    aggregated = aggregated.with_columns(
        [
            pl.col("tournament_name").fill_null(""),
            pl.col("level").fill_null(""),
            pl.col("surface").fill_null("Unknown"),
        ]
    )

    aggregated = aggregated.with_columns(
        [
            pl.coalesce([pl.col("start_date"), pl.col("tourney_date")]).alias("start_date"),
            pl.coalesce([pl.col("end_date"), pl.col("tourney_date")]).alias("end_date"),
        ]
    )

    aggregated = aggregated.with_columns(
        [
            pl.col("start_date").fill_null(strategy="forward"),
            pl.col("end_date").fill_null(pl.col("start_date")),
        ]
    )

    return aggregated.drop("tourney_date", null_behavior="ignore")


def _infer_indoor() -> pl.Expr:
    surface = pl.col("surface").str.to_lowercase()
    return (
        pl.when(surface.str.contains("indoor", literal=True))
        .then(True)
        .when(surface.str.contains("carpet"))
        .then(True)
        .otherwise(False)
    )


def _apply_heuristics(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        [
            _infer_indoor().alias("indoor"),
            pl.col("draw_size").cast(pl.Int64),
            pl.col("best_of").cast(pl.Int64),
            pl.col("match_count").cast(pl.Int64),
            pl.col("unique_seeds").cast(pl.Int64),
            pl.col("start_date").cast(pl.Datetime),
            pl.col("end_date").cast(pl.Datetime),
        ]
    )
    df = df.with_columns(
        [
            pl.col("start_date").dt.year().alias("season"),
            pl.col("start_date").alias("event_ts"),
            pl.col("start_date").alias("valid_from"),
            pl.col("end_date").alias("valid_to"),
        ]
    )
    return df


def _parse_override_date(value: str | None) -> datetime | None:
    if value in (None, "", "null"):
        return None
    value = value.strip()
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        try:
            return datetime.strptime(value, "%Y%m%d")
        except ValueError as exc:  # noqa: BLE001
            raise ValueError(f"Format de date override invalide: {value}") from exc


def _cast_override_value(value: str, caster: Callable[[str], Any]) -> Any:
    return caster(value)


def _boolean_caster(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "oui"}


def apply_overrides(df: pl.DataFrame) -> pl.DataFrame:
    overrides_path = Path("configs/overrides/tournament_overrides.csv")
    if not overrides_path.exists():
        return df

    overrides = pl.read_csv(overrides_path, try_parse_dates=False)
    if overrides.is_empty():
        return df

    schema = df.schema
    updated = df
    for row in overrides.iter_rows(named=True):
        tournament_id = row.get("tournament_id")
        if not tournament_id:
            continue
        attribute = row.get("attribute")
        value = row.get("value")
        if not attribute or attribute not in schema:
            continue

        start = _parse_override_date(row.get("start_date"))
        end = _parse_override_date(row.get("end_date"))

        target_dtype = schema[attribute]
        if target_dtype == pl.Boolean:
            caster = _boolean_caster
        elif target_dtype in (pl.Int64, pl.Int32):
            caster = lambda x: int(float(x))
        elif target_dtype in (pl.Float64, pl.Float32):
            caster = float
        else:
            caster = lambda x: x

        casted_value = _cast_override_value(str(value), caster)

        condition = pl.col("tournament_id") == tournament_id
        if start is not None:
            condition &= pl.col("valid_from") >= pl.lit(start)
        if end is not None:
            condition &= pl.col("valid_from") <= pl.lit(end)

        updated = updated.with_columns(
            pl.when(condition)
            .then(pl.lit(casted_value).cast(target_dtype))
            .otherwise(pl.col(attribute))
            .alias(attribute)
        )

    return updated


def _export_missing_attributes(df: pl.DataFrame, settings: dict) -> None:
    watch_columns = ["draw_size", "best_of", "surface", "level"]
    todo_frames: List[pl.DataFrame] = []

    for column in watch_columns:
        missing = df.filter(pl.col(column).is_null()).select(
            "tournament_id",
            "tournament_name",
            "season",
            "level",
            "surface",
            "start_date",
            pl.lit(column).alias("missing_attribute"),
        )
        if not missing.is_empty():
            todo_frames.append(missing)

    output_path = Path(settings["paths"]["bronze"]).resolve() / "tournaments_overrides_todo.csv"
    if todo_frames:
        todo_df = pl.concat(todo_frames)
        todo_df.write_csv(output_path)
        LOGGER.info("Wrote %s pending overrides to %s", todo_df.height, output_path)
    elif output_path.exists():
        output_path.unlink()
        LOGGER.info("No pending overrides. Removed %s if it existed.", output_path)


def build_tournament_dim() -> pl.DataFrame:
    LOGGER.info("Building tournament dimension")
    settings = load_settings()

    raw_bronze = _load_bronze_dataset()
    aggregated = _aggregate_tournaments(raw_bronze)
    heuristics = _apply_heuristics(aggregated)
    overrides_applied = apply_overrides(heuristics)

    enriched = overrides_applied.with_columns(
        pl.lit(datetime.utcnow()).alias("created_ts")
    ).select(
        [
            pl.col("tourney_id").alias("tournament_id"),
            "tournament_name",
            pl.col("level").alias("level"),
            pl.col("surface").alias("surface"),
            "indoor",
            "draw_size",
            "best_of",
            "match_count",
            "unique_seeds",
            "start_date",
            "end_date",
            "season",
            "event_ts",
            "valid_from",
            "valid_to",
            "created_ts",
        ]
    )

    validate(enriched, TournamentSchema)

    gold_path = Path(settings["paths"]["gold"]).resolve() / "tournaments_dim.parquet"
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.write_parquet(gold_path)
    LOGGER.info("Wrote tournament dimension: %s rows to %s", enriched.height, gold_path)

    _export_missing_attributes(enriched, settings)

    return enriched


def main() -> None:
    build_tournament_dim()


if __name__ == "__main__":
    main()
