"""Sources de données Feast (parquet / DuckDB)."""

from pathlib import Path

from feast import FileSource

from src.utils.config import load_settings

settings = load_settings()
gold_root = Path(settings["paths"]["gold"])

player_snapshots = FileSource(
    path=str(gold_root / "player_surface_snapshots.parquet"),
    timestamp_field="event_ts",
    created_timestamp_column="created_ts",
)

match_features = FileSource(
    path=str(gold_root / "match_features.parquet"),
    timestamp_field="event_ts",
    created_timestamp_column="created_ts",
)

# Source par défaut pour les caractéristiques tournois
# (sera alimentée par src.dim.tournaments_build)
tournament_dim = FileSource(
    path=str(gold_root / "tournaments_dim.parquet"),
    timestamp_field="valid_from",
    created_timestamp_column="created_ts",
)
