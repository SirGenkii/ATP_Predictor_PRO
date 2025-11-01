"""Utilitaires de résolution de chemins dans le data lake local."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable


BRONZE_FILENAME_PATTERN = "bronze_results_"


def resolve_latest_file(directory: Path, patterns: Iterable[str]) -> Path:
    """Retourne le fichier le plus récent correspondant à l'une des patterns."""
    for pattern in patterns:
        candidates = sorted(directory.glob(pattern))
        if candidates:
            return candidates[-1]
    raise FileNotFoundError(
        f"Aucun fichier correspondant à {', '.join(patterns)} dans {directory}"
    )


def resolve_bronze_results(directory: Path) -> Path:
    """Cherche un parquet dédié ou le dernier CSV bronze_results_*."""
    parquet_path = directory / "tournaments.parquet"
    if parquet_path.exists():
        return parquet_path
    return resolve_latest_file(directory, [f"{BRONZE_FILENAME_PATTERN}*.csv"])
