"""Helpers génériques pour la couche bronze (fichiers locaux)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd

from src.utils.paths import resolve_latest_file

BRONZE_PATTERN = "bronze_results_*.csv"


def load_latest_bronze(bronze_dir: Path, patterns: Iterable[str] | None = None) -> Tuple[pd.DataFrame, Path]:
    """Charge le fichier bronze le plus récent éligible."""
    bronze_dir = Path(bronze_dir)
    candidate_patterns = list(patterns) if patterns else [BRONZE_PATTERN]
    path = resolve_latest_file(bronze_dir, candidate_patterns)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    return df, path
