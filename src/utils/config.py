"""Chargement centralisé de la configuration YAML du projet."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "settings.yaml"


@lru_cache(maxsize=1)
def load_settings(config_path: Path | None = None) -> Mapping[str, Any]:
    """Charge le fichier YAML en mémoire (mise en cache)."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def refresh_settings(config_path: Path | None = None) -> Mapping[str, Any]:
    """Vide le cache et recharge le YAML (utile en mode notebook)."""
    load_settings.cache_clear()  # type: ignore[attr-defined]
    return load_settings(config_path)


settings = load_settings()
