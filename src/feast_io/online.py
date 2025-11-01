"""Wrappers pour get_online_features."""

from __future__ import annotations

from feast import FeatureStore

from src.utils.config import load_settings


def fetch_online_features(entities: dict, store_path: str | None = None, feature_service: str = "total_games_training_service"):
    settings = load_settings()
    repo_path = store_path or settings["paths"]["feature_repo"]
    store = FeatureStore(repo_path=repo_path)
    return store.get_online_features(features=[feature_service], entity_rows=[entities]).to_dict()
