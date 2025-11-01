"""Wrappers autour de feast.get_historical_features."""

from __future__ import annotations

from feast import FeatureStore

from src.utils.config import load_settings


def get_training_dataframe(entities_df, store_path: str | None = None, feature_service: str = "total_games_training_service"):
    settings = load_settings()
    repo_path = store_path or settings["paths"]["feature_repo"]
    store = FeatureStore(repo_path=repo_path)
    return store.get_historical_features(entity_df=entities_df, features=[feature_service]).to_df()
