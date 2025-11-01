"""Flow Prefect pour la prédiction pré-match du total de jeux."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from prefect import flow, get_run_logger, task

from src.feast_io.online import fetch_online_features
from src.modeling.infer import load_production_model, predict_total_games as infer_total_games
from src.utils.config import load_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@task
def resolve_request(request: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise la requête entrante (joueurs, tournoi, surface)."""
    if "match_id" not in request:
        raise ValueError("'match_id' est obligatoire pour la requête pré-match")
    ctx = {
        "match_id": request["match_id"],
        "player_a_id": request.get("player_a_id"),
        "player_b_id": request.get("player_b_id"),
        "surface": request.get("surface"),
    }
    return ctx


@task
def fetch_features(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Récupère les features via Feast (avec fallback silencieux)."""
    logger = get_run_logger()
    entities = {"match_id": ctx["match_id"]}
    if ctx.get("player_a_id") is not None:
        entities.setdefault("player_id", ctx["player_a_id"])
    try:
        features = fetch_online_features(entities)
        logger.info("Features Feast récupérées pour match %s", ctx["match_id"])
        return features
    except Exception as exc:  # noqa: BLE001
        logger.warning("Feast indisponible pour match %s: %s", ctx["match_id"], exc)
        return {"features": None}


@task
def predict_total_games(feats: Dict[str, Any]) -> Dict[str, Any]:
    """Charge le modèle depuis MLflow et renvoie la PMF totale."""
    logger = get_run_logger()
    settings = load_settings()
    model_name = settings.get("model", {}).get("registry_name", "tennis_total_nb")
    try:
        model = load_production_model(model_name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Impossible de charger le modèle '%s': %s", model_name, exc)
        return {"pmf": [], "cdf": [], "raw_features": feats}

    feature_vector = feats.get("features")
    if not feature_vector:
        logger.warning("Aucune feature numérique fournie pour la prédiction")
        return {"pmf": [], "cdf": [], "raw_features": feats}

    try:
        pmf = infer_total_games(model, feature_vector)
    except Exception as exc:  # noqa: BLE001
        logger.error("Erreur pendant l'inférence: %s", exc)
        raise

    return {"pmf": pmf, "cdf": [], "raw_features": feats}


@flow
def prematch_predict(request: Dict[str, Any]) -> Dict[str, Any]:
    ctx = resolve_request(request)
    feats = fetch_features(ctx)
    return predict_total_games(feats)


if __name__ == "__main__":
    prematch_predict({"match_id": "demo-match"})
