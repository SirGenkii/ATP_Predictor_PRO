"""Flow Prefect pour la chaîne offline bronze → gold → Feast."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from prefect import flow, get_run_logger, task

from src.dim.tournaments_build import build_tournament_dim
from src.features.matchup_features import build_matchup_features
from src.snapshots.player_surface_snapshots import build_player_snapshots
from src.utils.config import load_settings
from src.utils.matches import load_raw_matches

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@task
def ingest_bronze(run_cli: bool = False) -> Path | None:
    """Optionnellement lance le script d'ingestion bronze."""
    logger = get_run_logger()
    if not run_cli:
        logger.info("Ingestion bronze ignorée (run_cli=False)")
        return None
    script_path = PROJECT_ROOT / "scripts" / "generate_bronze_dataset.py"
    logger.info("Exécution du script bronze: %s", script_path)
    result = subprocess.run([sys.executable, str(script_path)], cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"Script bronze échoué avec code {result.returncode}")
    return script_path


@task
def build_gold_tables() -> dict[str, object]:
    """Construit les dimensions, snapshots et features gold."""
    logger = get_run_logger()
    tournaments = build_tournament_dim()
    logger.info("Dimension tournois: %s lignes", getattr(tournaments, "height", len(tournaments)))

    raw_matches = load_raw_matches()
    logger.info("Matches chargés: %s lignes", getattr(raw_matches, "height", len(raw_matches)))

    snapshots = build_player_snapshots(raw_matches)
    logger.info("Snapshots générés: %s lignes", getattr(snapshots, "height", len(snapshots)))

    features = build_matchup_features(matches=raw_matches, snapshots=snapshots)
    logger.info("Features match-up générées: %s lignes", getattr(features, "height", len(features)))

    return {
        "tournaments": tournaments,
        "snapshots": snapshots,
        "features": features,
    }


@task
def materialize_feast_task(enable: bool = False) -> None:
    """Optionnellement matérialise les features dans Feast."""
    logger = get_run_logger()
    if not enable:
        logger.info("Matérialisation Feast ignorée (enable=False)")
        return
    settings = load_settings()
    repo_path = PROJECT_ROOT / settings["paths"]["feature_repo"]
    repo_path = repo_path.resolve()
    logger.info("Matérialisation Feast depuis %s", repo_path)
    cmd = [
        "feast",
        "-c",
        str(repo_path),
        "materialize-incremental",
        datetime.utcnow().isoformat(timespec="seconds") + "Z",
    ]
    env = os.environ.copy()
    env.setdefault("FEAST_HOME", str((PROJECT_ROOT / settings["paths"].get("feast_store", "data/feast")).resolve()))
    try:
        subprocess.run(cmd, check=True, cwd=repo_path, env=env)
    except FileNotFoundError:
        logger.warning("CLI Feast introuvable. Etape ignorée.")
    except subprocess.CalledProcessError as exc:
        logger.error("Feast materialize a échoué: %s", exc)
        raise


@flow
def offline_daily(run_bronze: bool = False, materialize_feast: bool = False) -> dict[str, object]:
    """Flow principal offline.

    Args:
        run_bronze: lance le script d'ingestion bronze avant les étapes gold.
        materialize_feast: exécute `feast materialize-incremental` en fin de flow.
    """

    ingest_bronze(run_bronze)
    gold_state = build_gold_tables()
    materialize_feast_task(materialize_feast)
    return gold_state


if __name__ == "__main__":
    offline_daily()
