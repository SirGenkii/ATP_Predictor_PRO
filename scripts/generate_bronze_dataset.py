#!/usr/bin/env python3

"""Generate the bronze dataset from the TML database repository."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
import sys
from typing import Iterable

import pandas as pd


def _resolve_project_root() -> Path:
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "src").exists():
            return parent
    raise RuntimeError("Could not locate project root containing 'src/' directory")


PROJECT_ROOT = _resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_settings  # noqa: E402
from src.bronze.tml_repo import (  # noqa: E402
    changed_csvs,
    dedupe,
    ensure_repo,
    list_year_files,
    normalize_types,
    read_csv_from_repo,
    update_repo,
    upsert,
)
from src.bronze.flashscore import (  # noqa: E402
    FlashscoreEnrichmentResult,
    enrich_with_flashscore_dates,
)
from src.bronze.odds.tennisdata import merge_odds_onto_bronze  # noqa: E402


LOGGER = logging.getLogger("bronze_generation")

SETTINGS = load_settings()
BRONZE_CFG = SETTINGS.get("bronze_ingest", {})

RESULT_BRONZE_DATA_DIR = PROJECT_ROOT / BRONZE_CFG.get("output_dir", "data/bronze")
TML_REPO_DIR = BRONZE_CFG.get("tml_repo_dir", ".cache/tennis_atp")
TML_REPO_DIR = str((PROJECT_ROOT / TML_REPO_DIR).resolve())
TML_REPO_URL = BRONZE_CFG.get("tml_repo_url", "https://github.com/JeffSackmann/tennis_atp.git")
TML_STATE_FILE = str((PROJECT_ROOT / BRONZE_CFG.get("state_file", ".cache/bronze_state.txt")).resolve())
ODDS_DEBUG_DIR = PROJECT_ROOT / BRONZE_CFG.get("odds_debug_dir", "data/bronze/odds_debug")
FIRST_DATASET_YEAR = int(BRONZE_CFG.get("first_year", 1990))


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def _load_years(year_files: Iterable[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for rel_path in year_files:
        df = normalize_types(read_csv_from_repo(TML_REPO_DIR, rel_path))
        LOGGER.debug("Loaded %s rows from %s", len(df), rel_path)
        frames.append(df)
    if not frames:
        LOGGER.warning("No yearly CSV files found at %s", TML_REPO_DIR)
        return pd.DataFrame()
    base = pd.concat(frames, ignore_index=True)
    LOGGER.info("Base dataset: %s rows × %s cols", *base.shape)
    return base


def _load_ongoing() -> pd.DataFrame:
    try:
        df = normalize_types(read_csv_from_repo(TML_REPO_DIR, "ongoing_tourneys.csv"))
        LOGGER.info("Ongoing dataset: %s rows", len(df))
        return df
    except FileNotFoundError:
        LOGGER.info("No ongoing_tourneys.csv present → skipping upsert stage")
        return pd.DataFrame()


def generate_bronze_dataset(
    *,
    first_year: int,
    output_dir: Path,
    timestamp_format: str,
    force_state_reset: bool,
) -> Path:
    repo = ensure_repo(TML_REPO_DIR, TML_REPO_URL)

    state_file = Path(TML_STATE_FILE)
    previous_ingested = None
    if not force_state_reset and state_file.exists():
        previous_ingested = state_file.read_text().strip() or None
        LOGGER.debug("Previous ingested commit: %s", previous_ingested)

    old_sha, new_sha = update_repo(repo)
    LOGGER.info("Repository updated: %s → %s", old_sha, new_sha)

    changed = changed_csvs(repo, old_sha=previous_ingested, new_sha=new_sha)
    if changed:
        LOGGER.info("CSV files changed since last ingestion: %s", ", ".join(changed))
    else:
        LOGGER.info("No CSV changes detected since last ingestion")

    year_files = list_year_files(TML_REPO_DIR, first_year)
    LOGGER.debug("Selected %d yearly CSV files (>= %s)", len(year_files), first_year)
    base = _load_years(year_files)

    ongoing = _load_ongoing()

    merged = base
    if not ongoing.empty:
        key_cols = ["tourney_id", "match_num", "winner_id", "loser_id", "score"]
        available_keys = [c for c in key_cols if c in merged.columns]
        missing = sorted(set(key_cols) - set(available_keys))
        if missing:
            LOGGER.warning(
                "Missing key columns for upsert/dedupe: %s", ", ".join(missing)
            )
        if available_keys:
            merged = upsert(merged, ongoing, key_cols=available_keys)
            merged = dedupe(merged, key_cols=available_keys)
        else:
            LOGGER.warning("Falling back to direct concatenation with ongoing data")
            merged = pd.concat([merged, ongoing], ignore_index=True)
    else:
        LOGGER.debug("Ongoing dataset empty; skipping upsert stage")

    LOGGER.info("Merged dataset: %s rows × %s cols", *merged.shape)
    if "tourney_date" in merged.columns:
        na_count = merged["tourney_date"].isna().sum()
        LOGGER.debug("tourney_date missing values: %s", na_count)

    stat_cols = [
        "w_ace",
        "w_df",
        "w_svpt",
        "w_1stIn",
        "l_ace",
        "l_df",
        "l_svpt",
        "l_1stIn",
    ]
    available_stats = [col for col in stat_cols if col in merged.columns]
    if available_stats:
        before_drop = len(merged)
        merged = merged.dropna(subset=available_stats, how="any")
        dropped = before_drop - len(merged)
        if dropped > 0:
            LOGGER.info("Dropped %s rows without baseline stats (%s).", dropped, ", ".join(available_stats))
    else:
        LOGGER.warning("No baseline stat columns found when attempting to filter rows.")

    enrichment_result: FlashscoreEnrichmentResult | None = None
    try:
        enrichment_result = enrich_with_flashscore_dates(merged)
    except FileNotFoundError:
        LOGGER.warning("Flashscore match CSV not found → skipping match-date enrichment.")
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Flashscore match-date enrichment failed: %s", exc)
    else:
        merged = enrichment_result.dataframe
        LOGGER.info(
            "Flashscore enrichment summary: %s",
            ", ".join(f"{k}={v}" for k, v in enrichment_result.summary.items()),
        )

    # --- Enrich with tennis-data odds (historical) ---
    merged_odds = merged
    odds_unmatched = None

    timestamp = datetime.now().strftime(timestamp_format)
    output_path = output_dir / f"bronze_results_{timestamp}.csv"

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_odds.to_csv(output_path, index=False)
    LOGGER.info("Saved bronze dataset to %s", output_path)

    if enrichment_result is not None and not enrichment_result.unmatched.empty:
        unmatched_path = output_dir / f"flashscore_unmatched_{timestamp}.csv"
        enrichment_result.unmatched.to_csv(unmatched_path, index=False)
        LOGGER.info("Wrote %s unmatched Flashscore rows to %s", len(enrichment_result.unmatched), unmatched_path)
    if odds_unmatched is not None and not odds_unmatched.empty:
        debug_dir = Path(ODDS_DEBUG_DIR)
        debug_dir.mkdir(parents=True, exist_ok=True)
        unmatched_path = debug_dir / f"tennisdata_unmatched_odds_{timestamp}.csv"
        odds_unmatched.to_csv(unmatched_path, index=False)
        LOGGER.info(
            "Wrote %s unmatched tennis-data odds rows to %s",
            len(odds_unmatched),
            unmatched_path,
        )

    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(new_sha or "")
    LOGGER.info("Updated state file: %s", state_file)

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(RESULT_BRONZE_DATA_DIR),
        help="Destination directory for the bronze CSV",
    )
    parser.add_argument(
        "--first-year",
        type=int,
        default=FIRST_DATASET_YEAR,
        help="First season to ingest from the TML repository",
    )
    parser.add_argument(
        "--timestamp-format",
        default="%Y-%m-%d_%H-%M-%S",
        help="strftime format used in the output filename",
    )
    parser.add_argument(
        "--force-state-reset",
        action="store_true",
        help="Ignore the last ingested commit pointer before diffing",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    try:
        output = generate_bronze_dataset(
            first_year=args.first_year,
            output_dir=args.output_dir,
            timestamp_format=args.timestamp_format,
            force_state_reset=args.force_state_reset,
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Bronze dataset generation failed: %s", exc)
        raise SystemExit(1) from exc

    LOGGER.info("Bronze dataset ready: %s", output)


if __name__ == "__main__":
    main()
