#!/usr/bin/env python3

"""CLI helper to attach OddsPortal odds to a bronze dataset snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_settings
from src.bronze.utils import load_latest_bronze
from src.bronze.odds.oddsportal import merge_oddsportal_onto_bronze

SETTINGS = load_settings()
BRONZE_CFG = SETTINGS.get("bronze_ingest", {})
ODDS_CFG = SETTINGS.get("odds", {})

RESULT_BRONZE_DATA_DIR = (PROJECT_ROOT / BRONZE_CFG.get("output_dir", "data/bronze")).resolve()
ODDS_DEBUG_DIR = (PROJECT_ROOT / BRONZE_CFG.get("odds_debug_dir", "data/bronze/odds_debug")).resolve()
ODDS_ODDSPORTAL_DIR = (PROJECT_ROOT / ODDS_CFG.get("oddsportal_dir", "data/bronze/odds/oddsportal")).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Enrich bronze dataset with OddsPortal odds")
    parser.add_argument(
        "--bronze-file",
        type=Path,
        default=None,
        help="Path to a bronze_results_*.csv. If omitted, load latest from bronze-dir.",
    )
    parser.add_argument(
        "--bronze-dir",
        type=Path,
        default=Path(RESULT_BRONZE_DATA_DIR),
        help="Directory containing bronze_results_*.csv files (used when --bronze-file omitted).",
    )
    parser.add_argument(
        "--odds-dir",
        type=Path,
        default=Path(ODDS_ODDSPORTAL_DIR),
        help="Root directory for scraped OddsPortal odds (default config.ODDS_ODDSPORTAL_DIR).",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Optional run sub-directory (e.g. '2025-10-25_22-12-38/atp'). "
        "Resolved relative to --odds-dir unless absolute.",
    )
    parser.add_argument(
        "--sport",
        type=str,
        default="atp",
        help="Sport folder to load within the run directory (default: atp).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Target CSV path. Defaults to bronze_dir/bronze_results_with_oddsportal_{timestamp}.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.bronze_file is None:
        bronze_df, bronze_path = load_latest_bronze(Path(args.bronze_dir))
    else:
        bronze_path = Path(args.bronze_file)
        bronze_df = pd.read_csv(bronze_path)

    merged, summary, unmatched_bronze, unmatched_odds = merge_oddsportal_onto_bronze(
        bronze_df,
        base_dir=args.odds_dir,
        run_dir=args.run_dir,
        sport=args.sport,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.output is None:
        output_path = Path(args.bronze_dir) / f"bronze_results_with_oddsportal_{timestamp}.csv"
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    merged.to_csv(output_path, index=False)

    debug_dir = Path(ODDS_DEBUG_DIR)
    debug_dir.mkdir(parents=True, exist_ok=True)

    unmatched_bronze_path = debug_dir / f"oddsportal_unmatched_bronze_{timestamp}.csv"
    unmatched_portal_path = debug_dir / f"oddsportal_unmatched_source_{timestamp}.csv"

    unmatched_bronze.to_csv(unmatched_bronze_path, index=False)
    unmatched_odds.to_csv(unmatched_portal_path, index=False)

    print(f"Bronze source: {bronze_path}")
    print(f"Saved enriched bronze with OddsPortal odds to: {output_path}")
    print(f"Unmatched bronze rows: {len(unmatched_bronze)} -> {unmatched_bronze_path}")
    print(f"Unmatched OddsPortal matches: {len(unmatched_odds)} -> {unmatched_portal_path}")
    print(f"Summary: attempted={summary.attempted}, matched={summary.matched}, unmatched={summary.unmatched}")

    if not unmatched_odds.empty:
        agg = (
            unmatched_odds.groupby(["year_src", "tournament_slug"], dropna=False)
            .size()
            .reset_index(name="unmatched_matches")
            .sort_values(by=["unmatched_matches", "year_src", "tournament_slug"], ascending=[False, True, True])
        )
        print("Top unmatched OddsPortal tourney-year pairs:")
        for _, row in agg.head(10).iterrows():
            year = row["year_src"]
            slug = row["tournament_slug"] or "<unknown>"
            count = row["unmatched_matches"]
            print(f"  - {year} / {slug}: {count}")


if __name__ == "__main__":
    main()
