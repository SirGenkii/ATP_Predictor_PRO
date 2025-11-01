#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_settings
from src.bronze.utils import load_latest_bronze
from src.bronze.odds.tennisdata import merge_odds_onto_bronze

SETTINGS = load_settings()
BRONZE_CFG = SETTINGS.get("bronze_ingest", {})
ODDS_CFG = SETTINGS.get("odds", {})

RESULT_BRONZE_DATA_DIR = (PROJECT_ROOT / BRONZE_CFG.get("output_dir", "data/bronze")).resolve()
ODDS_DEBUG_DIR = (PROJECT_ROOT / BRONZE_CFG.get("odds_debug_dir", "data/bronze/odds_debug")).resolve()
ODDS_TENNISDATA_DIR = (PROJECT_ROOT / ODDS_CFG.get("tennisdata_dir", "data/bronze/odds/tennisdata")).resolve()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Enrich bronze dataset with tennis-data odds")
    p.add_argument("--bronze-file", type=Path, default=None, help="Path to a bronze_results_*.csv. If omitted, load latest from config dir.")
    p.add_argument("--bronze-dir", type=Path, default=Path(RESULT_BRONZE_DATA_DIR), help="Directory to search latest bronze if --bronze-file not set.")
    p.add_argument("--odds-dir", type=Path, default=Path(ODDS_TENNISDATA_DIR), help="Directory containing tennis-data Excel files.")
    p.add_argument("--output", type=Path, default=None, help="Target CSV path. Defaults to bronze_dir/bronze_results_with_odds_{timestamp}.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.bronze_file is None:
        bronze_df, bronze_path = load_latest_bronze(Path(args.bronze_dir))
    else:
        bronze_path = Path(args.bronze_file)
        bronze_df = pd.read_csv(bronze_path)

    enriched, summary, unmatched = merge_odds_onto_bronze(bronze_df, local_dir=args.odds_dir)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.output is None:
        out = Path(args.bronze_dir) / f"bronze_results_with_odds_{ts}.csv"
    else:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)

    # Keep only mean columns
    drop_cols = [
        c for c in enriched.columns
        if (c.startswith("WINNER_ODDS_") or c.startswith("LOSER_ODDS_")) and not c.endswith("_MEAN")
    ]
    if drop_cols:
        enriched = enriched.drop(columns=drop_cols)
    enriched.to_csv(out, index=False)

    # Also save unmatched snapshot for inspection
    debug_dir = Path(ODDS_DEBUG_DIR)
    debug_dir.mkdir(parents=True, exist_ok=True)
    unmatched_path = debug_dir / f"tennisdata_unmatched_odds_{ts}.csv"
    unmatched.to_csv(unmatched_path, index=False)
    
    print(f"Saved enriched bronze with odds to: {out}")
    print(f"Unmatched rows without odds: {len(unmatched)} → {unmatched_path}")
    print(f"Summary: attempted={summary.attempted}, matched={summary.matched}, unmatched={summary.unmatched}")


if __name__ == "__main__":
    main()
