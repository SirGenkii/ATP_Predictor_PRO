"""Ingestion and matching of historical odds scraped from oddsportal.com.

Dataset layout (as provided by the user scraper):
    data/raw/odds_oddsportal/<timestamp>/<sport>/<tournament_slug>/<year>.csv

CSV schema:
    date,home_team,away_team,home_score,away_score,home_odds,away_odds,sport,tournament,season

We normalise these files to mirror the keying strategy used with tennis-data.co.uk:
    - Canonical strings for tournament slug and display name.
    - Winner/loser orientation resolved from the (home_score, away_score) pair.
    - Surname-based keys so that formats like "Kokkinakis T." match bronze "Thanasi Kokkinakis".
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

from src.utils.config import load_settings
from src.bronze.odds.tennisdata import (  # reuse canonicalisation helpers
    OddsMergeSummary,
    _canon_text,
    _prepare_bronze_keys,
    _surname_from_tennisdata,
)

SETTINGS = load_settings()
BRONZE_CFG = SETTINGS.get("bronze_ingest", {})
ODDS_CFG = SETTINGS.get("odds", {})

ODDS_DEBUG_DIR = (PROJECT_ROOT / BRONZE_CFG.get("odds_debug_dir", "data/bronze/odds_debug")).resolve()
ODDS_ODDSPORTAL_DIR = (PROJECT_ROOT / ODDS_CFG.get("oddsportal_dir", "data/bronze/odds/oddsportal")).resolve()

# ----------------------------
# Loading helpers
# ----------------------------


def _resolve_source_dir(
    base_dir: Path | str = ODDS_ODDSPORTAL_DIR,
    *,
    run_dir: Optional[Path | str] = None,
    sport: Optional[str] = "atp",
) -> Path:
    """Resolve the directory containing tournament sub-folders with CSV odds.

    The scraper stores data under: base/<run>/<sport>/<tournament>/<year>.csv
    This helper accepts flexible inputs:
        - base_dir = repo root (config ODDS_ODDSPORTAL_DIR), pick latest run.
        - run_dir  = explicit timestamp directory (absolute or relative to base).
        - base_dir/run_dir already points to the sport folder, in which case we keep it.
    """
    base_path = Path(base_dir)

    if run_dir:
        run_path = Path(run_dir)
        if not run_path.is_absolute():
            run_path = base_path / run_path
    else:
        run_path = base_path

    # If the provided path already contains CSV files two levels deep, keep it.
    if run_path.is_dir():
        has_direct_csv = any(run_path.glob("*.csv")) or any(run_path.glob("*/*.csv"))
        if has_direct_csv:
            return run_path

    # Otherwise, if a sport sub-directory exists, use it
    if sport:
        sport_candidate = run_path / sport
        if sport_candidate.is_dir():
            return sport_candidate

    # Fallback: locate the most recent timestamp directory inside run_path
    if run_path.is_dir():
        run_candidates = sorted([p for p in run_path.iterdir() if p.is_dir()], key=lambda p: p.name)
        if run_candidates:
            latest = run_candidates[-1]
            if sport:
                sport_candidate = latest / sport
                if sport_candidate.is_dir():
                    return sport_candidate
            return latest

    raise FileNotFoundError(
        f"Could not resolve oddsportal data directory from base={base_dir!s}, run={run_dir!s}, sport={sport!s}"
    )


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _normalise_oddsportal_frame(
    df_raw: pd.DataFrame,
    *,
    tournament_slug: str,
    sport: Optional[str],
    source_path: Path,
) -> pd.DataFrame:
    """Return a normalised dataframe with canonical keys and odds columns."""
    if df_raw.empty:
        return pd.DataFrame()

    df = df_raw.copy()

    # Standardise expected columns
    expected = [
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_odds",
        "away_odds",
        "sport",
        "tournament",
        "season",
    ]
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"OddsPortal file {source_path} is missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")

    df["home_score_val"] = _safe_numeric(df["home_score"])
    df["away_score_val"] = _safe_numeric(df["away_score"])
    df["home_odds_val"] = _safe_numeric(df["home_odds"])
    df["away_odds_val"] = _safe_numeric(df["away_odds"])

    home_wins_initial = df["home_score_val"] > df["away_score_val"]
    away_wins_initial = df["away_score_val"] > df["home_score_val"]

    known_mask = home_wins_initial | away_wins_initial
    if not known_mask.all():
        df = df.loc[known_mask].copy()

    home_wins = df["home_score_val"] > df["away_score_val"]
    away_wins = df["away_score_val"] > df["home_score_val"]

    df["winner_name_src"] = df["home_team"].where(home_wins, df["away_team"])
    df["loser_name_src"] = df["away_team"].where(home_wins, df["home_team"])

    df["WINNER_ODDS_OP"] = df["home_odds_val"].where(home_wins, df["away_odds_val"])
    df["LOSER_ODDS_OP"] = df["away_odds_val"].where(home_wins, df["home_odds_val"])

    # Canonical keys
    df["year_src"] = df["season"].fillna(df["date"].dt.year).astype("Int64")
    df["tourney_key_tournament"] = df["tournament"].apply(_canon_text)
    df["tourney_key_slug"] = _canon_text(tournament_slug)

    df["win_surname_key_src"] = df["winner_name_src"].apply(_surname_from_tennisdata)
    df["los_surname_key_src"] = df["loser_name_src"].apply(_surname_from_tennisdata)

    df["tournament_slug"] = tournament_slug
    if sport:
        df["sport_scraped"] = sport
    df["source_path"] = str(source_path)

    # Build a readable identifier to assist with downstream debugging
    def _match_id(row: pd.Series) -> str:
        parts = [
            str(row.get("year_src") or ""),
            tournament_slug,
            str(row.get("home_team") or ""),
            str(row.get("away_team") or ""),
        ]
        return _canon_text(" ".join(parts))

    df["oddsportal_match_id"] = df.apply(_match_id, axis=1)

    keep_cols = {
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_score_val",
        "away_score_val",
        "home_odds",
        "away_odds",
        "winner_name_src",
        "loser_name_src",
        "tournament",
        "tournament_slug",
        "sport",
        "sport_scraped",
        "season",
        "year_src",
        "tourney_key_tournament",
        "tourney_key_slug",
        "win_surname_key_src",
        "los_surname_key_src",
        "WINNER_ODDS_OP",
        "LOSER_ODDS_OP",
        "source_path",
        "oddsportal_match_id",
    }

    existing_keep = [col for col in keep_cols if col in df.columns]

    return df[existing_keep].copy()


def load_oddsportal_odds(
    base_dir: Path | str = ODDS_ODDSPORTAL_DIR,
    *,
    run_dir: Optional[Path | str] = None,
    sport: Optional[str] = "atp",
) -> pd.DataFrame:
    """Load and normalise all OddsPortal CSV files for the requested run/sport."""
    source_dir = _resolve_source_dir(base_dir, run_dir=run_dir, sport=sport)
    frames: list[pd.DataFrame] = []

    if source_dir.is_file() and source_dir.suffix.lower() == ".csv":
        frames.append(
            _normalise_oddsportal_frame(
                pd.read_csv(source_dir),
                tournament_slug=source_dir.stem,
                sport=sport,
                source_path=source_dir,
            )
        )
    else:
        for tournament_dir in sorted([p for p in source_dir.iterdir() if p.is_dir()]):
            slug = tournament_dir.name
            for csv_path in sorted(tournament_dir.glob("*.csv")):
                try:
                    df_raw = pd.read_csv(csv_path)
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"Failed to read OddsPortal CSV {csv_path}") from exc
                scraped_sport = (
                    sport_dir_name(tournament_dir.parent)
                    or sport_dir_name(source_dir)
                    or (sport if isinstance(sport, str) else None)
                )
                normalised = _normalise_oddsportal_frame(
                    df_raw,
                    tournament_slug=slug,
                    sport=scraped_sport,
                    source_path=csv_path,
                )
                if not normalised.empty:
                    frames.append(normalised)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined.dropna(subset=["year_src", "win_surname_key_src", "los_surname_key_src"], inplace=True)
    combined = combined.drop_duplicates(
        subset=["year_src", "tourney_key_tournament", "tourney_key_slug", "win_surname_key_src", "los_surname_key_src", "oddsportal_match_id"]
    )
    return combined


def sport_dir_name(path: Path) -> Optional[str]:
    parent = path.name.lower()
    if parent in {"atp", "wta"}:
        return parent
    return None


# ----------------------------
# Merge onto bronze
# ----------------------------


def merge_oddsportal_onto_bronze(
    bronze_df: pd.DataFrame,
    *,
    base_dir: Path | str = ODDS_ODDSPORTAL_DIR,
    run_dir: Optional[Path | str] = None,
    sport: Optional[str] = "atp",
) -> Tuple[pd.DataFrame, OddsMergeSummary, pd.DataFrame, pd.DataFrame]:
    """Left-join OddsPortal odds onto bronze and return (merged, summary, unmatched_bronze, unmatched_odds)."""
    bronze = _prepare_bronze_keys(bronze_df)

    odds_df = load_oddsportal_odds(base_dir, run_dir=run_dir, sport=sport)
    if odds_df.empty:
        attempted = len(bronze_df)
        summary = OddsMergeSummary(attempted=attempted, matched=0, unmatched=attempted)
        return (
            bronze_df.copy(),
            summary,
            bronze_df.copy(),
            pd.DataFrame(),
        )

    odds_cols = [c for c in odds_df.columns if c.startswith("WINNER_ODDS_") or c.startswith("LOSER_ODDS_")]
    key_cols_src = ["year_src", "tourney_key_src", "win_surname_key_src", "los_surname_key_src"]

    frames_keyed: list[pd.DataFrame] = []
    debug_frames: list[pd.DataFrame] = []

    base_debug_cols = [
        "date",
        "tournament",
        "tournament_slug",
        "winner_name_src",
        "loser_name_src",
        "home_team",
        "away_team",
        "WINNER_ODDS_OP",
        "LOSER_ODDS_OP",
        "source_path",
        "oddsportal_match_id",
    ]
    base_debug_cols = [c for c in base_debug_cols if c in odds_df.columns]

    def _append_view(col_name: str) -> None:
        if col_name not in odds_df.columns:
            return
        view = odds_df[
            ["year_src", col_name, "win_surname_key_src", "los_surname_key_src"] + odds_cols + base_debug_cols
        ].copy()
        view = view.rename(columns={col_name: "tourney_key_src"})
        frames_keyed.append(view.drop_duplicates(subset=key_cols_src))
        debug_frames.append(view)

    _append_view("tourney_key_tournament")
    _append_view("tourney_key_slug")

    if frames_keyed:
        odds_keyed = pd.concat(frames_keyed, ignore_index=True)
        odds_keyed = odds_keyed.drop_duplicates(subset=key_cols_src)
    else:
        odds_keyed = pd.DataFrame(columns=key_cols_src + odds_cols)

    key_cols_bronze = ["year_bronze", "tourney_key_bronze", "win_surname_key_bronze", "los_surname_key_bronze"]

    merged = bronze.merge(
        odds_keyed,
        left_on=key_cols_bronze,
        right_on=key_cols_src,
        how="left",
        validate="m:1",
    )

    winner_book_cols = [c for c in merged.columns if c.startswith("WINNER_ODDS_")]
    loser_book_cols = [c for c in merged.columns if c.startswith("LOSER_ODDS_")]

    if winner_book_cols:
        merged["WINNER_ODDS_MEAN"] = merged[winner_book_cols].mean(axis=1, skipna=True)
    if loser_book_cols:
        merged["LOSER_ODDS_MEAN"] = merged[loser_book_cols].mean(axis=1, skipna=True)

    matched_mask = False
    if winner_book_cols or loser_book_cols:
        matched_mask = merged[winner_book_cols + loser_book_cols].notna().any(axis=1)

    matched = int(matched_mask.sum()) if isinstance(matched_mask, pd.Series) else 0
    attempted = len(bronze_df)
    summary = OddsMergeSummary(attempted=attempted, matched=matched, unmatched=attempted - matched)

    unmatched_bronze = merged.loc[~matched_mask, :].copy() if isinstance(matched_mask, pd.Series) else merged.copy()

    unmatched_odds = pd.DataFrame()
    if debug_frames:
        debug_union = pd.concat(debug_frames, ignore_index=True)
        debug_union = debug_union.drop_duplicates(subset=key_cols_src + ["oddsportal_match_id"])
        debug_union["_key"] = list(zip(
            debug_union["year_src"],
            debug_union["tourney_key_src"],
            debug_union["win_surname_key_src"],
            debug_union["los_surname_key_src"],
        ))

        matched_keys = set(
            zip(
                merged.loc[matched_mask, "year_src"],
                merged.loc[matched_mask, "tourney_key_src"],
                merged.loc[matched_mask, "win_surname_key_src"],
                merged.loc[matched_mask, "los_surname_key_src"],
            )
        )

        unmatched_odds = debug_union[~debug_union["_key"].isin(matched_keys)].drop(columns=["_key"])
        unmatched_odds = unmatched_odds.sort_values(
            by=["year_src", "tournament_slug", "tournament", "date", "oddsportal_match_id"],
            kind="stable",
        )

    merged.drop(
        columns=[
            "year_bronze",
            "tourney_key_bronze",
            "win_surname_key_bronze",
            "los_surname_key_bronze",
            "year_src",
            "tourney_key_src",
            "win_surname_key_src",
            "los_surname_key_src",
        ],
        inplace=True,
        errors="ignore",
    )

    return merged, summary, unmatched_bronze, unmatched_odds


__all__ = [
    "load_oddsportal_odds",
    "merge_oddsportal_onto_bronze",
]
