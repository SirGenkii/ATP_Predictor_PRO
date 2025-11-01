"""Ingestion and matching of historical odds from tennis-data.co.uk.

Specs (per user requirements):
- Use only Location, Tournament, Date (year only), Winner, Loser for joining.
- Do not use match dates or rounds for matching.
- Map Location+Tournament → bronze.tourney_name (canonicalized strings).
- Extract year from tennis-data Date and match it against the year embedded in bronze.tourney_id (fallback to tourney_date year if needed).
- Winner/Loser names in tennis-data are in the form "Surname I." or multi-word surnames like "De Minaur A." or "Davidovich Fokina A." — match by surname only.
- Keep multiple bookmaker columns (may vary by year). Supported pairs (W/L):
  CB, GB, IW, SB, B365, B&W, EX, PS, UB, LB, SJ
  Column examples: CBW/CBL, GBW/GBL, IWW/IWL, SBW/SBL, B365W/B365L, B&WW/B&WL,
                   EXW/EXL, PSW/PSL, UBW/UBL, LBW/LBL, SJW/SJL
- Ignore averaged or max columns present in source (AvgW/AvgL, MaxW/MaxL, etc.).
- Recompute our own per-row mean across available bookmakers: WINNER_ODDS_MEAN / LOSER_ODDS_MEAN.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from datetime import datetime

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[3]

from src.utils.config import load_settings

SETTINGS = load_settings()
BRONZE_CFG = SETTINGS.get("bronze_ingest", {})
ODDS_CFG = SETTINGS.get("odds", {})

ODDS_TENNISDATA_DIR = (PROJECT_ROOT / ODDS_CFG.get("tennisdata_dir", "data/bronze/odds/tennisdata")).resolve()
ODDS_DEBUG_DIR = (PROJECT_ROOT / BRONZE_CFG.get("odds_debug_dir", "data/bronze/odds_debug")).resolve()
FETCH_ODDS_USE_CURRENT_YEAR = bool(ODDS_CFG.get("fetch_use_current_year", True))


# ----------------------------
# Helpers (canonicalization)
# ----------------------------

_LOWERCASE_PARTICLES = {
    "al",
    "bin",
    "bint",
    "da",
    "de",
    "del",
    "della",
    "der",
    "di",
    "dos",
    "du",
    "la",
    "le",
    "van",
    "von",
}


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _canon_text(value: Optional[str]) -> str:
    if value is None:
        return ""
    s = str(value)
    s = _strip_accents(s)
    s = s.lower()
    # Replace non-alnum with space, collapse spaces
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _canon_tourney_only(tournament: Optional[str]) -> str:
    # Use only the Tournament field to align with bronze.tourney_name
    return _canon_text(tournament)


def _surname_from_tennisdata(name: Optional[str]) -> str:
    """Extract surname tokens from tennis-data name like 'De Minaur A.' or 'Nadal R.'

    Strategy: split by space, remove trailing last token if it looks like an initial
    (one letter with optional dot or two letters with dots). Remaining tokens are the surname.
    """
    if not name:
        return ""
    tokens = [t for t in re.split(r"\s+", str(name).strip()) if t]
    if not tokens:
        return ""
    last = tokens[-1]
    if re.fullmatch(r"[A-Za-z]\.?", last) or re.fullmatch(r"[A-Za-z]\.[A-Za-z]\.", last):
        tokens = tokens[:-1]
    return _canon_text(" ".join(tokens))


def _surname_from_fullname(name: Optional[str]) -> str:
    """Extract surname (with particles) from a full name like 'Alex de Minaur'."""
    if not name:
        return ""
    clean = _strip_accents(str(name))
    parts = [p for p in re.split(r"[^A-Za-z]+", clean) if p]
    if not parts:
        return ""
    # Find last non-initial token from the end
    i = len(parts) - 1
    while i >= 0 and len(parts[i]) == 1:
        i -= 1
    if i < 0:
        return ""
    surname = [parts[i].lower()]
    i -= 1
    while i >= 0 and parts[i].lower() in _LOWERCASE_PARTICLES:
        surname.insert(0, parts[i].lower())
        i -= 1
    return _canon_text(" ".join(surname))


def _extract_year_from_tourney_id(tourney_id: Optional[str], fallback_date: Optional[pd.Timestamp]) -> Optional[int]:
    if isinstance(tourney_id, str):
        m = re.match(r"^(\d{4})", tourney_id.strip())
        if m:
            try:
                return int(m.group(1))
            except Exception:  # noqa: BLE001
                pass
    if isinstance(fallback_date, pd.Timestamp) and pd.notna(fallback_date):
        return int(fallback_date.year)
    return None


# ----------------------------
# Source loading
# ----------------------------

_BOOKMAKER_COLUMNS: Dict[str, Tuple[str, str]] = {
    # label -> (winner_col, loser_col)
    "CB": ("CBW", "CBL"),
    "GB": ("GBW", "GBL"),
    "IW": ("IWW", "IWL"),
    "SB": ("SBW", "SBL"),
    "B365": ("B365W", "B365L"),
    "B&W": ("B&WW", "B&WL"),
    "EX": ("EXW", "EXL"),
    "PS": ("PSW", "PSL"),
    "UB": ("UBW", "UBL"),
    "LB": ("LBW", "LBL"),
    "SJ": ("SJW", "SJL"),
    "BFE": ("BFEW","BFEL")
}

_IGNORE_COLS = {"AvgW", "AvgL", "MaxW", "MaxL", "AvgCL", "AvgCW", "MaxCL", "MaxCW"}


def _read_excel_any(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    engines: List[Optional[str]]
    if suffix == ".xls":
        engines = ["xlrd", None]
    else:
        engines = ["openpyxl", None]
    last_err: Optional[Exception] = None
    for eng in engines:
        try:
            return pd.read_excel(path, engine=eng)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
    raise RuntimeError(f"Could not read Excel file {path} (last error: {last_err})")


def _normalise_src_columns(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    # Standardize column names (keep only what we need):
    rename = {
        "Date": "date",
        "Location": "location",
        "Tournament": "tournament",
        "Winner": "winner_name_src",
        "Loser": "loser_name_src",
    }
    for src, dst in rename.items():
        if src in df.columns:
            df.rename(columns={src: dst}, inplace=True)

    # Parse date and extract year
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        year_vals = pd.to_numeric(dt.dt.year, errors="coerce").astype("Int64")
        df["year_src"] = year_vals
    else:
        df["year_src"] = pd.NA

    # Canonical tourney keys (tournament and location variants)
    df["tourney_key_tournament"] = (
        df["tournament"].apply(_canon_tourney_only) if "tournament" in df.columns else ""
    )
    df["tourney_key_location"] = (
        df["location"].apply(_canon_text) if "location" in df.columns else ""
    )

    # Surname keys
    df["win_surname_key_src"] = df["winner_name_src"].apply(_surname_from_tennisdata) if "winner_name_src" in df.columns else ""
    df["los_surname_key_src"] = df["loser_name_src"].apply(_surname_from_tennisdata) if "loser_name_src" in df.columns else ""

    # Build bookmaker columns WINNER_ODDS_* / LOSER_ODDS_*
    for label, (w_col, l_col) in _BOOKMAKER_COLUMNS.items():
        w_exists = w_col in df.columns
        l_exists = l_col in df.columns
        if w_exists and l_exists:
            df[f"WINNER_ODDS_{label}"] = pd.to_numeric(df[w_col], errors="coerce")
            df[f"LOSER_ODDS_{label}"] = pd.to_numeric(df[l_col], errors="coerce")
    # Drop aggregate columns explicitly ignored
    for col in list(_IGNORE_COLS):
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # Keep only necessary columns + odds
    keep_cols = {
        "year_src",
        "tourney_key_tournament",
        "tourney_key_location",
        "win_surname_key_src",
        "los_surname_key_src",
        "location",
        "tournament",
        "winner_name_src",
        "loser_name_src",
    }
    odds_cols = [c for c in df.columns if c.startswith("WINNER_ODDS_") or c.startswith("LOSER_ODDS_")]
    cols = [c for c in df.columns if c in keep_cols] + odds_cols
    return df[cols].copy()


def load_local_years_odds(base_dir: Path | str = ODDS_TENNISDATA_DIR, years: Sequence[int] = range(2001, 2025)) -> pd.DataFrame:
    directory = Path(base_dir)
    frames: List[pd.DataFrame] = []
    for y in years:
        candidates = [
            p for p in directory.glob(f"{y}.*") if p.suffix.lower() in {".xls", ".xlsx", ".csv"}
        ]
        if not candidates:
            continue
        # Prefer CSV if present, else Excel
        csvs = [p for p in candidates if p.suffix.lower() == ".csv"]
        path = csvs[0] if csvs else candidates[0]
        if path.suffix.lower() == ".csv":
            # Autodetect delimiter (comma/semicolon) for local CSVs
            df = pd.read_csv(path, sep=None, engine="python")
        else:
            df = _read_excel_any(path)
        if not df.empty:
            frames.append(_normalise_src_columns(df))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_year_odds_csv(year: int) -> pd.DataFrame:
    url = f"http://www.tennis-data.co.uk/{year}/{year}.csv"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    # Some files might be semicolon-separated; let pandas infer
    from io import StringIO
    # Robust delimiter + encoding handling
    enc = resp.encoding or getattr(resp, "apparent_encoding", None) or "latin-1"
    text = resp.content.decode(enc, errors="replace")
    df = pd.read_csv(StringIO(text), sep=None, engine="python")
    return _normalise_src_columns(df)


def fetch_year_odds_excel(year: int) -> pd.DataFrame:
    """Try fetching tennis-data Excel directly if CSV is unavailable.

    Attempts .xlsx then .xls and returns a normalised DataFrame on success.
    """
    from io import BytesIO

    for ext, engine in (("xlsx", "openpyxl"), ("xls", "xlrd")):
        url = f"http://www.tennis-data.co.uk/{year}/{year}.{ext}"
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            if not resp.content:
                continue
            bio = BytesIO(resp.content)
            df = pd.read_excel(bio, engine=engine)
            if not df.empty:
                return _normalise_src_columns(df)
        except Exception:
            continue
    # If everything fails, return empty
    return pd.DataFrame()


def _list_local_years(base_dir: Path | str) -> List[int]:
    directory = Path(base_dir)
    years: set[int] = set()
    if not directory.exists():
        return []
    for p in directory.iterdir():
        name = p.name
        if len(name) >= 4 and name[:4].isdigit():
            try:
                years.add(int(name[:4]))
            except Exception:
                continue
    return sorted(years)


# ----------------------------
# Merge onto bronze
# ----------------------------

@dataclass
class OddsMergeSummary:
    attempted: int
    matched: int
    unmatched: int


def _prepare_bronze_keys(bronze_df: pd.DataFrame) -> pd.DataFrame:
    df = bronze_df.copy()
    # Year from tourney_id (preferred), fallback to tourney_date
    bronze_years: List[Optional[int]] = []
    tourney_ids = df["tourney_id"] if "tourney_id" in df.columns else pd.Series([None] * len(df), index=df.index)
    tourney_dates = pd.to_datetime(df["tourney_date"], errors="coerce") if "tourney_date" in df.columns else pd.Series([pd.NaT] * len(df), index=df.index)
    for tid, tdate in zip(tourney_ids, tourney_dates):
        bronze_years.append(_extract_year_from_tourney_id(tid, tdate))
    df["year_bronze"] = pd.Series(bronze_years, index=df.index, dtype="Int64")

    # Canonical tourney key from tourney_name
    if "tourney_name" in df.columns:
        df["tourney_key_bronze"] = df["tourney_name"].apply(_canon_text)
    else:
        df["tourney_key_bronze"] = ""

    # Surname keys from full names
    df["win_surname_key_bronze"] = df["winner_name"].apply(_surname_from_fullname) if "winner_name" in df.columns else ""
    df["los_surname_key_bronze"] = df["loser_name"].apply(_surname_from_fullname) if "loser_name" in df.columns else ""
    return df


def _flag_true(val) -> bool:
    try:
        return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}
    except Exception:
        return False


def merge_odds_onto_bronze(
    bronze_df: pd.DataFrame,
    *,
    local_dir: Path | str = ODDS_TENNISDATA_DIR,
    static_years: Optional[Sequence[int]] = None,
    dynamic_years: Optional[Sequence[int]] = None,
) -> Tuple[pd.DataFrame, OddsMergeSummary, pd.DataFrame]:
    """Load tennis-data odds (local for 2001–2024, fetch remote for 2025) and left-join onto bronze.

    Matching keys: (year, tourney_key, win_surname_key, los_surname_key).
    No dates or rounds are used.
    """
    bronze = _prepare_bronze_keys(bronze_df)

    # Decide which dynamic years to fetch (current year if flag is true)
    if dynamic_years is None:
        dyn_years = (datetime.now().year,) if _flag_true(FETCH_ODDS_USE_CURRENT_YEAR) else (2025,)
    else:
        dyn_years = tuple(dynamic_years)

    # Decide static years (prefer local listing; else infer from dyn_years)
    if static_years is None:
        local_years = _list_local_years(local_dir)
        if local_years:
            static_list = [y for y in local_years if y not in dyn_years]
        else:
            start = 2001
            end = min(dyn_years) - 1 if dyn_years else (datetime.now().year - 1)
            static_list = list(range(start, max(start, end) + 1)) if end >= start else []
        static_years_eff: Sequence[int] = tuple(sorted(set(static_list)))
    else:
        static_years_eff = tuple(static_years)

    local_df = load_local_years_odds(local_dir, years=static_years_eff)
    frames = [local_df] if not local_df.empty else []

    for y in dyn_years:
        loaded = False
        # Try Excel endpoints first (preference), then CSV
        try:
            df_y = fetch_year_odds_excel(y)
            if not df_y.empty:
                frames.append(df_y)
                loaded = True
        except Exception:
            pass
        if not loaded:
            try:
                df_y = fetch_year_odds_csv(y)
                if not df_y.empty:
                    frames.append(df_y)
                    loaded = True
            except Exception:
                pass
        if not loaded:
            # Fallback to local year file if present
            try:
                local_y = load_local_years_odds(local_dir, years=[y])
                if not local_y.empty:
                    frames.append(local_y)
                    loaded = True
            except Exception:
                pass
    odds_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if odds_df.empty:
        return bronze_df.copy(), OddsMergeSummary(len(bronze_df), 0, len(bronze_df)), bronze_df.copy()

    # Prepare odds keyed slices (flexible: Tournament OR Location)
    key_cols_src = ["year_src", "tourney_key_src", "win_surname_key_src", "los_surname_key_src"]
    odds_cols = [c for c in odds_df.columns if c.startswith("WINNER_ODDS_") or c.startswith("LOSER_ODDS_")]
    # Tournament-based key
    t_cols = [c for c in ["year_src", "tourney_key_tournament", "win_surname_key_src", "los_surname_key_src"] if c in odds_df.columns]
    l_cols = [c for c in ["year_src", "tourney_key_location", "win_surname_key_src", "los_surname_key_src"] if c in odds_df.columns]
    # Build two views with a unified 'tourney_key_src'
    frames_keyed: list[pd.DataFrame] = []
    if set(["year_src", "tourney_key_tournament", "win_surname_key_src", "los_surname_key_src"]).issubset(odds_df.columns):
        t_view = odds_df[["year_src", "tourney_key_tournament", "win_surname_key_src", "los_surname_key_src"] + odds_cols].copy()
        t_view = t_view.rename(columns={"tourney_key_tournament": "tourney_key_src"})
        frames_keyed.append(t_view)
    if set(["year_src", "tourney_key_location", "win_surname_key_src", "los_surname_key_src"]).issubset(odds_df.columns):
        l_view = odds_df[["year_src", "tourney_key_location", "win_surname_key_src", "los_surname_key_src"] + odds_cols].copy()
        l_view = l_view.rename(columns={"tourney_key_location": "tourney_key_src"})
        frames_keyed.append(l_view)
    if frames_keyed:
        odds_keyed = pd.concat(frames_keyed, ignore_index=True)
        odds_keyed = odds_keyed.drop_duplicates(subset=key_cols_src)
    else:
        odds_keyed = pd.DataFrame(columns=key_cols_src + odds_cols)

    # Build bronze keys
    key_cols_bronze = ["year_bronze", "tourney_key_bronze", "win_surname_key_bronze", "los_surname_key_bronze"]
    merged = bronze.merge(
        odds_keyed,
        left_on=key_cols_bronze,
        right_on=key_cols_src,
        how="left",
        validate="m:1",
    )
    # Compute row-wise mean across available bookmakers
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

    unmatched_rows = merged.loc[~matched_mask, :].copy() if isinstance(matched_mask, pd.Series) else merged.copy()

    # Drop internal key columns we added (keep original bronze columns + odds)
    merged.drop(columns=[
        "year_bronze", "tourney_key_bronze", "win_surname_key_bronze", "los_surname_key_bronze",
        "year_src", "tourney_key_src", "win_surname_key_src", "los_surname_key_src",
    ], inplace=True, errors="ignore")

    return merged, summary, unmatched_rows


__all__ = [
    "merge_odds_onto_bronze",
    "load_local_years_odds",
    "fetch_year_odds_csv",
    "OddsMergeSummary",
    "attach_mean_odds_only",
]


def attach_mean_odds_only(
    bronze_df: pd.DataFrame,
    *,
    local_dir: Path | str = ODDS_TENNISDATA_DIR,
    static_years: Optional[Sequence[int]] = None,
    dynamic_years: Optional[Sequence[int]] = None,
    save_unmatched: bool = False,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, OddsMergeSummary]:
    """Convenience wrapper: merge odds but keep only WINNER_ODDS_MEAN and LOSER_ODDS_MEAN.

    Returns (enriched_df, summary).
    """
    merged, summary, unmatched = merge_odds_onto_bronze(
        bronze_df,
        local_dir=local_dir,
        static_years=static_years,
        dynamic_years=dynamic_years,
    )
    # Drop all bookmaker-specific columns; keep only mean
    drop_cols = [
        c
        for c in merged.columns
        if (c.startswith("WINNER_ODDS_") or c.startswith("LOSER_ODDS_"))
        and not c.endswith("_MEAN")
    ]
    if drop_cols:
        merged = merged.drop(columns=drop_cols)
    if save_unmatched and unmatched is not None and not unmatched.empty:
        debug_dir = Path(ODDS_DEBUG_DIR)
        debug_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        unmatched_path = debug_dir / f"tennisdata_unmatched_odds_{ts}.csv"
        try:
            unmatched.to_csv(unmatched_path, index=False)
        except Exception:
            pass
    # Verbose diagnostics: show join keys to help debugging
    if verbose:
        try:
            print("[odds] Merge summary:", vars(summary))
            # Bronze keys preview
            bkeys = _prepare_bronze_keys(bronze_df)
            total_b = len(bkeys)
            nz_year = int(bkeys["year_bronze"].notna().sum()) if "year_bronze" in bkeys.columns else 0
            print(f"[odds] Bronze rows={total_b}, year non-null={nz_year}")
            if "tourney_name" in bronze_df.columns:
                sample_tn = bronze_df["tourney_name"].dropna().astype(str).head(5).tolist()
                print("[odds] Sample tourney_name (bronze):", sample_tn)
            sample_b = bkeys[[c for c in ["year_bronze", "tourney_key_bronze", "win_surname_key_bronze", "los_surname_key_bronze"] if c in bkeys.columns]].dropna().head(5)
            with pd.option_context("display.max_columns", 10):
                print("[odds] Sample bronze keys:\n", sample_b)

            # Load odds source again for diagnostics
            # Rebuild which years were used
            used_dyn = (dynamic_years if dynamic_years is not None else ((datetime.now().year,) if _flag_true(FETCH_ODDS_USE_CURRENT_YEAR) else (2025,)))
            if static_years is None:
                local_years = _list_local_years(local_dir)
                used_static = tuple(sorted(set([y for y in local_years if y not in used_dyn]))) if local_years else tuple()
            else:
                used_static = tuple(static_years)

            local_df = load_local_years_odds(local_dir, years=used_static)
            frames = [local_df] if not local_df.empty else []
            for y in used_dyn:
                try:
                    frames.append(fetch_year_odds_csv(y))
                except Exception:
                    continue
            odds_src = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if odds_src.empty:
                print("[odds] No tennis-data odds loaded (source empty)")
            else:
                # Show sample tournament/location keys and years
                yrs = odds_src["year_src"].dropna().unique().tolist() if "year_src" in odds_src.columns else []
                print("[odds] Odds years present:", sorted([int(x) for x in yrs if pd.notna(x)])[:10], ("…" if len(yrs) > 10 else ""))
                if "year_src" in odds_src.columns:
                    for dy in used_dyn:
                        cnt = int((odds_src["year_src"] == dy).sum())
                        print(f"[odds] Rows for {dy} in tennis-data loaded: {cnt}")
                    if used_static:
                        earliest = min(used_static)
                        latest = max(used_static)
                        cnt_static = int(odds_src["year_src"].isin(used_static).sum())
                        print(f"[odds] Rows for static years {earliest}..{latest}: {cnt_static}")
                t_keys = odds_src.get("tourney_key_tournament")
                l_keys = odds_src.get("tourney_key_location")
                if t_keys is not None:
                    print("[odds] Sample tennis-data tournament keys:", t_keys.dropna().astype(str).head(5).tolist())
                if l_keys is not None:
                    print("[odds] Sample tennis-data location keys:", l_keys.dropna().astype(str).head(5).tolist())

                # Pair intersections (year, key)
                def pairs_from(df, year_col, key_col):
                    if year_col not in df.columns or key_col not in df.columns:
                        return set()
                    sub = df[[year_col, key_col]].dropna()
                    return set((int(y), str(k)) for y, k in zip(sub[year_col], sub[key_col]))

                bronze_pairs = pairs_from(bkeys, "year_bronze", "tourney_key_bronze")
                tennis_pairs_t = pairs_from(odds_src, "year_src", "tourney_key_tournament")
                tennis_pairs_l = pairs_from(odds_src, "year_src", "tourney_key_location")
                tennis_pairs = tennis_pairs_t | tennis_pairs_l
                print(
                    f"[odds] Pair counts (year,key) — bronze={len(bronze_pairs)} odds={len(tennis_pairs)} intersection={len(bronze_pairs & tennis_pairs)}"
                )
                # If intersection exists but still matched=0, surname keys likely diverge
                if (bronze_pairs & tennis_pairs):
                    some = next(iter(bronze_pairs & tennis_pairs))
                    y, key = some
                    print("[odds] Example intersecting pair:", some)
                    b_slice = bkeys[(bkeys["year_bronze"] == y) & (bkeys["tourney_key_bronze"] == key)]
                    o_slice_t = odds_src[(odds_src["year_src"] == y) & (odds_src["tourney_key_tournament"] == key)]
                    o_slice_l = odds_src[(odds_src["year_src"] == y) & (odds_src["tourney_key_location"] == key)]
                    o_slice = pd.concat([o_slice_t, o_slice_l], ignore_index=True)
                    b_names = b_slice[["win_surname_key_bronze", "los_surname_key_bronze"]].dropna().head(10)
                    o_names = o_slice[["win_surname_key_src", "los_surname_key_src"]].dropna().head(10)
                    print("[odds] Bronze surname pairs (sample):\n", b_names)
                    print("[odds] Odds surname pairs (sample):\n", o_names)
                # Also list unmatched SOURCE keys (odds -> bronze anti-join)
                try:
                    # Build unified odds keyed view
                    frames_k = []
                    need_t = {"year_src", "tourney_key_tournament", "win_surname_key_src", "los_surname_key_src"}
                    need_l = {"year_src", "tourney_key_location", "win_surname_key_src", "los_surname_key_src"}
                    if need_t.issubset(odds_src.columns):
                        tv = odds_src[["year_src", "tourney_key_tournament", "win_surname_key_src", "los_surname_key_src"]].copy()
                        tv = tv.rename(columns={"tourney_key_tournament": "tourney_key_src"})
                        frames_k.append(tv)
                    if need_l.issubset(odds_src.columns):
                        lv = odds_src[["year_src", "tourney_key_location", "win_surname_key_src", "los_surname_key_src"]].copy()
                        lv = lv.rename(columns={"tourney_key_location": "tourney_key_src"})
                        frames_k.append(lv)
                    if frames_k:
                        oks = pd.concat(frames_k, ignore_index=True).drop_duplicates()
                        bks = bkeys[["year_bronze", "tourney_key_bronze", "win_surname_key_bronze", "los_surname_key_bronze"]].dropna()
                        oks["_k"] = list(zip(oks["year_src"], oks["tourney_key_src"], oks["win_surname_key_src"], oks["los_surname_key_src"]))
                        bks["_k"] = list(zip(bks["year_bronze"], bks["tourney_key_bronze"], bks["win_surname_key_bronze"], bks["los_surname_key_bronze"]))
                        bset = set(bks["_k"].tolist())
                        umask = ~oks["_k"].isin(bset)
                        unmatched_src = oks[umask].drop(columns=["_k"]) if not oks.empty else pd.DataFrame()
                        print(f"[odds] Unmatched SOURCE keys (odds->bronze anti-join): {len(unmatched_src)}")
                        if len(unmatched_src) > 0:
                            # Enrich with human-readable columns from odds_src
                            # Build a unified odds view with the same 'tourney_key_src' to recover readable fields
                            right_frames = []
                            base_cols = ["year_src", "win_surname_key_src", "los_surname_key_src", "tournament", "location", "winner_name_src", "loser_name_src"]
                            if {"year_src", "tourney_key_tournament", "win_surname_key_src", "los_surname_key_src"}.issubset(odds_src.columns):
                                tv = odds_src[["year_src", "tourney_key_tournament"] + [c for c in base_cols if c in odds_src.columns]].copy()
                                tv = tv.rename(columns={"tourney_key_tournament": "tourney_key_src"})
                                right_frames.append(tv)
                            if {"year_src", "tourney_key_location", "win_surname_key_src", "los_surname_key_src"}.issubset(odds_src.columns):
                                lv = odds_src[["year_src", "tourney_key_location"] + [c for c in base_cols if c in odds_src.columns]].copy()
                                lv = lv.rename(columns={"tourney_key_location": "tourney_key_src"})
                                right_frames.append(lv)
                            if right_frames:
                                right_df = pd.concat(right_frames, ignore_index=True).drop_duplicates()
                                un_full = unmatched_src.merge(
                                    right_df,
                                    on=["year_src", "tourney_key_src", "win_surname_key_src", "los_surname_key_src"],
                                    how="left",
                                )
                            else:
                                un_full = unmatched_src.copy()
                            # Select concise columns for output
                            export_cols = [c for c in [
                                "year_src", "tourney_key_src", "tournament", "location",
                                "win_surname_key_src", "los_surname_key_src", "winner_name_src", "loser_name_src"
                            ] if c in un_full.columns]
                            Path(ODDS_DEBUG_DIR).mkdir(parents=True, exist_ok=True)
                            ts2 = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                            outp = Path(ODDS_DEBUG_DIR) / f"tennisdata_unmatched_source_keys_{ts2}.csv"
                            try:
                                un_full[export_cols].drop_duplicates().to_csv(outp, index=False)
                            except Exception:
                                pass
                except Exception:
                    pass
        except Exception as _exc:  # swallow debug errors
            pass
    return merged, summary
