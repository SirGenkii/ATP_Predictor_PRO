
from __future__ import annotations

import logging
import math
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

from src.utils.config import load_settings

SETTINGS = load_settings()
BRONZE_CFG = SETTINGS.get("bronze_ingest", {})

FLASHCORE_MATCHES_DIR = (PROJECT_ROOT / BRONZE_CFG.get("flashscore_matches_dir", "data/bronze/flashscore")).resolve()
MANUAL_ROUND_DATES_PATH = (PROJECT_ROOT / BRONZE_CFG.get("flashscore_manual_round_dates", "configs/overrides/flashscore_manual_round_dates.csv")).resolve()

LOGGER = logging.getLogger(__name__)

LOG_DIR = (PROJECT_ROOT / "logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=str(LOG_DIR / 'flashscore_enrichment.log'),
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
)

_TOKEN_SPLIT_CHARS = " \t\r\n-_\'`’/,."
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

_ROUND_ALIASES: Dict[str, str] = {
    "final": "F",
    "f": "F",
    "finale": "F",
    "finals": "F",
    "semi-final": "SF",
    "semi final": "SF",
    "semi-finals": "SF",
    "semi finals": "SF",
    "semifinal": "SF",
    "semifinals": "SF",
    "1/2-finals": "SF",
    "1/2 final": "SF",
    "1/2-finals.": "SF",
    "1/2": "SF",
    "1\\2": "SF",
    "half-final": "SF",
    "quarter-final": "QF",
    "quarter finals": "QF",
    "quarter-finals": "QF",
    "quarterfinal": "QF",
    "quarterfinals": "QF",
    "1/4-finals": "QF",
    "1/4": "QF",
    "1\\4": "QF",
    "round of 16": "R16",
    "1/8-finals": "R16",
    "1/8": "R16",
    "1\\8": "R16",
    "round of 32": "R32",
    "1/16-finals": "R32",
    "1/16": "R32",
    "1\\16": "R32",
    "round of 64": "R64",
    "1/32-finals": "R64",
    "1/32": "R64",
    "1\\32": "R64",
    "round of 128": "R128",
    "1/64": "R128",
    "1\\64": "R128",
    "qualification": "Q",
    "qualifying": "Q",
    "qualifiers": "Q",
    "q1": "Q1",
    "q2": "Q2",
    "q3": "Q3",
    "play-offs": "PO",
    "playoff": "PO",
    "3rd place": "3P",
    "third place": "3P",
    "bronze": "3P",
    "group": "RR",
    "group stage": "RR",
    "round robin": "RR",
}


@dataclass
class FlashscoreEnrichmentResult:
    """Container returned by enrich_with_flashscore_dates."""
    dataframe: pd.DataFrame
    summary: Dict[str, int]
    unmatched: pd.DataFrame


def load_latest_flashscore_matches(base_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Return the most recent Flashscore matches CSV found in ``base_dir``.
    """
    directory = Path(base_dir) if base_dir else FLASHCORE_MATCHES_DIR
    if not directory.exists():
        raise FileNotFoundError(f"Flashscore directory not found: {directory}")
    candidates = [
        path
        for path in sorted(directory.glob("flashscore_matches_*.csv"))
        if "_errors_" not in path.name
    ]
    if not candidates:
        raise FileNotFoundError(f"No Flashscore match CSV found in {directory}")
    latest_path = max(candidates, key=lambda p: p.stat().st_mtime)
    LOGGER.info("Using Flashscore matches from %s", latest_path)
    df = pd.read_csv(latest_path)
    return df


def load_manual_round_dates(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load manual round date overrides.
    """
    target = Path(path) if path else MANUAL_ROUND_DATES_PATH
    if not target.exists():
        LOGGER.debug("Manual round file missing at %s", target)
        print(f"Manual round file missing at {target}")
        return pd.DataFrame(columns=["tourney_id", "round_label", "day_index", "weight", "match_date"])
    df = pd.read_csv(target)
    return df


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _tokenize(value: str) -> Iterable[str]:
    buffer = []
    token = []
    for char in value:
        if char in _TOKEN_SPLIT_CHARS:
            if token:
                buffer.append("".join(token))
                token.clear()
        else:
            token.append(char)
    if token:
        buffer.append("".join(token))
    return buffer


def _normalise_tokens(value: Optional[str]) -> Tuple[str, ...]:
    if not value:
        return tuple()
    clean = _strip_accents(value)
    clean = clean.replace(".", " ").replace("’", "'")
    tokens = []
    for chunk in _tokenize(clean.lower()):
        chunk = chunk.strip()
        if not chunk:
            continue
        tokens.append(chunk)
    return tuple(tokens)


def _slug_to_canonical(slug: Optional[str]) -> Tuple[str, ...]:
    if not slug:
        return tuple()
    tokens = []
    for chunk in slug.split("-"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk in _LOWERCASE_PARTICLES:
            tokens.append(chunk)
        else:
            tokens.append(chunk.lower())
    return tuple(tokens)


def _extract_slug_surname(tokens: Tuple[str, ...]) -> Tuple[str, ...]:
    surname: list[str] = []
    for token in tokens:
        surname.append(token)
        if token not in _LOWERCASE_PARTICLES:
            break
    return tuple(surname)


def _extract_name_surname(tokens: Tuple[str, ...]) -> Tuple[str, ...]:
    if not tokens:
        return tuple()
    index = len(tokens) - 1
    # skip trailing initials
    while index >= 0 and len(tokens[index]) == 1:
        index -= 1
    if index < 0:
        return tuple()
    surname: list[str] = [tokens[index]]
    index -= 1
    while index >= 0 and tokens[index] in _LOWERCASE_PARTICLES:
        surname.insert(0, tokens[index])
        index -= 1
    return tuple(surname)


def _remove_tokens(sequence: Iterable[str], tokens_to_remove: Iterable[str]) -> list[str]:
    remaining = list(sequence)
    for token in tokens_to_remove:
        for i in range(len(remaining) - 1, -1, -1):
            if remaining[i] == token:
                remaining.pop(i)
                break
    return remaining


def _player_match_key(name: Optional[str], slug: Optional[str]) -> str:
    """
    Return a canonical key usable for winner/loser matching.
    """
    slug_tokens = _slug_to_canonical(slug)
    name_tokens = _normalise_tokens(name)

    surname_tokens = _extract_slug_surname(slug_tokens)
    if not surname_tokens:
        surname_tokens = _extract_name_surname(name_tokens)

    if not surname_tokens and name_tokens:
        surname_tokens = (name_tokens[-1],)

    surname = " ".join(surname_tokens).strip()

    initials: set[str] = set()

    given_tokens_slug = slug_tokens[len(surname_tokens) :]
    for token in given_tokens_slug:
        if token:
            initials.add(token[0])

    name_tokens_remaining = _remove_tokens(name_tokens, surname_tokens)
    for token in name_tokens_remaining:
        if len(token) == 1:
            initials.add(token)
        elif token:
            initials.add(token[0])

    initials_str = "".join(sorted(initials))
    if not surname:
        return initials_str
    if initials_str:
        return f"{surname}|{initials_str}"
    return surname


def _normalise_round_label(value: Optional[str]) -> str:
    if value is None or value is pd.NA:
        return ""
    cleaned = str(value).strip().lower()
    cleaned = cleaned.replace("\n", " ").replace("\t", " ")
    cleaned = " ".join(part for part in cleaned.split(" ") if part)
    if not cleaned:
        return ""
    if cleaned in _ROUND_ALIASES:
        return _ROUND_ALIASES[cleaned]
    # handle textual numbers (e.g., "Round of 128 - Qualifying")
    for pattern, replacement in (
        ("round of ", ""),
        (" finals", ""),
        (" final", ""),
        ("round ", ""),
        ("qualifying round ", ""),
    ):
        cleaned = cleaned.replace(pattern, "")
    if cleaned in _ROUND_ALIASES:
        return _ROUND_ALIASES[cleaned]
    if cleaned.startswith("1/") or cleaned.startswith("1\\"):
        denominator = cleaned.split("/", 1)[1] if "/" in cleaned else cleaned.split("\\", 1)[1]
        denominator = denominator.split(" ")[0]
        try:
            denominator_int = int(denominator)
        except ValueError:
            return cleaned.upper()
        mapping = {2: "SF", 4: "QF", 8: "R16", 16: "R32", 32: "R64", 64: "R128", 128: "R256"}
        return mapping.get(denominator_int, cleaned.upper())
    short = cleaned.upper()
    return short


def _prepare_flashscore_dataframe(flash_df: pd.DataFrame) -> pd.DataFrame:
    df = flash_df.copy()
    for col in ("scheduled_start_utc", "actual_start_utc", "match_timestamp_utc"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    if "match_date" in df.columns:
        df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    if "tourney_id" in df.columns:
        df["tourney_id"] = df["tourney_id"].astype(str)
    else:
        df["tourney_id"] = pd.Series([None] * len(df), index=df.index, dtype="object")
    df = df[df["tourney_id"].notna()]
    df = df[df["tourney_id"].str.lower() != "nan"]
    home_name = df["home_player_name"] if "home_player_name" in df.columns else pd.Series([None] * len(df), index=df.index)
    home_slug = df["home_player_slug"] if "home_player_slug" in df.columns else pd.Series([None] * len(df), index=df.index)
    df["home_key"] = [
        _player_match_key(name, slug)
        for name, slug in zip(home_name, home_slug)
    ]
    away_name = df["away_player_name"] if "away_player_name" in df.columns else pd.Series([None] * len(df), index=df.index)
    away_slug = df["away_player_slug"] if "away_player_slug" in df.columns else pd.Series([None] * len(df), index=df.index)
    df["away_key"] = [
        _player_match_key(name, slug)
        for name, slug in zip(away_name, away_slug)
    ]
    return df


def _prepare_tml_dataframe(tml_df: pd.DataFrame) -> pd.DataFrame:
    df = tml_df.copy()
    if "tourney_id" in df.columns:
        df["tourney_id"] = df["tourney_id"].astype(str)
    else:
        df["tourney_id"] = pd.Series([None] * len(df), index=df.index, dtype="object")
    df = df[df["tourney_id"].notna()]
    df = df[df["tourney_id"].str.lower() != "nan"]
    winner_names = df["winner_name"] if "winner_name" in df.columns else pd.Series([None] * len(df), index=df.index)
    loser_names = df["loser_name"] if "loser_name" in df.columns else pd.Series([None] * len(df), index=df.index)
    df["winner_key"] = winner_names.apply(lambda name: _player_match_key(name, None))
    df["loser_key"] = loser_names.apply(lambda name: _player_match_key(name, None))
    if "tourney_date" in df.columns:
        df["tourney_date"] = pd.to_datetime(df["tourney_date"], errors="coerce")
    df["match_date"] = pd.NaT
    df["match_time_utc"] = pd.NaT
    df["scheduled_start_utc"] = pd.NaT
    df["actual_start_utc"] = pd.NaT
    df["flashscore_match_id"] = pd.NA
    df["match_date_source"] = "unmatched"
    df["match_mapping_notes"] = pd.NA
    return df


def _build_flashscore_indexes(df: pd.DataFrame):
    loose_index: Dict[Tuple[str, str, str], deque] = defaultdict(deque)
    for idx, row in df.iterrows():
        key_loose = (row["tourney_id"], row["home_key"], row["away_key"])
        key_loose_swap = (row["tourney_id"], row["away_key"], row["home_key"])
        loose_index[key_loose].append(idx)
        loose_index[key_loose_swap].append(idx)
    return loose_index


def _pop_candidate(container: Dict[Tuple, deque], key: Tuple, used: set[int]) -> Optional[int]:
    queue = container.get(key)
    if not queue:
        return None
    size = len(queue)
    for _ in range(size):
        candidate = queue.popleft()
        if candidate in used:
            queue.append(candidate)
            continue
        return candidate
    return None


def _find_flashscore_match(
    tourney_id: str,
    player_key_a: str,
    player_key_b: str,
    loose_index: Dict[Tuple[str, str, str], deque],
    used_ids: set[int],
) -> Optional[int]:
    candidate = _pop_candidate(loose_index, (tourney_id, player_key_a, player_key_b), used_ids)
    if candidate is None:
        candidate = _pop_candidate(loose_index, (tourney_id, player_key_b, player_key_a), used_ids)
    return candidate


def _assign_flashscore_matches(
    tml_df: pd.DataFrame,
    flash_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    loose_index = _build_flashscore_indexes(flash_df)
    used_ids: set[int] = set()
    matched_indices = []
    unmatched_rows = []

    for idx, row in tml_df.iterrows():
        match_idx = _find_flashscore_match(
            row["tourney_id"],
            row["winner_key"],
            row["loser_key"],
            loose_index,
            used_ids,
        )
        if match_idx is None:
            unmatched_rows.append(idx)
            continue
        used_ids.add(match_idx)
        matched_indices.append((idx, match_idx))

    if not matched_indices:
        return tml_df, tml_df.loc[unmatched_rows].copy()

    for tml_idx, fs_idx in matched_indices:
        fs_row = flash_df.loc[fs_idx]
        scheduled = fs_row.get("scheduled_start_utc")
        if scheduled is not None and not pd.isna(scheduled):
            scheduled_ts = pd.to_datetime(scheduled, errors="coerce")
            if pd.notna(scheduled_ts):
                if getattr(scheduled_ts, "tzinfo", None) is None:
                    scheduled_ts = scheduled_ts.tz_localize("UTC")
                else:
                    scheduled_ts = scheduled_ts.tz_convert("UTC")
                tml_df.at[tml_idx, "scheduled_start_utc"] = scheduled_ts
                tml_df.at[tml_idx, "match_time_utc"] = scheduled_ts
                # Store match_date as timezone-naive (date-only) for consistency
                tml_df.at[tml_idx, "match_date"] = scheduled_ts.normalize().tz_localize(None)
            else:
                tml_df.at[tml_idx, "scheduled_start_utc"] = pd.NaT
        tml_df.at[tml_idx, "flashscore_match_id"] = fs_row.get("flashscore_match_id")
        tml_df.at[tml_idx, "flashscore_round_name"] = fs_row.get("round_name")
        tml_df.at[tml_idx, "match_date_source"] = "flashscore"
        tml_df.at[tml_idx, "match_mapping_notes"] = None

    unmatched_df = tml_df.loc[unmatched_rows].copy()
    return tml_df, unmatched_df


def _apply_manual_round_dates(
    unmatched_df: pd.DataFrame,
    manual_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if manual_df.empty or unmatched_df.empty:
        return unmatched_df.copy(), unmatched_df.copy()

    manual = manual_df.copy()
    manual["tourney_id"] = manual["tourney_id"].astype(str).str.strip()
    manual["round_label"] = manual["round_label"].astype(str).str.strip()
    manual["match_date"] = pd.to_datetime(manual["match_date"], errors="coerce")
    manual = manual.dropna(subset=["match_date"])
    if manual.empty:
        return unmatched_df.copy(), unmatched_df.copy()

    if "weight" not in manual.columns:
        manual["weight"] = 1.0
    manual["weight"] = manual["weight"].fillna(1).astype(float)
    manual = manual.sort_values(["tourney_id", "round_label", "day_index", "match_date"])

    results = unmatched_df.copy()
    results["tourney_id"] = results["tourney_id"].astype(str).str.strip()
    if "round" in results.columns:
        results["_round_label"] = results["round"].astype(str).str.strip()
    else:
        results["_round_label"] = ""

    if "match_num" in results.columns and results["match_num"].notna().any():
        results["_match_order"] = results["match_num"]
    else:
        results["_match_order"] = range(len(results))

    for (tourney_id, round_label), group in results.groupby(["tourney_id", "_round_label"], sort=False):
        manual_slice = manual[(manual["tourney_id"] == tourney_id) & (manual["round_label"] == round_label)]
        if manual_slice.empty:
            continue

        manual_slice = manual_slice.sort_values(["day_index", "match_date"])
        group_sorted = group.sort_values(["_match_order", "winner_name", "loser_name"], na_position="last")
        match_indices = list(group_sorted.index)

        total_matches = len(match_indices)
        weights = manual_slice["weight"].clip(lower=0).tolist()
        if not any(weights):
            weights = [1.0] * len(weights)
        weight_sum = sum(weights)
        if weight_sum <= 0:
            weight_sum = float(len(weights))
            weights = [1.0] * len(weights)

        ideal_counts = [total_matches * (w / weight_sum) for w in weights]
        counts = [int(math.floor(val)) for val in ideal_counts]
        assigned = sum(counts)
        remainder = total_matches - assigned
        fractional = [(i, ideal_counts[i] - counts[i]) for i in range(len(counts))]
        fractional.sort(key=lambda item: item[1], reverse=True)
        idx = 0
        while remainder > 0 and idx < len(fractional):
            counts[fractional[idx][0]] += 1
            remainder -= 1
            idx += 1

        pointer = 0
        manual_rows = list(manual_slice.iterrows())
        for idx_manual, (_, manual_row) in enumerate(manual_rows):
            take = counts[idx_manual] if idx_manual < len(counts) else 0
            if take <= 0:
                continue
            assigned_indices = match_indices[pointer : pointer + take]
            pointer += take
            for match_idx in assigned_indices:
                date_value = manual_row["match_date"]
                ts = pd.to_datetime(date_value, errors="coerce")

                if pd.notna(ts):
                    try:
                        if getattr(ts, "tzinfo", None) is None:
                            ts_utc = ts.tz_localize("UTC")
                        else:
                            ts_utc = ts.tz_convert("UTC")
                    except Exception:
                        ts_utc = pd.NaT

                    if pd.notna(ts_utc):
                        match_date_naive = ts_utc.normalize().tz_localize(None)
                        results.at[match_idx, "scheduled_start_utc"] = ts_utc
                        results.at[match_idx, "match_time_utc"] = ts_utc
                        results.at[match_idx, "match_date"] = match_date_naive
                        tag = f"manual:{match_date_naive.date().isoformat()}"
                    else:
                        if hasattr(ts, 'tzinfo') and getattr(ts, 'tzinfo', None) is not None:
                            results.at[match_idx, 'match_date'] = ts.tz_convert('UTC').tz_localize(None)
                        else:
                            results.at[match_idx, 'match_date'] = ts
                        tag = 'manual'
                else:
                    results.at[match_idx, "match_date"] = pd.NaT
                    tag = "manual"

                results.at[match_idx, "match_date_source"] = "manual"
                note = results.at[match_idx, "match_mapping_notes"]
                results.at[match_idx, "match_mapping_notes"] = (
                    tag if note in (None, pd.NA) else f"{note}|{tag}"
                )

    results = results.drop(columns=["_round_label", "_match_order"], errors="ignore")
    remaining_unmatched = results.loc[results["match_date_source"] == "unmatched"].copy()
    return results, remaining_unmatched


def _train_round_offset_model(flash_df: pd.DataFrame) -> Dict[str, float]:
    # Round information is not reliable in Flashscore payloads; skip heuristics for now.
    return {}


def _apply_round_offsets(
    unmatched_df: pd.DataFrame,
    offsets: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Offset heuristics disabled for now.
    return unmatched_df.copy(), unmatched_df.copy()


def _copy_neighbor_dates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    results = df.reset_index(drop=True)
    if "match_date_source" not in results.columns:
        return results

    def attempt_copy(source_idx: int, target_idx: int, direction: str) -> bool:
        if source_idx < 0 or source_idx >= len(results):
            return False
        if results.at[source_idx, "tourney_id"] != results.at[target_idx, "tourney_id"]:
            return False

        source_round = _normalise_round_label(results.at[source_idx, "round"] if "round" in results.columns else None)
        target_round = _normalise_round_label(results.at[target_idx, "round"] if "round" in results.columns else None)
        if source_round != target_round:
            return False

        if results.at[source_idx, "match_date_source"] == "unmatched":
            return False

        copied = False
        for col in ("scheduled_start_utc", "match_time_utc", "match_date"):
            if col in results.columns:
                value = results.at[source_idx, col]
                if pd.notna(value):
                    results.at[target_idx, col] = value
                    copied = True

        if not copied:
            return False

        label = "heuristic_copy_up" if direction == "up" else "heuristic_copy_down"
        results.at[target_idx, "match_date_source"] = label
        note = results.at[target_idx, "match_mapping_notes"]
        results.at[target_idx, "match_mapping_notes"] = (
            label if note in (None, pd.NA) else f"{note}|{label}"
        )
        return True

    unmatched_indices = results.index[results["match_date_source"] == "unmatched"]
    for idx in unmatched_indices:
        if attempt_copy(idx - 1, idx, "up"):
            continue
        attempt_copy(idx + 1, idx, "down")

    return results


def assign_unmatched_match_dates(df: pd.DataFrame, flag: str = "heuristic_offset") -> pd.DataFrame:
    """
    Assign missing match_date values for rows flagged as ``unmatched``.

    This function processes the DataFrame tournament by tournament (based on
    ``tourney_id``). For each tournament it determines the earliest round present
    (R128, R64, R32, R16 or RR) and uses typical scheduling offsets to estimate
    when each subsequent round takes place relative to the tournament start date.

    When a date is imputed for an unmatched row, ``match_date_source`` is set to
    the value of ``flag`` (default: ``"heuristic_offset"``) and an annotation
    is appended to ``match_mapping_notes``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least the following columns: ``tourney_id``,
        ``tourney_date``, ``tourney_level``, ``round``, ``match_date``,
        ``match_date_source``.
    flag : str, optional
        Label to use in ``match_date_source`` for imputed dates.  Defaults to
        ``"heuristic_offset"``.

    Returns
    -------
    pd.DataFrame
        A copy of the input DataFrame with ``match_date`` values filled in and
        updated ``match_date_source`` where applicable.
    """
    df = df.copy()
    # Prepare datetime columns
    df["tourney_date_dt"] = pd.to_datetime(df["tourney_date"], errors="coerce")
    df["match_date_dt"] = pd.to_datetime(df["match_date"], errors="coerce")
    df.loc[df["match_date_dt"].notna(), "match_date_dt"] = (
        df.loc[df["match_date_dt"].notna(), "match_date_dt"].dt.tz_localize(None)
    )

    # Define round order for identifying the starting round
    round_order: Dict[str, int] = {
        "RR": 0,
        "R128": 1,
        "R96": 1,
        "R64": 2,
        "R48": 2,
        "R32": 3,
        "R24": 3,
        "R16": 4,
        "QF": 5,
        "BR": 6,
        "SF": 7,
        "F": 8,
    }

    # Offset tables keyed by (tournament level, starting round)
    offset_maps: Dict[Tuple[str, str], Dict[str, int]] = {
        ("G", "R128"): {"R128": 0, "R64": 3, "R32": 5, "R16": 7, "QF": 9, "SF": 11, "F": 13},
        ("G", "R64"): {"R64": 0, "R32": 3, "R16": 5, "QF": 7, "SF": 9, "F": 11},
        ("M", "R128"): {"R128": 2, "R96": 2, "R64": 3, "R32": 4, "R16": 5, "QF": 6, "SF": 7, "F": 8},
        ("M", "R96"): {"R96": 2, "R64": 3, "R32": 4, "R16": 5, "QF": 6, "SF": 7, "F": 8},
        ("M", "R64"): {"R64": 1, "R32": 2, "R16": 3, "QF": 4, "SF": 5, "F": 6},
        ("A", "R64"): {"R64": 0, "R32": 1, "R16": 2, "QF": 4, "SF": 5, "F": 6},
        ("A", "R32"): {"R32": 0, "R16": 1, "QF": 3, "SF": 4, "F": 5},
        ("A", "R16"): {"R16": 0, "QF": 2, "SF": 3, "F": 4},
    }

    def build_fallback_map(start_round: str) -> Dict[str, int]:
        sequence = ["RR", "R128", "R96", "R64", "R48", "R32", "R24", "R16", "QF", "BR", "SF", "F"]
        offset = 0
        fallback = {}
        if start_round in sequence:
            for rnd in sequence[sequence.index(start_round) :]:
                fallback[rnd] = offset
                offset += 1
        else:
            fallback[start_round] = 0
        return fallback

    def select_offset_map(level: str, start_round: str) -> Dict[str, int]:
        if start_round == "RR":
            # group stage events: RR matches on day1, BR/SF day5, final day6
            return {"RR": 1, "BR": 5, "SF": 5, "F": 6}
        if (level, start_round) in offset_maps:
            return offset_maps[(level, start_round)]
        return build_fallback_map(start_round)

    # Process each tournament separately
    for tid, idxs in df.groupby("tourney_id").groups.items():
        group = df.loc[idxs]
        level = group["tourney_level"].dropna().iloc[0] if group["tourney_level"].notna().any() else "A"
        rounds = group["round"].dropna().unique()
        if rounds.size == 0:
            continue
        start_round = min(rounds, key=lambda r: round_order.get(r, 99))
        offset_map = select_offset_map(level, start_round)
        known = group[group["match_date_dt"].notna()]
        if not known.empty:
            earliest = known.sort_values("match_date_dt").iloc[0]
            base_offset = offset_map.get(earliest["round"], 0)
            base_date = earliest["match_date_dt"] - timedelta(days=base_offset)
        else:
            base_date = group["tourney_date_dt"].iloc[0]
        # fill missing dates
        for idx in idxs:
            if df.at[idx, "match_date_source"] != "unmatched" and pd.notna(df.at[idx, "match_date"]):
                continue
            rnd = df.at[idx, "round"]
            days = offset_map.get(rnd)
            assigned_date = base_date if days is None else base_date + timedelta(days=days)
            assigned_ts = pd.Timestamp(assigned_date).tz_localize(None)
            df.at[idx, "match_date"] = assigned_ts
            df.at[idx, "match_date_dt"] = assigned_ts
            df.at[idx, "match_date_source"] = flag
            note = df.at[idx, "match_mapping_notes"]
            new_note = flag if note in (None, pd.NA) else f"{note}|{flag}"
            df.at[idx, "match_mapping_notes"] = new_note

    return df.drop(columns=["tourney_date_dt", "match_date_dt"], errors="ignore")


def enrich_with_flashscore_dates(
    tml_df: pd.DataFrame,
    *,
    flashscore_df: Optional[pd.DataFrame] = None,
    flashscore_path: Optional[Path] = None,
    manual_rounds_df: Optional[pd.DataFrame] = None,
    manual_rounds_path: Optional[Path] = None,
    train_heuristics: bool = False,
) -> FlashscoreEnrichmentResult:
    """
    Enrich a TML dataframe with match dates from Flashscore, manual overrides,
    neighbour copying and offset heuristics.

    The pipeline performs the following steps:

    1. Loads Flashscore data (CSV) and manual round overrides.
    2. Matches TML entries to Flashscore entries and copies over match dates.
    3. Applies manual overrides to fill in specific rounds.
    4. Copies dates from neighbouring matches within the same tournament and round.
    5. Fills in any remaining missing dates using ``assign_unmatched_match_dates``.

    Parameters
    ----------
    tml_df : pd.DataFrame
        Source tournament match list.
    flashscore_df : Optional[pd.DataFrame]
        Preloaded Flashscore matches; if None, the latest file from disk is used.
    flashscore_path : Optional[Path]
        Directory override for Flashscore files.
    manual_rounds_df : Optional[pd.DataFrame]
        Preloaded manual date overrides.
    manual_rounds_path : Optional[Path]
        Path to manual overrides CSV.
    train_heuristics : bool, default False
        Placeholder for future heuristics training (unused).

    Returns
    -------
    FlashscoreEnrichmentResult
        Containing the enriched DataFrame, a summary of how dates were assigned,
        and a snapshot of rows still unmatched (if any).
    """
    required_cols = {"tourney_id", "winner_name", "loser_name", "round"}
    missing = required_cols - set(tml_df.columns)
    if missing:
        raise ValueError(f"TML dataframe missing columns: {sorted(missing)}")

    flash_df = flashscore_df if flashscore_df is not None else load_latest_flashscore_matches(flashscore_path)
    manual_df = manual_rounds_df if manual_rounds_df is not None else load_manual_round_dates(manual_rounds_path)

    flash_prepared = _prepare_flashscore_dataframe(flash_df)
    tml_prepared = _prepare_tml_dataframe(tml_df)

    LOGGER.info("Attempting Flashscore match-date alignment on %s matches.", len(tml_prepared))

    aligned_df, unmatched = _assign_flashscore_matches(tml_prepared, flash_prepared)
    LOGGER.info("Flashscore matches assigned: %s", (aligned_df["match_date_source"] == "flashscore").sum())

    manual_applied_df, unmatched_after_manual = _apply_manual_round_dates(unmatched, manual_df)
    aligned_df.update(manual_applied_df)

    aligned_df = _copy_neighbor_dates(aligned_df)

    # After Flashscore, manual overrides and neighbour copy, assign offsets to remaining unmatched
    aligned_df = assign_unmatched_match_dates(aligned_df, flag="heuristic_offset")

    unmatched_final = aligned_df.loc[aligned_df["match_date_source"] == "unmatched"].copy()

    summary = {
        "total": len(aligned_df),
        "flashscore": int((aligned_df["match_date_source"] == "flashscore").sum()),
        "manual": int((aligned_df["match_date_source"] == "manual").sum()),
        "heuristic_copy_up": int((aligned_df["match_date_source"] == "heuristic_copy_up").sum()),
        "heuristic_copy_down": int((aligned_df["match_date_source"] == "heuristic_copy_down").sum()),
        "heuristic_offset": int((aligned_df["match_date_source"] == "heuristic_offset").sum()),
        "unmatched": int((aligned_df["match_date_source"] == "unmatched").sum()),
    }

    # Normalise date/time columns back to datetime with consistent timezone handling
    # Ensure match_date is timezone-naive (date-only semantics)
    if "match_date" in aligned_df.columns:
        md = pd.to_datetime(aligned_df["match_date"], errors="coerce")
        # If the result is tz-aware, convert to UTC then drop tz
        try:
            # This works when md has a tz-aware dtype
            if hasattr(md.dtype, "tz") and md.dtype.tz is not None:
                md = md.dt.tz_convert("UTC").dt.tz_localize(None)
            else:
                # md may be naive datetime64[ns]
                md = md.dt.tz_localize(None)
        except Exception:
            # Fallback for object-typed series with mixed tz awareness
            md = md.apply(
                lambda x: (
                    x.tz_convert("UTC").tz_localize(None)
                    if isinstance(x, pd.Timestamp) and getattr(x, "tz", None) is not None
                    else x
                )
            )
        aligned_df["match_date"] = md
    if "match_time_utc" in aligned_df.columns:
        aligned_df["match_time_utc"] = pd.to_datetime(aligned_df["match_time_utc"], errors="coerce", utc=True)

    aligned_df = aligned_df.drop(columns=["winner_key", "loser_key", "home_key", "away_key"], errors="ignore")

    unmatched_snapshot = aligned_df.loc[aligned_df["match_date_source"] == "unmatched"].copy()

    return FlashscoreEnrichmentResult(
        dataframe=aligned_df,
        summary=summary,
        unmatched=unmatched_snapshot,
    )
