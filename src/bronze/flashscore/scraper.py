from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

_DATA_BLOB_PATTERN = re.compile(r"data:\s*`([^`]+)`")

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;"
        "q=0.9,image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}

# Flashscore exposes up to five sets for tennis matches.
_SET_KEY_PAIRS: tuple[tuple[str, str], ...] = (
    ("BA", "BB"),
    ("BC", "BD"),
    ("BE", "BF"),
    ("BG", "BH"),
    ("BI", "BJ"),
    ("BK", "BL"),
    ("BM", "BN"),
    ("BO", "BP"),
)

__all__ = [
    "FlashscoreScraper",
    "FlashscoreScraperError",
    "FlashscoreHttpError",
    "FlashscoreParsingError",
    "extract_data_blob",
    "parse_flashscore_matches",
]


class FlashscoreScraperError(RuntimeError):
    """Base class for Flashscore scraping errors."""


class FlashscoreHttpError(FlashscoreScraperError):
    """Raised when Flashscore responds with a non-success HTTP code."""

    def __init__(self, url: str, status_code: int, message: str | None = None) -> None:
        self.url = url
        self.status_code = status_code
        detail = f"{url} -> HTTP {status_code}"
        if message:
            detail = f"{detail}: {message}"
        super().__init__(detail)


class FlashscoreParsingError(FlashscoreScraperError):
    """Raised when the Flashscore HTML payload cannot be decoded."""


@dataclass(slots=True)
class FlashscoreMatch:
    """Parsed representation of a single Flashscore match entry."""

    match_id: str
    round_name: Optional[str]
    scheduled_ts_utc: pd.Timestamp
    actual_start_ts_utc: pd.Timestamp
    match_ts_utc: pd.Timestamp
    status_code: Optional[int]
    stage_code: Optional[int]
    best_of_sets: Optional[int]
    home_player_id: Optional[str]
    home_player_name: Optional[str]
    home_player_slug: Optional[str]
    home_player_country: Optional[str]
    home_player_seed: Optional[int]
    away_player_id: Optional[str]
    away_player_name: Optional[str]
    away_player_slug: Optional[str]
    away_player_country: Optional[str]
    away_player_seed: Optional[int]
    score: Optional[str]
    set_scores: tuple[tuple[Optional[int], Optional[int]], ...]

    def to_record(
        self,
        *,
        tourney_id: str | None,
        flashscore_url: str | None,
    ) -> dict[str, object]:
        record: dict[str, object] = {
            "flashscore_match_id": self.match_id,
            "round_name": self.round_name,
            "match_status_code": self.status_code,
            "round_code": self.stage_code,
            "best_of_sets": self.best_of_sets,
            "scheduled_start_utc": self.scheduled_ts_utc,
            "actual_start_utc": self.actual_start_ts_utc,
            "match_timestamp_utc": self.match_ts_utc,
            "score": self.score,
        }

        match_ts = self.match_ts_utc
        if pd.notna(match_ts):
            record["match_date"] = match_ts.date().isoformat()
            record["match_time_utc"] = match_ts.strftime("%H:%M:%S")
        else:
            record["match_date"] = None
            record["match_time_utc"] = None

        if self.set_scores:
            record["set_scores"] = list(self.set_scores)

        record.update(
            {
                "home_player_id": self.home_player_id,
                "home_player_name": self.home_player_name,
                "home_player_slug": self.home_player_slug,
                "home_player_country": self.home_player_country,
                "home_player_seed": self.home_player_seed,
                "away_player_id": self.away_player_id,
                "away_player_name": self.away_player_name,
                "away_player_slug": self.away_player_slug,
                "away_player_country": self.away_player_country,
                "away_player_seed": self.away_player_seed,
            }
        )

        if tourney_id is not None:
            record["tourney_id"] = tourney_id
        if flashscore_url is not None:
            record["flashscore_url"] = flashscore_url

        return record


def extract_data_blob(html: str) -> str:
    """
    Return the Flashscore encoded payload (`data: `...``) from the HTML page.
    """
    if "\x00" in html:
        html = html.replace("\x00", "")
    match = _DATA_BLOB_PATTERN.search(html)
    if not match:
        raise FlashscoreParsingError("Could not locate Flashscore data blob in HTML")
    return match.group(1)


def parse_flashscore_matches(
    data_blob: str,
    *,
    tourney_id: str | None = None,
    flashscore_url: str | None = None,
    min_year: int | None = None,
) -> list[dict[str, object]]:
    """
    Parse the Flashscore data blob and return a list of normalized match records.
    """
    if "\x00" in data_blob:
        data_blob = data_blob.replace("\x00", "")

    records: list[dict[str, object]] = []
    for raw in _iter_blocks(data_blob):
        match_id = raw.get("AA")
        if not match_id:
            continue  # skip metadata blocks
        parsed = _parse_match_block(raw)
        if parsed is None:
            continue
        if min_year is not None and pd.notna(parsed.match_ts_utc):
            if parsed.match_ts_utc.year < int(min_year):
                continue
        records.append(
            parsed.to_record(tourney_id=tourney_id, flashscore_url=flashscore_url)
        )
    return records


def _iter_blocks(data_blob: str) -> Iterator[dict[str, str]]:
    for block in data_blob.split("~"):
        if not block:
            continue
        tokens = block.split("¬")
        pairs: dict[str, str] = {}
        for token in tokens:
            if "÷" not in token:
                continue
            key, value = token.split("÷", 1)
            if key:
                pairs[key] = value
        yield pairs


def _parse_match_block(raw: dict[str, str]) -> FlashscoreMatch | None:
    match_id = raw.get("AA")
    if not match_id:
        return None

    scheduled_ts = _parse_timestamp(raw.get("AD"))
    actual_ts = _parse_timestamp(raw.get("AO"))
    match_ts = actual_ts if pd.notna(actual_ts) else scheduled_ts

    set_scores = tuple(_extract_set_scores(raw))
    score = _format_score(set_scores)

    return FlashscoreMatch(
        match_id=match_id,
        round_name=raw.get("ER"),
        scheduled_ts_utc=scheduled_ts,
        actual_start_ts_utc=actual_ts,
        match_ts_utc=match_ts,
        status_code=_parse_optional_int(raw.get("AB")),
        stage_code=_parse_optional_int(raw.get("AC")),
        best_of_sets=_parse_optional_int(raw.get("AS")),
        home_player_id=raw.get("PX") or raw.get("JA"),
        home_player_name=_pick_name(raw, ("FH", "AE", "CX")),
        home_player_slug=raw.get("WU"),
        home_player_country=raw.get("FU") or raw.get("CC"),
        home_player_seed=_parse_optional_int(raw.get("AG") or raw.get("AT")),
        away_player_id=raw.get("PY") or raw.get("JB"),
        away_player_name=_pick_name(raw, ("FK", "AF")),
        away_player_slug=raw.get("WV"),
        away_player_country=raw.get("FV"),
        away_player_seed=_parse_optional_int(raw.get("AH") or raw.get("AU")),
        score=score,
        set_scores=set_scores,
    )


def _pick_name(raw: dict[str, str], candidates: Iterable[str]) -> Optional[str]:
    for key in candidates:
        value = raw.get(key)
        if value:
            return value
    return None


def _parse_optional_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _parse_timestamp(value: Optional[str]) -> pd.Timestamp:
    if value is None:
        return pd.NaT
    value = value.strip()
    if not value or value == "0":
        return pd.NaT
    try:
        integer = int(float(value))
    except ValueError:
        LOGGER.debug("Invalid timestamp payload encountered: %r", value)
        return pd.NaT
    return pd.to_datetime(integer, unit="s", utc=True)


def _extract_set_scores(raw: dict[str, str]) -> Iterator[tuple[Optional[int], Optional[int]]]:
    for home_key, away_key in _SET_KEY_PAIRS:
        home = _parse_optional_int(raw.get(home_key))
        away = _parse_optional_int(raw.get(away_key))
        if home is None and away is None:
            continue
        yield (home, away)


def _format_score(
    sets: Iterable[tuple[Optional[int], Optional[int]]]
) -> Optional[str]:
    formatted: list[str] = []
    for home, away in sets:
        if home is None or away is None:
            continue
        formatted.append(f"{home}-{away}")
    if not formatted:
        return None
    return " ".join(formatted)


def _build_proxy_dict(proxy: Optional[str]) -> Optional[dict[str, str]]:
    if not proxy:
        return None
    proxy = proxy.strip()
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


class FlashscoreScraper:
    """
    Lightweight scraper for Flashscore tournament result pages.
    """

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        headers: Optional[dict[str, str]] = None,
        session: Optional[requests.Session] = None,
        verify: bool = True,
    ) -> None:
        self.timeout = timeout
        self.verify = verify
        self._session = session or requests.Session()
        merged_headers = dict(_DEFAULT_HEADERS)
        if headers:
            merged_headers.update(headers)
        self._session.headers.update(merged_headers)

    @property
    def session(self) -> requests.Session:
        return self._session

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "FlashscoreScraper":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def fetch_html(self, url: str, *, proxy: Optional[str] = None) -> str:
        proxies = _build_proxy_dict(proxy)
        try:
            response = self._session.get(
                url,
                timeout=self.timeout,
                proxies=proxies,
                verify=self.verify,
            )
        except requests.RequestException as exc:  # noqa: BLE001
            raise FlashscoreHttpError(url, -1, str(exc)) from exc

        if response.status_code != 200:
            raise FlashscoreHttpError(url, response.status_code, response.text[:200])

        return response.text

    def scrape_tournament(
        self,
        url: str,
        *,
        tourney_id: str | None = None,
        min_year: int | None = None,
        proxy: Optional[str] = None,
    ) -> pd.DataFrame:
        html = self.fetch_html(url, proxy=proxy)
        data_blob = extract_data_blob(html)
        records = parse_flashscore_matches(
            data_blob,
            tourney_id=tourney_id,
            flashscore_url=url,
            min_year=min_year,
        )
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        timestamp_cols = [
            "scheduled_start_utc",
            "actual_start_utc",
            "match_timestamp_utc",
        ]
        for col in timestamp_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        return df

