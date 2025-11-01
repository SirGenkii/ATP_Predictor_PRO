import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd


FLASHSCORE_BASE_URL = "https://www.flashscoreusa.com/tennis"


def slugify_flashscore_label(label: str) -> str:
    """
    Convert a tournament label to the slug used in Flashscore URLs.

    The heuristic tries to be lenient: accents are stripped, non alphanumeric
    characters are collapsed into hyphens and surrounding hyphens are trimmed.
    """
    if not isinstance(label, str):
        raise TypeError("label must be a string")

    normalized = unicodedata.normalize("NFKD", label)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")

    ascii_text = ascii_text.lower()
    ascii_text = ascii_text.replace("&", " and ")

    collapsed = re.sub(r"[^a-z0-9]+", "-", ascii_text)
    collapsed = re.sub(r"-{2,}", "-", collapsed).strip("-")

    return collapsed


def build_flashscore_url(slug: str, year: int, category: str = "atp-singles") -> str:
    """Return the Flashscore result page for a given slug/year pair."""
    if not slug:
        raise ValueError("slug must not be empty")

    return f"{FLASHSCORE_BASE_URL}/{category}/{slug}-{year}/results/"


def extract_tournament_year(tourney_id: str) -> Optional[int]:
    if not isinstance(tourney_id, str) or "-" not in tourney_id:
        return None
    prefix = tourney_id.split("-", 1)[0]
    if not prefix.isdigit():
        return None
    return int(prefix)


@dataclass(frozen=True)
class TournamentDescriptor:
    year: int
    tourney_id: str
    tourney_name: str
    flashscore_slug: str
    flashscore_url: str
    earliest_match_date: Optional[pd.Timestamp]

def iter_flashscore_tournaments(
    bronze_df: pd.DataFrame,
    min_year: int = 1988,
) -> Iterable[TournamentDescriptor]:
    """
    Yield tournament descriptors enriched with a Flashscore URL.
    """
    required_cols = {"tourney_id", "tourney_name", "tourney_date"}
    missing_cols = required_cols.difference(bronze_df.columns)
    if missing_cols:
        raise ValueError(f"bronze_df is missing required columns: {sorted(missing_cols)}")

    frame = bronze_df.copy()
    frame["tourney_date"] = pd.to_datetime(frame["tourney_date"], errors="coerce")
    frame["year"] = frame["tourney_id"].map(extract_tournament_year)
    frame = frame.dropna(subset=["year"])
    frame["year"] = frame["year"].astype(int)
    frame = frame[frame["year"] >= int(min_year)]

    grouped = (
        frame.sort_values("tourney_date")
        .groupby(["year", "tourney_id", "tourney_name"], dropna=False)
        .agg(earliest_match_date=("tourney_date", "min"))
        .reset_index()
    )

    for _, row in grouped.iterrows():
        slug = slugify_flashscore_label(row["tourney_name"])
        url = build_flashscore_url(slug, row["year"])
        yield TournamentDescriptor(
            year=row["year"],
            tourney_id=row["tourney_id"],
            tourney_name=row["tourney_name"],
            flashscore_slug=slug,
            flashscore_url=url,
            earliest_match_date=row["earliest_match_date"],
        )


def flashscore_tournaments_dataframe(
    bronze_df: pd.DataFrame,
    min_year: int = 1988,
) -> pd.DataFrame:
    """
    Convenience helper returning all descriptors as a DataFrame.
    """
    records = [
        {
            "year": item.year,
            "tourney_id": item.tourney_id,
            "tourney_name": item.tourney_name,
            "flashscore_slug": item.flashscore_slug,
            "flashscore_url": item.flashscore_url,
            "earliest_match_date": item.earliest_match_date,
        }
        for item in iter_flashscore_tournaments(bronze_df=bronze_df, min_year=min_year)
    ]
    return pd.DataFrame(records)
