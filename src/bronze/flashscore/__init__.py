"""
Flashscore scraping and enrichment helpers.
"""

from .matching import (
    FlashscoreEnrichmentResult,
    enrich_with_flashscore_dates,
    load_latest_flashscore_matches,
)
from .scraper import FlashscoreHttpError, FlashscoreScraper, FlashscoreScraperError
from .utils import build_flashscore_url, flashscore_tournaments_dataframe

__all__ = [
    "enrich_with_flashscore_dates",
    "load_latest_flashscore_matches",
    "FlashscoreEnrichmentResult",
    "FlashscoreScraper",
    "FlashscoreScraperError",
    "FlashscoreHttpError",
    "build_flashscore_url",
    "flashscore_tournaments_dataframe",
]
