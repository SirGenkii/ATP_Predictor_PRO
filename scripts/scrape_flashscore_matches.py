#!/usr/bin/env python3

"""
Fetch match schedules from Flashscore tournament result pages.

Example usage:

    python scripts/scrape_flashscore_matches.py \\
        --input data/raw/flashscore/03/all_tournaments_flashscore_corrected_20251018_175414.csv \\
        --output data/raw/flashscore/05/flashscore_matches_20251018_200000.csv
"""

from __future__ import annotations

import argparse
import itertools
import logging
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bronze.flashscore import FlashscoreHttpError, FlashscoreScraper, FlashscoreScraperError

LOGGER = logging.getLogger("flashscore_scraper")


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="CSV containing at least the tourney_id and flashscore_url columns",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination CSV for the aggregated match rows",
    )
    parser.add_argument(
        "--errors-output",
        type=Path,
        help="Optional CSV to store tournaments that failed to scrape",
    )
    parser.add_argument(
        "--tourney-id-column",
        default="tourney_id",
        help="Column name containing the Tennis Abstract tourney identifier",
    )
    parser.add_argument(
        "--url-column",
        default="flashscore_url",
        help="Column name containing the Flashscore URL",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=1990,
        help="Discard matches whose start year is earlier than this value",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only process the first N tournaments (useful for smoke tests)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N tournaments before scraping",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout passed to requests (seconds)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Sleep for this many seconds between tournaments",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum number of concurrent workers (default: 8)",
    )
    parser.add_argument(
        "--proxy",
        help="Explicit proxy URL (http://user:pass@host:port). Overrides --proxies-file.",
    )
    parser.add_argument(
        "--proxies-file",
        type=Path,
        help="File containing proxy URLs (one per line). Will be cycled between requests.",
    )
    parser.add_argument(
        "--shuffle-proxies",
        action="store_true",
        help="Shuffle the proxy list before starting (only when --proxies-file is used)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def load_proxies(path: Path, shuffle: bool) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as handle:
        proxies = [
            line.strip()
            for line in handle
            if line.strip() and not line.strip().startswith("#")
        ]
    if not proxies:
        raise ValueError(f"No proxies found in {path}")
    if shuffle:
        random.shuffle(proxies)
    return itertools.cycle(proxies)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    input_path: Path = args.input
    if not input_path.exists():
        LOGGER.error("Input CSV does not exist: %s", input_path)
        return 1

    try:
        input_df = pd.read_csv(input_path)
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Failed to read %s: %s", input_path, exc)
        return 1

    if args.url_column not in input_df.columns:
        LOGGER.error("Missing column '%s' in %s", args.url_column, input_path)
        return 1

    if args.tourney_id_column not in input_df.columns:
        LOGGER.error("Missing column '%s' in %s", args.tourney_id_column, input_path)
        return 1

    if args.offset:
        input_df = input_df.iloc[args.offset :].copy()

    if args.limit:
        input_df = input_df.head(args.limit).copy()

    proxy_cycle: Optional[Iterator[str]] = None
    if args.proxy:
        proxy_cycle = itertools.cycle([args.proxy])
    elif args.proxies_file:
        proxy_cycle = load_proxies(args.proxies_file, shuffle=args.shuffle_proxies)

    success_rows: list[pd.DataFrame] = []
    failure_rows: list[dict[str, object]] = []

    records = input_df.to_dict("records")
    if not records:
        LOGGER.warning("No tournaments to scrape after filtering.")
        output_df = pd.DataFrame()
    else:
        worker_count = max(1, min(args.max_workers, len(records)))
        LOGGER.info("Scraping %s tournaments with %s worker(s)", len(records), worker_count)

        proxy_lock = threading.Lock()
        per_task_delay = args.delay / worker_count if args.delay else 0.0

        def acquire_proxy() -> Optional[str]:
            if proxy_cycle is None:
                return None
            with proxy_lock:
                return next(proxy_cycle)

        def scrape_record(record: dict[str, object]):
            tourney_id = record.get(args.tourney_id_column)
            url = record.get(args.url_column)
            proxy_value = acquire_proxy()
            proxy_url = proxy_value.strip() if isinstance(proxy_value, str) else proxy_value

            metadata = {
                "tourney_id": tourney_id,
                "flashscore_url": url,
                "status_code": None,
                "error": None,
                "proxy": proxy_url,
            }

            if not isinstance(url, str) or not url.strip():
                metadata["error"] = "Missing Flashscore URL"
                return "error", metadata

            url = url.strip()
            if per_task_delay:
                time.sleep(per_task_delay)

            tourney_id_param = (
                str(tourney_id)
                if tourney_id is not None and pd.notna(tourney_id)
                else None
            )

            try:
                with FlashscoreScraper(timeout=args.timeout) as scraper:
                    matches_df = scraper.scrape_tournament(
                        url,
                        tourney_id=tourney_id_param,
                        min_year=args.min_year,
                        proxy=proxy_url,
                    )
            except FlashscoreHttpError as exc:
                metadata["error"] = str(exc)
                metadata["status_code"] = exc.status_code
                LOGGER.warning("HTTP error for %s (%s): %s", tourney_id, url, exc)
                return "error", metadata
            except FlashscoreScraperError as exc:
                metadata["error"] = str(exc)
                metadata["status_code"] = getattr(exc, "status_code", None)
                LOGGER.warning("Parsing error for %s (%s): %s", tourney_id, url, exc)
                return "error", metadata

            if matches_df.empty:
                metadata["error"] = "No matches parsed"
                LOGGER.warning("No matches parsed for %s (%s)", tourney_id, url)
                return "error", metadata

            match_count = len(matches_df)
            latest = (
                matches_df["match_date"].dropna().max()
                if "match_date" in matches_df.columns
                else None
            )
            LOGGER.info(
                "Scraped %s | %s -> %s matches (latest=%s)",
                tourney_id,
                url,
                match_count,
                latest,
            )
            return "matches", matches_df

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(scrape_record, record) for record in records]
            for idx, future in enumerate(as_completed(futures), start=1):
                kind, payload = future.result()
                if kind == "matches":
                    success_rows.append(payload)
                else:
                    failure_rows.append(payload)
                if idx % 20 == 0 or idx == len(records):
                    LOGGER.info("Progress: %s/%s", idx, len(records))

        if success_rows:
            output_df = pd.concat(success_rows, ignore_index=True)
        else:
            output_df = pd.DataFrame()

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    LOGGER.info("Wrote %s match rows to %s", len(output_df), output_path)

    if args.errors_output:
        errors_path = args.errors_output
        if failure_rows:
            errors_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(failure_rows).to_csv(errors_path, index=False)
            LOGGER.info("Wrote %s failures to %s", len(failure_rows), errors_path)
        else:
            LOGGER.info("No failures encountered -> not creating %s", errors_path)

    LOGGER.info("Scraping completed with %s successes / %s failures", len(success_rows), len(failure_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
