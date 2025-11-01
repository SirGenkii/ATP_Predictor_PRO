"""Archive des utilitaires d'extraction seed/entry depuis les PDFs tournois.

Ce module provient de l'ancien projet et sera réintégré lorsque nous
aurons besoin de reconstruire les seeds/entries en production.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import requests

from src import config

try:
    from openai import OpenAI  # type: ignore
except ImportError:  # pragma: no cover - handled at runtime when the feature is invoked
    OpenAI = None  # type: ignore[misc]

try:  # Optional dependency reused from mass prediction to keep normalization consistent
    from src.mass_prediction.text import normalize_text as _mass_normalize_text
except ImportError:  # pragma: no cover - available in production environments
    _mass_normalize_text = None


LOGGER = logging.getLogger(__name__)


_LOGGER_CONFIGURED = False


def _configure_logger() -> None:
    global _LOGGER_CONFIGURED
    if _LOGGER_CONFIGURED:
        return
    log_path = Path(config.PDF_TOURNAMENT_LOG_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.DEBUG)
    LOGGER.propagate = False
    _LOGGER_CONFIGURED = True


_configure_logger()

PROMPT_TEMPLATE = (
    "Tu es un expert tennis. Analyse le document PDF contenant le tableau principal d'un tournoi ATP.\n"
    "Renvoyer exclusivement du JSON valide, sans texte additionnel, suivant exactement cette structure :\n"
    "{\n"
    '  "players": [\n'
    "    {\n"
    '      "player_name": "Prénom Nom",\n'
    '      "seed": entier | null,\n'
    '      "entry": "DA" | "Q" | "WC" | "LL" | "SE" | "PR" | "Alt" | "SR" | "A" | null\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "Consignes :\n"
    "- player_name doit être au format « Prénom Nom » complet.\n"
    "- seed vaut null si le joueur n'est pas tête de série.\n"
    "- entry vaut null (ou DA) pour une entrée directe si l'information n'est pas fournie explicitement.\n"
    "- Pour les noms tronqués dans le PDF, restitue le nom complet lorsque c'est évident (ex: « DJOKOVIC, N… » → « Novak Djokovic »).\n"
    "- Inclue tous les joueurs du tableau principal, même ceux sans seed.\n"
    "- Ne mentionne pas la qualification ou les détails de tour supplémentaires dans les champs.\n"
    "- Aucune explication ou commentaire en dehors du JSON.\n"
)


class SeedEntryExtractionError(RuntimeError):
    """Raised when seed/entry information cannot be extracted for a tournament."""


@dataclass(frozen=True)
class TournamentPlayerSeedEntry:
    player_name: str
    seed: Optional[int]
    entry: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "player_name": self.player_name,
            "seed": self.seed,
            "entry": self.entry,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "TournamentPlayerSeedEntry":
        seed_value = payload.get("seed")
        try:
            seed_int = int(seed_value) if seed_value not in (None, "", "null") else None
        except (TypeError, ValueError):
            seed_int = None

        entry_value = payload.get("entry")
        if isinstance(entry_value, str):
            entry_clean = entry_value.strip()
            entry_normalized = entry_clean.upper() if entry_clean else None
        else:
            entry_normalized = None

        player_name_value = payload.get("player_name") or payload.get("name")
        if not player_name_value:
            raise ValueError(f"player_name manquant dans {payload!r}")

        return TournamentPlayerSeedEntry(
            player_name=str(player_name_value).strip(),
            seed=seed_int,
            entry=entry_normalized,
        )


def _ensure_openai_client() -> Any:
    if OpenAI is None:  # pragma: no cover - depends on optional dependency
        raise ImportError("Le package 'openai' est requis pour cette fonctionnalité.")
    api_key = config.PDF_TOURNAMENT_OPENAI_API_KEY
    if not api_key:
        raise SeedEntryExtractionError("La clé PDF_TOURNAMENT_OPENAI_API_KEY est absente du fichier .env.")
    return OpenAI(api_key=api_key)


def split_tourney_id(tourney_id: str) -> Tuple[str, str]:
    clean = tourney_id.strip()
    if "-" in clean:
        year_part, identifier = clean.split("-", 1)
    elif "_" in clean:
        year_part, identifier = clean.split("_", 1)
    else:
        raise ValueError(f"Format tourney_id inattendu: {tourney_id!r}")
    year = year_part.strip()
    code = identifier.strip()
    if not year.isdigit():
        raise ValueError(f"Année invalide extraite de {tourney_id!r}")
    if not code:
        raise ValueError(f"Identifiant tournoi invalide: {tourney_id!r}")
    return year, code


def build_pdf_url(tourney_id: str) -> str:
    year, code = split_tourney_id(tourney_id)

    url = f"https://www.protennislive.com/posting/{year}/{code}/mds.pdf"

    LOGGER.debug(f"Url created : {url}")

    return url


def download_pdf(url: str, *, timeout: int = 30) -> bytes:
    response = requests.get(url, timeout=timeout)
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:  # pragma: no cover - network failure path
        raise SeedEntryExtractionError(f"Erreur HTTP en téléchargeant {url}: {exc}") from exc
    content_type = response.headers.get("Content-Type", "")
    if "pdf" not in content_type.lower():
        LOGGER.debug("Contenu inattendu pour %s (Content-Type: %s)", url, content_type)
    return response.content


def _collect_response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    fragments: List[str] = []
    output = getattr(response, "output", None)
    if isinstance(output, Sequence):
        for item in output:
            content = getattr(item, "content", None)
            if not isinstance(content, Sequence):
                continue
            for chunk in content:
                chunk_type = getattr(chunk, "type", None)
                chunk_text = getattr(chunk, "text", None)
                if chunk_type == "output_text" and isinstance(chunk_text, str):
                    fragments.append(chunk_text)
    combined = "".join(fragments).strip()
    return combined


def extract_players_from_pdf(
    pdf_bytes: bytes,
    *,
    model: Optional[str] = None,
    prompt: str = PROMPT_TEMPLATE,
) -> List[TournamentPlayerSeedEntry]:
    client = _ensure_openai_client()
    model_name = model or config.PDF_TOURNAMENT_OPENAI_MODEL
    max_output_tokens = config.PDF_TOURNAMENT_MAX_OUTPUT_TOKENS

    response = None
    used_params: Dict[str, Any] | None = None
    last_exception: Exception | None = None

    for attempt in range(2):
        upload = client.files.create(
            file=("draw.pdf", pdf_bytes, "application/pdf"),
            purpose="assistants",
        )
        try:
            base_kwargs = {
                "model": model_name,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_file", "file_id": upload.id},
                        ],
                    }
                ],
                "max_output_tokens": max_output_tokens,
            }

            if model_name.lower().startswith("gpt-5"):
                request_kwargs = dict(base_kwargs)
                request_kwargs["response_format"] = {"type": "json_object"}
                try:
                    response = client.responses.create(**request_kwargs)
                    used_params = {"response_format": "json_object"}
                except TypeError:
                    request_kwargs.pop("response_format", None)
                    response = client.responses.create(**request_kwargs)
                    used_params = {}
            else:
                request_kwargs = dict(base_kwargs)
                request_kwargs["temperature"] = 0
                try:
                    response = client.responses.create(**request_kwargs)
                    used_params = {"temperature": 0}
                except TypeError:
                    request_kwargs.pop("temperature", None)
                    response = client.responses.create(**request_kwargs)
                    used_params = {}

            if response is not None:
                break
        except Exception as exc:  # noqa: BLE001
            last_exception = exc
            status_code = getattr(exc, "status_code", None)
            if attempt == 0 and status_code == 500:
                LOGGER.warning(
                    "Réponse OpenAI 500 lors de la création (model=%s). Nouvelle tentative avec un fichier neuf.",
                    model_name,
                )
                response = None
                continue
            raise
        finally:
            try:
                client.files.delete(upload.id)
                LOGGER.debug("Fichier PDF temporaire supprimé (%s)", upload.id)
            except Exception:  # pragma: no cover - clean-up best effort
                LOGGER.debug("Impossible de supprimer le fichier temporaire %s", upload.id, exc_info=True)

    if response is None:
        if last_exception is not None:
            raise last_exception
        raise RuntimeError("Impossible d'obtenir une réponse OpenAI.")

    #LOGGER.debug("Objet réponse OpenAI: %s", response)

    response_text = _collect_response_text(response)
    if not response_text:
        LOGGER.error(
            "Réponse vide du modèle OpenAI (model=%s, params=%s, tokens=%s, status=%s)",
            model_name,
            used_params,
            base_kwargs.get("max_output_tokens"),
            getattr(response, "status", None),
        )
        raise SeedEntryExtractionError("Réponse vide du modèle OpenAI.")

    LOGGER.debug(
        "Réponse brute OpenAI (model=%s, params=%s, tokens=%s): %s",
        model_name,
        used_params,
        base_kwargs.get("max_output_tokens"),
        response_text,
    )
    print(f"[OpenAI raw response preview] {response_text[:500]}")

    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise SeedEntryExtractionError(f"JSON retourné invalide : {exc}") from exc

    players_payload = payload.get("players")
    if not isinstance(players_payload, Iterable):
        raise SeedEntryExtractionError("Le JSON ne contient pas de liste 'players'.")

    players: List[TournamentPlayerSeedEntry] = []
    for raw_player in players_payload:
        if not isinstance(raw_player, Mapping):
            continue
        try:
            players.append(TournamentPlayerSeedEntry.from_dict(raw_player))
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Impossible d'interpréter un joueur: %s", exc, exc_info=True)

    if not players:
        raise SeedEntryExtractionError("Aucun joueur interprété à partir du PDF.")

    return players


def _cache_dir() -> Path:
    directory = Path(config.PDF_TOURNAMENT_CACHE_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _cache_path_for_tourney(tourney_id: str) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", tourney_id.strip())
    return _cache_dir() / f"{safe_name}.json"


def save_players_to_cache(
    tourney_id: str,
    players: Sequence[TournamentPlayerSeedEntry],
    *,
    source_pdf_url: str,
    model_used: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    payload: Dict[str, Any] = {
        "tourney_id": tourney_id,
        "source_pdf_url": source_pdf_url,
        "model": model_used or config.PDF_TOURNAMENT_OPENAI_MODEL,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "players": [player.to_dict() for player in players],
    }
    if extra:
        payload["extra"] = dict(extra)

    cache_path = _cache_path_for_tourney(tourney_id)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return cache_path


def load_players_from_cache(
    tourney_id: str,
) -> Optional[Tuple[List[TournamentPlayerSeedEntry], Dict[str, Any]]]:
    cache_path = _cache_path_for_tourney(tourney_id)
    if not cache_path.exists():
        return None

    try:
        cached_payload = json.loads(cache_path.read_text())
    except json.JSONDecodeError:
        LOGGER.warning("Cache corrompu pour %s, suppression", cache_path)
        cache_path.unlink(missing_ok=True)
        return None

    raw_players = cached_payload.get("players")
    if not isinstance(raw_players, Iterable):
        LOGGER.warning("Cache invalide pour %s, champs 'players' absent.", cache_path)
        return None

    players: List[TournamentPlayerSeedEntry] = []
    for raw in raw_players:
        if not isinstance(raw, Mapping):
            continue
        try:
            players.append(TournamentPlayerSeedEntry.from_dict(raw))
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("Entrée cache ignorée pour %s: %s", cache_path, exc)

    if not players:
        return None

    metadata = {
        "cache_path": str(cache_path),
        "model": cached_payload.get("model"),
        "source_pdf_url": cached_payload.get("source_pdf_url"),
        "generated_at": cached_payload.get("generated_at"),
        "extra": cached_payload.get("extra"),
    }
    return players, metadata


def get_or_fetch_tournament_players(
    tourney_id: str,
    *,
    use_cache: bool = True,
    force_refresh: bool = False,
    model: Optional[str] = None,
    pdf_url: Optional[str] = None,
) -> Tuple[List[TournamentPlayerSeedEntry], bool, Dict[str, Any]]:
    if use_cache and not force_refresh:
        cached = load_players_from_cache(tourney_id)
        if cached:
            players, metadata = cached
            metadata.setdefault("from_cache", True)
            return players, True, metadata

    url = pdf_url or build_pdf_url(tourney_id)
    pdf_bytes = download_pdf(url)
    players = extract_players_from_pdf(pdf_bytes, model=model)
    cache_path = save_players_to_cache(
        tourney_id,
        players,
        source_pdf_url=url,
        model_used=model,
    )
    metadata = {
        "from_cache": False,
        "cache_path": str(cache_path),
        "source_pdf_url": url,
    }
    return players, False, metadata


_LOOKUP_CACHE: Dict[str, Dict[str, TournamentPlayerSeedEntry]] = {}


def get_player_lookup(
    tourney_id: str,
    *,
    force_refresh: bool = False,
) -> Dict[str, TournamentPlayerSeedEntry]:
    if not force_refresh:
        cached = _LOOKUP_CACHE.get(tourney_id)
        if cached is not None:
            return cached

    players, _, _ = get_or_fetch_tournament_players(
        tourney_id,
        use_cache=True,
        force_refresh=force_refresh,
    )
    lookup = build_player_lookup(players)
    _LOOKUP_CACHE[tourney_id] = lookup
    return lookup


def _normalize_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value or "")
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    lowered = ascii_only.lower()
    replaced = re.sub(r"[^a-z0-9]+", " ", lowered)
    collapsed = " ".join(replaced.split())
    return collapsed


def _normalize_tournament_value(value: str) -> str:
    text = str(value or "")
    if _mass_normalize_text is not None:
        return _mass_normalize_text(text)
    return _normalize_text(text)


def normalize_player_name(name: str) -> str:
    return _normalize_text(name)


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        return cleaned in {"", "nan", "none", "null"}
    return False


def build_player_lookup(
    players: Sequence[TournamentPlayerSeedEntry],
    *,
    include_original: bool = True,
) -> Dict[str, TournamentPlayerSeedEntry]:
    lookup: Dict[str, TournamentPlayerSeedEntry] = {}
    for player in players:
        key = normalize_player_name(player.player_name)
        if key:
            lookup[key] = player
        if include_original:
            lookup[player.player_name] = player
    return lookup


def resolve_player_seed_entry(
    players_lookup: Mapping[str, TournamentPlayerSeedEntry],
    player_name: str,
) -> Optional[TournamentPlayerSeedEntry]:
    candidate = players_lookup.get(player_name)
    if candidate:
        return candidate
    normalized = normalize_player_name(player_name)
    return players_lookup.get(normalized)


def _parse_date_like(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
        try:
            return datetime.strptime(value[:10], "%Y-%m-%d")
        except ValueError:
            return datetime.min
    return datetime.min


def latest_completed_tournament_ids(
    rows: Iterable[Mapping[str, Any]],
    *,
    limit: int = 3,
) -> List[str]:
    rows_list = list(rows)
    ordered_ids: List[str] = []
    seen: set[str] = set()
    for row in reversed(rows_list):
        round_value = row.get("round")
        if not round_value:
            continue
        if str(round_value).strip().upper() != "F":
            continue
        tourney_id = row.get("tourney_id")
        if not tourney_id:
            continue
        tourney_id_str = str(tourney_id)
        if tourney_id_str in seen:
            continue
        seen.add(tourney_id_str)
        ordered_ids.append(tourney_id_str)
        if len(ordered_ids) >= limit:
            break
    return ordered_ids


def normalize_tournament_name(name: str) -> str:
    return _normalize_tournament_value(name)


def _extract_int(value: Any) -> Optional[int]:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        clean = value.strip()
        if not clean:
            return None
        try:
            return int(float(clean))
        except ValueError:
            return None
    return None


def _tournament_variants(name: str) -> List[str]:
    base = _normalize_tournament_value(name)
    tokens = base.split()
    variants: Set[str] = {base}

    if tokens and tokens[0] in {"atp", "wta", "itf"}:
        variants.add(" ".join(tokens[1:]))

    no_digits = [token for token in tokens if not token.isdigit()]
    if no_digits:
        variants.add(" ".join(no_digits))

    stopwords = {"tour", "series", "masters", "open"}
    stripped = [token for token in tokens if token not in stopwords]
    if stripped:
        variants.add(" ".join(stripped))

    return [variant for variant in variants if variant]


def _prepare_catalog_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    entry = dict(row)
    norm_name = _normalize_tournament_value(entry.get("name"))
    norm_identifier = _normalize_tournament_value(entry.get("identifier"))
    norm_city = _normalize_tournament_value(entry.get("city"))

    entry["_norm_name"] = norm_name
    entry["_norm_identifier"] = norm_identifier
    entry["_norm_city"] = norm_city
    entry["_norm_name_tokens"] = set(norm_name.split()) if norm_name else set()
    entry["_norm_city_tokens"] = set(norm_city.split()) if norm_city else set()

    entry["_year"] = _extract_int(entry.get("year"))
    entry["_atp_id"] = _extract_int(entry.get("atp_id"))
    entry["_start_date"] = _parse_date_like(entry.get("start_date"))
    entry["_end_date"] = _parse_date_like(entry.get("end_date"))
    return entry


def _ensure_catalog_prepared(catalog_rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    prepared: List[Dict[str, Any]] = []
    for row in catalog_rows:
        if isinstance(row, Mapping) and "_norm_name" in row:
            prepared.append(dict(row))
        else:
            prepared.append(_prepare_catalog_row(row))
    return prepared


def _format_tourney_identifier(entry: Dict[str, Any], fallback_year: Optional[int]) -> Optional[str]:
    atp_id = entry.get("_atp_id")
    if atp_id is None:
        return None
    year = entry.get("_year") or fallback_year
    if year is None:
        return str(atp_id)
    return f"{year}-{atp_id}"


def prepare_tournament_catalog(catalog_rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return _ensure_catalog_prepared(catalog_rows)



def resolve_tourney_id_from_catalog(
    tournament_name: str,
    event_date: Any,
    catalog_rows: Iterable[Mapping[str, Any]],
) -> Optional[str]:
    prepared_catalog = _ensure_catalog_prepared(catalog_rows)

    if not tournament_name:
        return None

    event_dt = _parse_date_like(event_date)
    event_year = event_dt.year if event_dt else None

    variants = _tournament_variants(tournament_name)

    year_filtered = (
        [entry for entry in prepared_catalog if entry.get("_year") == event_year]
        if event_year is not None
        else prepared_catalog
    )
    search_space = year_filtered or prepared_catalog

    # Exact match shortcuts
    for variant in variants:
        for entry in search_space:
            if variant in {entry.get("_norm_name"), entry.get("_norm_identifier"), entry.get("_norm_city")}:
                identifier = _format_tourney_identifier(entry, event_year)
                if identifier:
                    return identifier

    best_score = 0.0
    best_entry: Optional[Dict[str, Any]] = None

    for variant in variants:
        variant_tokens = set(variant.split())
        for entry in search_space:
            base_strings = [
                entry.get("_norm_identifier"),
                entry.get("_norm_name"),
                entry.get("_norm_city"),
            ]
            base_strings = [s for s in base_strings if s]
            if not base_strings:
                continue
            ratio = max(difflib.SequenceMatcher(None, variant, s).ratio() for s in base_strings)
            score = ratio

            if variant_tokens and variant_tokens.issubset(
                entry.get("_norm_name_tokens", set()) | entry.get("_norm_city_tokens", set())
            ):
                score += 0.2

            if event_dt and entry.get("_start_date") and entry.get("_end_date"):
                start = entry["_start_date"]
                end = entry["_end_date"]
                if start and end and start <= event_dt <= end:
                    score += 0.1

            if event_year is not None and entry.get("_year") == event_year:
                score += 0.05

            if score > best_score:
                best_score = score
                best_entry = entry

    if best_entry and best_score >= 0.55:
        return _format_tourney_identifier(best_entry, event_year)
    return None


def resolve_seed_entry_for_players(
    tournament_name: str,
    event_date: Any,
    player_names: Sequence[str],
    catalog_rows: Iterable[Mapping[str, Any]],
    *,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> Tuple[str, Dict[str, Optional[TournamentPlayerSeedEntry]], Dict[str, Any]]:
    tourney_id = resolve_tourney_id_from_catalog(tournament_name, event_date, catalog_rows)
    if not tourney_id:
        raise SeedEntryExtractionError(
            f"Impossible de lier le tournoi '{tournament_name}' ({event_date}) au catalogue ATP."
        )

    refresh = force_refresh or not use_cache
    players, _, metadata = get_or_fetch_tournament_players(
        tourney_id,
        use_cache=use_cache,
        force_refresh=refresh,
    )

    lookup = _LOOKUP_CACHE.get(tourney_id)
    if refresh or lookup is None:
        lookup = build_player_lookup(players)
        _LOOKUP_CACHE[tourney_id] = lookup

    resolved: Dict[str, Optional[TournamentPlayerSeedEntry]] = {}
    for name in player_names:
        resolved[name] = resolve_player_seed_entry(lookup, name)

    info = dict(metadata)
    info.setdefault("tourney_id", tourney_id)
    info.setdefault("requested_name", tournament_name)
    info.setdefault("requested_date", event_date)
    return tourney_id, resolved, info


def aggregate_tournament_players(
    bronze_rows: Iterable[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    aggregated: Dict[str, Dict[str, Any]] = {}
    for row in bronze_rows:
        for role in ("winner", "loser"):
            name_key = f"{role}_name"
            seed_key = f"{role}_seed"
            entry_key = f"{role}_entry"
            name_value = row.get(name_key)
            if not name_value:
                continue
            normalized_name = normalize_player_name(str(name_value))
            current = aggregated.setdefault(
                normalized_name,
                {
                    "player_name": str(name_value),
                    "seed_values": set(),
                    "entry_values": set(),
                },
            )
            if seed_key in row:
                seed_value = row.get(seed_key)
                if not _is_missing_value(seed_value):
                    try:
                        current["seed_values"].add(int(float(seed_value)))
                    except (TypeError, ValueError):
                        LOGGER.debug("Valeur de seed inattendue pour %s: %r", name_value, seed_value)
            if entry_key in row:
                entry_value = row.get(entry_key)
                if _is_missing_value(entry_value):
                    continue
                entry_clean = str(entry_value).strip().upper()
                if entry_clean and entry_clean != "DA":
                    current["entry_values"].add(entry_clean)
    return aggregated


__all__ = [
    "SeedEntryExtractionError",
    "TournamentPlayerSeedEntry",
    "aggregate_tournament_players",
    "build_pdf_url",
    "build_player_lookup",
    "download_pdf",
    "extract_players_from_pdf",
    "get_or_fetch_tournament_players",
    "get_player_lookup",
    "latest_completed_tournament_ids",
    "load_players_from_cache",
    "normalize_player_name",
    "normalize_tournament_name",
    "prepare_tournament_catalog",
    "resolve_player_seed_entry",
    "resolve_seed_entry_for_players",
    "resolve_tourney_id_from_catalog",
    "save_players_to_cache",
    "split_tourney_id",
]
