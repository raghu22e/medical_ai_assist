"""
YouTube Data API client. Falls back to a clearly-labeled mock result set
when YOUTUBE_API_KEY is not configured, so the rest of the app (query
generation, ranking, UI cards) can be built and tested without a key.

CRITICAL: this is the ONLY place video URLs/IDs are produced. The LLM
must never be asked to invent a URL - callers always get real API results
or an explicit mock/empty state.

------------------------------------------------------------------------
ABOUT THE QUOTA - why the cache below is not optional

A YouTube Data API project gets 10,000 quota units per day by default, and
`search.list` costs **100 units per call**. That is only 100 searches a
day for the whole application, shared across every user.

The pipeline generates up to `YOUTUBE_MAX_QUERIES` searches per analysis,
so without caching a demo would exhaust the day's quota after roughly
thirty uploads and then silently show no videos - during a presentation,
with no obvious cause.

So responses are cached on disk by (query, language). Repeated or
overlapping analyses cost nothing, and the cache survives restarts.
Quota exhaustion is also detected explicitly and logged as such, rather
than disappearing into a generic error.
------------------------------------------------------------------------
"""

import json
import os
import threading
import time

from config.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_cache: dict[str, dict] | None = None

_CACHE_PATH = os.path.join(config.CACHE_DIR, "youtube_search.json")

_LANG_CODES = {"English": "en", "Telugu": "te", "Tamil": "ta"}


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------


def _cache_key(query: str, language: str, max_results: int) -> str:
    return f"{language}::{max_results}::{query.strip().lower()}"


def _load_cache() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    with _lock:
        if _cache is not None:
            return _cache
        try:
            with open(_CACHE_PATH, "r", encoding="utf-8") as f:
                _cache = json.load(f)
        except (FileNotFoundError, ValueError):
            _cache = {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read the YouTube cache, starting fresh: %s", exc)
            _cache = {}
        return _cache


def _save_cache() -> None:
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        with open(_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(_cache or {}, f)
    except Exception as exc:  # noqa: BLE001
        # A cache that cannot be written is a performance problem, not a
        # correctness one.
        logger.warning("Could not write the YouTube cache: %s", exc)


def _cache_get(key: str) -> list[dict] | None:
    entry = _load_cache().get(key)
    if not entry:
        return None
    age_hours = (time.time() - entry.get("stored_at", 0)) / 3600.0
    if age_hours > config.YOUTUBE_CACHE_TTL_HOURS:
        return None
    return entry.get("results")


def _cache_put(key: str, results: list[dict]) -> None:
    with _lock:
        cache = _load_cache()
        cache[key] = {"stored_at": time.time(), "results": results}
        _save_cache()


def cache_stats() -> dict:
    cache = _load_cache()
    return {"entries": len(cache), "path": _CACHE_PATH, "ttl_hours": config.YOUTUBE_CACHE_TTL_HOURS}


# ----------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------


def _mock_search(query: str, language: str, max_results: int) -> list[dict]:
    return [
        {
            "title": f"[MOCK] Educational video about: {query}",
            "video_id": "mock_id",
            "url": "#",
            "thumbnail": "",
            "channel": "[MOCK] Sahayak Dev Channel",
            "description": (
                "This is placeholder data because YOUTUBE_API_KEY is not set. "
                "Configure it in .env to fetch real videos."
            ),
            "_api_rank": i,
        }
        for i in range(min(max_results, 2))
    ]


def _is_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "quota" in text or "dailylimitexceeded" in text or "ratelimitexceeded" in text


def search_videos(query: str, language: str = "English", max_results: int = 4) -> list[dict]:
    if not query or not query.strip():
        return []

    if not config.YOUTUBE_CONFIGURED:
        return _mock_search(query, language, max_results)

    key = _cache_key(query, language, max_results)
    cached = _cache_get(key)
    if cached is not None:
        logger.info("YouTube cache hit for %r.", query)
        return cached

    try:
        from googleapiclient.discovery import build

        youtube = build(
            "youtube", "v3", developerKey=config.YOUTUBE_API_KEY, cache_discovery=False
        )
        # relevanceLanguage biases results toward the requested language when possible.
        response = (
            youtube.search()
            .list(
                part="snippet",
                q=query,
                type="video",
                maxResults=max_results,
                relevanceLanguage=_LANG_CODES.get(language, "en"),
                safeSearch="strict",
            )
            .execute()
        )

        results = []
        for rank, item in enumerate(response.get("items", [])):
            video_id = item.get("id", {}).get("videoId")
            if not video_id:
                continue
            snippet = item.get("snippet", {})
            results.append(
                {
                    "title": snippet.get("title", ""),
                    "video_id": video_id,
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "thumbnail": snippet.get("thumbnails", {}).get("medium", {}).get("url", ""),
                    "channel": snippet.get("channelTitle", ""),
                    "description": snippet.get("description", ""),
                    "_api_rank": rank,
                }
            )

        _cache_put(key, results)
        return results

    except Exception as exc:  # noqa: BLE001
        if _is_quota_error(exc):
            logger.error(
                "YouTube API quota exhausted for today - video recommendations are "
                "disabled until it resets (midnight Pacific Time). Each search costs "
                "100 of the 10,000 daily units. Cached queries still work."
            )
        else:
            logger.error("YouTube API search failed: %s", exc)
        return []
