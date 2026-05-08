"""
Firecrawl web search helper with simple disk-based caching.
Caching avoids repeated API calls for identical queries.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path(__file__).resolve().parents[3] / ".cache" / "firecrawl"
CACHE_TTL_SECONDS = 60 * 60 * 6  # 6 hours
FIRECRAWL_URL = "https://api.firecrawl.dev/v1/search"


def _cache_key(query: str) -> str:
    return hashlib.md5(query.lower().strip().encode()).hexdigest()


def _cache_path(query: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{_cache_key(query)}.json"


def _load_cache(query: str) -> list[str] | None:
    path = _cache_path(query)
    if not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > CACHE_TTL_SECONDS:
        path.unlink(missing_ok=True)
        return None
    with open(path) as f:
        return json.load(f)


def _save_cache(query: str, results: list[str]) -> None:
    with open(_cache_path(query), "w") as f:
        json.dump(results, f)


def firecrawl_search(query: str, limit: int = 10) -> list[str]:
    """
    Search the web via Firecrawl and return a list of result snippets.
    Results are cached on disk for CACHE_TTL_SECONDS to save API calls.
    """
    if not query or not isinstance(query, str):
        raise ValueError("query must be a non-empty string")

    cached = _load_cache(query)
    if cached is not None:
        print(f"[Firecrawl] Cache hit for: {query!r}")
        return cached

    api_key = os.getenv("FIRECRAWL_API_KEY")
    if not api_key:
        raise EnvironmentError("FIRECRAWL_API_KEY not set in environment / .env file")

    payload = {
        "query": query,
        "limit": limit,
        "lang": "en",
        "country": "us",
        "timeout": 60000,
        "ignoreInvalidURLs": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    resp = requests.post(FIRECRAWL_URL, json=payload, headers=headers, timeout=70)
    resp.raise_for_status()

    raw: dict = resp.json()

    # Extract markdown / snippet text from each result
    results: list[str] = []
    for item in raw.get("data", []):
        snippet = (
            item.get("markdown")
            or item.get("description")
            or item.get("url")
            or ""
        )
        if snippet:
            results.append(snippet.strip())

    _save_cache(query, results)
    return results
