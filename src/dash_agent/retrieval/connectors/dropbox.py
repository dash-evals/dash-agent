"""Dropbox file connector for the retrieval pipeline.

Fetches file content and metadata from Dropbox via the v2 API. Used by
the context retriever to pull enterprise documents that match a query's
semantic embedding. Files are fetched on-demand and chunked before being
added to the vector store.

Path resolution:
The Dropbox API returns paths in the format "/Folder/Subfolder/File.pdf".
We normalize these to a canonical form and maintain a local path cache
to avoid redundant API calls for recently-resolved paths.

Known issue (AGENT-6):
When the Dropbox API is slow (>3s response time), the reasoning pipeline
may proceed without waiting for the connector response and hallucinate
file paths that look plausible but don't exist. The current mitigation is
a hard timeout with a structured error return, but we're investigating a
circuit breaker pattern that would fall back to cached file listings when
the API is degraded. See the AGENT-6 Jira ticket for the full analysis.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DROPBOX_API_BASE = "https://api.dropboxapi.com/2"
DROPBOX_CONTENT_BASE = "https://content.dropboxapi.com/2"
DEFAULT_TIMEOUT = 5.0


@dataclass
class DropboxFile:
    path: str
    name: str
    content: bytes
    size: int
    content_type: str
    rev: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PathEntry:
    path: str
    name: str
    is_folder: bool
    size: int = 0
    modified: str = ""


class PathCache:
    """LRU-style cache for resolved Dropbox paths.

    Avoids redundant list_folder calls for paths the agent has recently
    accessed. Entries expire after 10 minutes to stay reasonably fresh
    with actual folder contents.
    """

    def __init__(self, max_entries: int = 500, ttl_seconds: int = 600) -> None:
        self._cache: dict[str, tuple[float, list[PathEntry]]] = {}
        self._max = max_entries
        self._ttl = ttl_seconds

    def get(self, folder_path: str) -> list[PathEntry] | None:
        entry = self._cache.get(folder_path)
        if entry is None:
            return None
        cached_at, entries = entry
        if time.monotonic() - cached_at > self._ttl:
            del self._cache[folder_path]
            return None
        return entries

    def put(self, folder_path: str, entries: list[PathEntry]) -> None:
        if len(self._cache) >= self._max:
            oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
            del self._cache[oldest_key]
        self._cache[folder_path] = (time.monotonic(), entries)


class DropboxConnector:
    """Fetches files and folder listings from the Dropbox v2 API.

    Authenticates using an OAuth2 access token scoped to the user's
    Dropbox account (provided by the Dash platform after the user
    connects their Dropbox in the Dash settings UI).
    """

    def __init__(self, access_token: str, timeout: float = DEFAULT_TIMEOUT) -> None:
        self._token = access_token
        self._timeout = timeout
        self._path_cache = PathCache()
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={"Authorization": f"Bearer {access_token}"},
        )

    async def get_file(self, path: str) -> DropboxFile:
        start = time.monotonic()
        normalized = self._normalize_path(path)

        try:
            resp = await self._client.post(
                f"{DROPBOX_CONTENT_BASE}/files/download",
                headers={"Dropbox-API-Arg": f'{{"path": "{normalized}"}}'},
            )
            resp.raise_for_status()
        except httpx.TimeoutException:
            latency = (time.monotonic() - start) * 1000
            logger.error("dropbox_timeout", extra={"path": normalized, "latency_ms": latency})
            raise
        except httpx.HTTPStatusError as exc:
            logger.error("dropbox_api_error", extra={"path": normalized, "status": exc.response.status_code})
            raise

        api_result = resp.headers.get("dropbox-api-result", "{}")
        import json
        metadata = json.loads(api_result)

        return DropboxFile(
            path=normalized,
            name=metadata.get("name", normalized.split("/")[-1]),
            content=resp.content,
            size=len(resp.content),
            content_type=metadata.get("content_type", "application/octet-stream"),
            rev=metadata.get("rev", ""),
            metadata=metadata,
        )

    async def list_folder(self, path: str) -> list[PathEntry]:
        normalized = self._normalize_path(path)

        cached = self._path_cache.get(normalized)
        if cached is not None:
            return cached

        resp = await self._client.post(
            f"{DROPBOX_API_BASE}/files/list_folder",
            json={"path": normalized, "limit": 200},
        )
        resp.raise_for_status()
        data = resp.json()

        entries = [
            PathEntry(
                path=e["path_display"],
                name=e["name"],
                is_folder=e[".tag"] == "folder",
                size=e.get("size", 0),
                modified=e.get("server_modified", ""),
            )
            for e in data.get("entries", [])
        ]

        self._path_cache.put(normalized, entries)
        return entries

    @staticmethod
    def _normalize_path(path: str) -> str:
        """Normalize a Dropbox path to canonical lowercase form.

        Dropbox paths are case-insensitive but the API expects lowercase.
        We also strip trailing slashes and ensure a leading slash.
        """
        path = path.strip().rstrip("/")
        if not path.startswith("/"):
            path = "/" + path
        return path.lower()

    async def close(self) -> None:
        await self._client.aclose()
