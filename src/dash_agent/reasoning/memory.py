"""Agent memory persistence layer.

Provides session-scoped and cross-session memory for the reasoning pipeline.
Memory entries allow the agent to recall prior interactions, avoid repeating
tool calls, and build on earlier conclusions within a conversation.

Design (AGENT-4):
- Each memory entry is keyed by (session_id, entry_id) and stored in Redis
  with a configurable TTL.
- Within a session, the agent can store "working memory" (intermediate
  conclusions, tool results) that persists across reasoning steps.
- Cross-session memory uses a longer TTL and is scoped to (user_id, org_id)
  for multi-tenant isolation.
- Memory retrieval is embedding-based: the pipeline queries memory with the
  current question and retrieves the most relevant prior entries, similar
  to how context retrieval works for documents.

Redis schema:
- Session memory: `dash:mem:session:{session_id}:{entry_id}` (TTL: 1 hour)
- Cross-session:  `dash:mem:user:{org_id}:{user_id}:{entry_id}` (TTL: 7 days)
- Entry value: JSON blob with content, embedding, timestamp, and metadata
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import numpy as np
import redis

from dash_agent.config import RedisConfig

logger = logging.getLogger(__name__)

SESSION_TTL = 3600
CROSS_SESSION_TTL = 7 * 86400


@dataclass
class MemoryEntry:
    entry_id: str = field(default_factory=lambda: uuid4().hex[:12])
    content: str = ""
    embedding: list[float] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    entry_type: str = "working"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemorySearchResult:
    entries: list[MemoryEntry]
    latency_ms: float


class MemoryStore:
    """Redis-backed memory store for agent session and cross-session recall.

    Supports two access patterns:
    1. Append/read by key — for sequential working memory within a step
    2. Similarity search — for retrieving relevant prior memories by
       embedding distance, used when the pipeline needs to decide whether
       a question was already partially answered earlier in the session.
    """

    def __init__(self, redis_config: RedisConfig) -> None:
        self._client = redis.from_url(
            redis_config.url,
            socket_timeout=redis_config.socket_timeout,
        )
        self._session_prefix = "dash:mem:session"
        self._user_prefix = "dash:mem:user"

    def store_session_entry(
        self, session_id: str, entry: MemoryEntry, ttl: int = SESSION_TTL
    ) -> None:
        key = f"{self._session_prefix}:{session_id}:{entry.entry_id}"
        value = json.dumps({
            "content": entry.content,
            "embedding": entry.embedding,
            "timestamp": entry.timestamp,
            "entry_type": entry.entry_type,
            "metadata": entry.metadata,
        })
        self._client.setex(key, ttl, value)

    def get_session_entries(self, session_id: str) -> list[MemoryEntry]:
        pattern = f"{self._session_prefix}:{session_id}:*"
        entries: list[MemoryEntry] = []
        for key in self._client.scan_iter(match=pattern, count=100):
            raw = self._client.get(key)
            if raw is None:
                continue
            data = json.loads(raw)
            entry_id = key.decode().rsplit(":", 1)[-1] if isinstance(key, bytes) else key.rsplit(":", 1)[-1]
            entries.append(MemoryEntry(
                entry_id=entry_id,
                content=data["content"],
                embedding=data.get("embedding", []),
                timestamp=data.get("timestamp", 0),
                entry_type=data.get("entry_type", "working"),
                metadata=data.get("metadata", {}),
            ))
        entries.sort(key=lambda e: e.timestamp)
        return entries

    def search_session_memory(
        self,
        session_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> MemorySearchResult:
        """Find the most relevant memory entries by cosine similarity.

        This is a brute-force scan over session entries — acceptable because
        session memory is bounded (typically <50 entries). For cross-session
        memory with larger cardinality, we'd need a vector index.
        """
        start = time.monotonic()
        entries = self.get_session_entries(session_id)

        if not query_embedding or not entries:
            return MemorySearchResult(entries=[], latency_ms=0)

        query_vec = np.array(query_embedding, dtype=np.float32)
        scored: list[tuple[float, MemoryEntry]] = []

        for entry in entries:
            if not entry.embedding:
                continue
            entry_vec = np.array(entry.embedding, dtype=np.float32)
            similarity = float(np.dot(query_vec, entry_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(entry_vec) + 1e-8
            ))
            scored.append((similarity, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_entries = [entry for _, entry in scored[:top_k]]
        latency = (time.monotonic() - start) * 1000

        return MemorySearchResult(entries=top_entries, latency_ms=latency)

    def store_cross_session_entry(
        self, org_id: str, user_id: str, entry: MemoryEntry
    ) -> None:
        key = f"{self._user_prefix}:{org_id}:{user_id}:{entry.entry_id}"
        value = json.dumps({
            "content": entry.content,
            "embedding": entry.embedding,
            "timestamp": entry.timestamp,
            "entry_type": entry.entry_type,
            "metadata": entry.metadata,
        })
        self._client.setex(key, CROSS_SESSION_TTL, value)

    def clear_session(self, session_id: str) -> int:
        """Delete all memory entries for a session. Returns count deleted."""
        pattern = f"{self._session_prefix}:{session_id}:*"
        count = 0
        for key in self._client.scan_iter(match=pattern, count=100):
            self._client.delete(key)
            count += 1
        return count
