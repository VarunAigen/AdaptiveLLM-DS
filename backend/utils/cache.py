"""
AdaptiveLLM-DS — Redis Cache Utility

Provides LLM response caching keyed on metadata fingerprints.
Falls back gracefully to no-op when Redis is unavailable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

_redis_client = None
_redis_available = None


def _get_redis():
    """Lazy-initialize Redis connection."""
    global _redis_client, _redis_available

    if _redis_available is False:
        return None
    if _redis_client is not None:
        return _redis_client

    try:
        import redis

        host = os.getenv("REDIS_HOST", "localhost")
        port = int(os.getenv("REDIS_PORT", "6379"))
        _redis_client = redis.Redis(host=host, port=port, decode_responses=True)
        _redis_client.ping()
        _redis_available = True
        logger.info("Redis connected at %s:%d", host, port)
        return _redis_client
    except Exception as exc:
        logger.info("Redis not available (%s) — caching disabled", exc)
        _redis_available = False
        return None


def cache_key(prefix: str, data: dict[str, Any]) -> str:
    """Generate a deterministic cache key from a prefix and data dict."""
    content = json.dumps(data, sort_keys=True, default=str)
    fingerprint = hashlib.sha256(content.encode()).hexdigest()[:24]
    return f"adaptivellm:{prefix}:{fingerprint}"


def cache_get(key: str) -> Optional[Any]:
    """Retrieve a cached value. Returns None on miss or if Redis is unavailable."""
    client = _get_redis()
    if client is None:
        return None

    try:
        raw = client.get(key)
        if raw:
            return json.loads(raw)
    except Exception as exc:
        logger.warning("Cache GET failed for key %s: %s", key, exc)

    return None


def cache_set(key: str, value: Any, ttl: int | None = None) -> bool:
    """Store a value in cache. Returns True on success."""
    client = _get_redis()
    if client is None:
        return False

    if ttl is None:
        ttl = int(os.getenv("REDIS_TTL", "3600"))

    try:
        raw = json.dumps(value, default=str)
        client.setex(key, ttl, raw)
        return True
    except Exception as exc:
        logger.warning("Cache SET failed for key %s: %s", key, exc)
        return False


def cache_clear(prefix: str = "adaptivellm:*") -> int:
    """Clear all cached entries matching a prefix pattern. Returns count deleted."""
    client = _get_redis()
    if client is None:
        return 0

    try:
        keys = client.keys(prefix)
        if keys:
            return client.delete(*keys)
    except Exception as exc:
        logger.warning("Cache CLEAR failed: %s", exc)

    return 0
