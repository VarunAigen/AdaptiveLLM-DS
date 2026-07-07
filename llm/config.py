"""
AdaptiveLLM-DS — LLM Configuration

Centralised configuration for the language model, including
model loading, generation parameters, and provider abstraction.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for the LLM backend."""

    model_name: str = os.getenv("LLM_MODEL_NAME", "google/flan-t5-large")
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    top_p: float = 0.9
    device: str = "auto"  # "cpu", "cuda", "auto"

    # Fallback: if True, use rule-based selector when LLM is unavailable
    enable_fallback: bool = True

    # Cache settings
    cache_enabled: bool = True
    cache_ttl: int = int(os.getenv("REDIS_TTL", "3600"))


# Singleton config instance
_config: Optional[LLMConfig] = None


def get_llm_config() -> LLMConfig:
    """Return the global LLM configuration (lazy singleton)."""
    global _config
    if _config is None:
        _config = LLMConfig()
        logger.info("LLM config initialized: model=%s, max_tokens=%d", _config.model_name, _config.max_tokens)
    return _config
