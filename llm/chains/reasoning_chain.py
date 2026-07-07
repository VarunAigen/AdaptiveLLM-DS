"""
AdaptiveLLM-DS — LangChain Reasoning Chain

Orchestrates the full prompt chain using LangChain's
SequentialChain pattern:
  1. Task Classification
  2. Domain Detection
  3. Model Ranking

This module provides the LangChain-native integration path.
The LLM Engine (backend/services/llm_engine.py) can use either
this chain or direct HuggingFace inference.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ReasoningChain:
    """
    LangChain-based reasoning chain for the AdaptiveLLM-DS pipeline.

    This provides the structured chain orchestration when LangChain
    is available. Falls back to direct inference otherwise.
    """

    def __init__(self):
        self._chain = None
        self._initialized = False

    def initialize(self, model_name: str = "google/flan-t5-large"):
        """
        Initialize the LangChain chain with the specified model.

        This is lazy-loaded to avoid import overhead at startup.
        """
        if self._initialized:
            return

        try:
            from langchain.chains import SequentialChain
            from langchain.prompts import PromptTemplate
            from langchain_community.llms.huggingface_pipeline import (
                HuggingFacePipeline,
            )
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

            logger.info("Initializing LangChain reasoning chain with %s", model_name)

            # Load HuggingFace model
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            pipe = pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=1024,
            )

            llm = HuggingFacePipeline(pipeline=pipe)

            # Define prompt templates
            self._task_prompt = PromptTemplate(
                input_variables=["metadata"],
                template=(
                    "You are an expert data scientist. Given this dataset metadata:\n"
                    "{metadata}\n\n"
                    "Classify the ML task type as one of: classification, regression, "
                    "clustering, time_series, anomaly_detection.\n"
                    "Respond with ONLY the task type."
                ),
            )

            self._domain_prompt = PromptTemplate(
                input_variables=["metadata"],
                template=(
                    "Given this dataset metadata:\n{metadata}\n\n"
                    "Identify the business domain as one of: healthcare, finance, "
                    "retail, telecom, manufacturing, marketing, energy, general.\n"
                    "Respond with ONLY the domain name."
                ),
            )

            self._llm = llm
            self._initialized = True
            logger.info("LangChain reasoning chain initialized successfully")

        except ImportError as exc:
            logger.warning("LangChain not available: %s", exc)
        except Exception as exc:
            logger.warning("Failed to initialize reasoning chain: %s", exc)

    def classify_task(self, metadata_json: str) -> Optional[str]:
        """Run task classification through the chain."""
        if not self._initialized:
            return None
        try:
            result = self._llm.invoke(self._task_prompt.format(metadata=metadata_json))
            return result.strip().lower()
        except Exception as exc:
            logger.warning("Chain task classification failed: %s", exc)
            return None

    def detect_domain(self, metadata_json: str) -> Optional[str]:
        """Run domain detection through the chain."""
        if not self._initialized:
            return None
        try:
            result = self._llm.invoke(self._domain_prompt.format(metadata=metadata_json))
            return result.strip().lower()
        except Exception as exc:
            logger.warning("Chain domain detection failed: %s", exc)
            return None

    @property
    def is_available(self) -> bool:
        """Check if the chain is properly initialized."""
        return self._initialized
