"""
ml/llm_utils.py

Thin wrapper utilities for calling an LLM from the Dallas ML pipeline.

Goals:
- Centralize all OpenAI / LLM wiring.
- Keep core scripts usable without an API key or extra deps.

Usage patterns:
- Call `is_configured()` before doing any LLM work.
- Use `call_json_llm` for structured JSON responses.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from dotenv import load_dotenv  # type: ignore[import]

# Load environment variables from a local .env file if present so that
# OPENAI_API_KEY and related settings can be configured without having
# to export them in the shell for every run.
load_dotenv()


class LLMNotConfiguredError(RuntimeError):
    """Raised when LLM usage is requested but not configured."""


@dataclass
class LLMConfig:
    model: str
    api_key: str


def _load_config(
    model_env: str = "OPENAI_MODEL",
    default_model: str = "gpt-5-mini",
    api_key_env: str = "OPENAI_API_KEY",
) -> Optional[LLMConfig]:
    api_key = os.getenv(api_key_env)
    if not api_key:
        return None
    model = os.getenv(model_env, default_model)
    return LLMConfig(model=model, api_key=api_key)


def is_configured() -> bool:
    """Return True if an API key is present for LLM use."""
    return _load_config() is not None


_CLIENT = None  # cached OpenAI client instance


def _get_openai_client(config: LLMConfig):
    """
    Import and construct an OpenAI client.

    Kept lazy to avoid hard dependency when users do not need LLM features.
    """
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    try:
        from openai import OpenAI  # type: ignore[import]
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise LLMNotConfiguredError(
            "openai package is required for LLM features. "
            "Install with: pip install openai"
        ) from exc

    _CLIENT = OpenAI(api_key=config.api_key)
    return _CLIENT


def call_json_llm(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Call an LLM and parse a JSON object from its response.

    The model is instructed to respond with pure JSON. The caller is
    responsible for defining the expected schema in the prompts.
    """
    config = _load_config()
    if config is None:
        raise LLMNotConfiguredError(
            "LLM not configured. Set OPENAI_API_KEY to enable LLM features."
        )

    if model:
        config.model = model

    client = _get_openai_client(config)

    completion = client.chat.completions.create(
        model=config.model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = completion.choices[0].message.content or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse LLM JSON response: {content!r}") from exc


def summarize_exception(exc: Exception) -> str:
    """Return a short, user-facing description of an exception."""
    return f"{exc.__class__.__name__}: {exc}"
