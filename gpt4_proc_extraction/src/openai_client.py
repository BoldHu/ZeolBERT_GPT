"""Thin wrapper around the OpenAI Python SDK with retry semantics."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from tenacity import RetryError, retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from openai import OpenAI

try:  # Optional granular exceptions (newer SDKs expose these)
    from openai import APIError, APIStatusError, RateLimitError
    _RETRY_EXC = (APIError, APIStatusError, RateLimitError)
except Exception:  # pragma: no cover - fallback if symbols move
    _RETRY_EXC = (Exception,)

from .config import SETTINGS

LOGGER = logging.getLogger(__name__)
_CLIENT: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    """Instantiate a singleton OpenAI client."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    if not SETTINGS.has_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured. See .env.example.")
    client_kwargs: Dict[str, Any] = {"api_key": SETTINGS.openai_api_key}
    if SETTINGS.openai_base_url:
        client_kwargs["base_url"] = SETTINGS.openai_base_url
    _CLIENT = OpenAI(**client_kwargs)
    return _CLIENT


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    retry=retry_if_exception_type(_RETRY_EXC),
)
def chat_complete(messages: List[Dict[str, str]], model: str, seed: Optional[int] = None) -> str:
    """Call the OpenAI Chat Completions API and return the response text."""
    client = _get_client()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            top_p=1,
            response_format={"type": "json_object"},
            seed=seed,
        )
    except Exception as exc:
        LOGGER.error("OpenAI chat completion failed: %s", exc)
        raise
    choice = response.choices[0]
    content = choice.message.content or ""
    if not content:
        LOGGER.warning("Received empty completion for model %s", model)
    return content


def safe_chat_complete(messages: List[Dict[str, str]], model: str, seed: Optional[int] = None) -> str:
    """Invoke :func:`chat_complete` and unwrap tenacity errors for cleaner logs."""
    try:
        return chat_complete(messages=messages, model=model, seed=seed)
    except RetryError as exc:  # pragma: no cover - defensive
        raise exc.last_attempt.exception() from exc
