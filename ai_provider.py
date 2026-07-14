"""
ai_provider.py — THE SEAM.

This is the only module in the project that knows which LLM provider/model
is being used. Everything else (main.py) calls complete(...) and never
touches Groq/Gemini/Ollama specifics directly.

Switching providers = changing AI_PROVIDER in .env. Nothing else changes.
"""

import os
import time
import logging
from typing import Tuple, Dict, Callable

import httpx

logger = logging.getLogger("ai_provider")


# ---------------------------------------------------------------------------
# Errors — used to decide retry behavior in one place
# ---------------------------------------------------------------------------

class AIError(Exception):
    """Base error for anything that comes out of complete()."""


class AIBadRequest(AIError):
    """4xx (except 429) — our fault (bad prompt/schema). Never retry."""


class AIRetryableError(AIError):
    """429 or 5xx — transient. Safe to retry with backoff."""


# ---------------------------------------------------------------------------
# Public price lists (USD per 1M tokens). Update these if pricing changes —
# this is exactly the kind of thing that goes stale, so it's isolated here.
# Ollama is local/free; we still track tokens for the habit, cost = 0.
# ---------------------------------------------------------------------------

PRICING = {
    "groq": {
        "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
        "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    },
    "gemini": {
        "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
        "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    },
    "ollama": {
        "default": {"input": 0.0, "output": 0.0},
    },
}


def _estimate_cost(provider: str, usage: Dict) -> float:
    model = usage.get("model", "default")
    table = PRICING.get(provider, {})
    prices = table.get(model) or table.get("default") or {"input": 0.0, "output": 0.0}
    cost = (
        (usage.get("input_tokens", 0) / 1_000_000) * prices["input"]
        + (usage.get("output_tokens", 0) / 1_000_000) * prices["output"]
    )
    return round(cost, 6)


# ---------------------------------------------------------------------------
# Provider implementations. Each takes (system, user, timeout) and returns
# (raw_text, usage_dict). usage_dict must have input_tokens/output_tokens/model.
# Each raises AIBadRequest for 400s and AIRetryableError for 429/5xx.
# ---------------------------------------------------------------------------

def _groq_complete(system: str, user: str, timeout: float) -> Tuple[str, Dict]:
    api_key = api_key = os.environ["GROQ_API_KEY"]
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    url = "https://api.groq.com/openai/v1/chat/completions"

    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
        timeout=timeout,
    )

    if resp.status_code == 429 or resp.status_code >= 500:
        raise AIRetryableError(f"groq {resp.status_code}: {resp.text[:300]}")
    if resp.status_code >= 400:
        raise AIBadRequest(f"groq {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return text, {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "model": model,
    }


def _gemini_complete(system: str, user: str, timeout: float) -> Tuple[str, Dict]:
    api_key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )

    resp = httpx.post(
        url,
        json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"response_mime_type": "application/json", "temperature": 0.2},
        },
        timeout=timeout,
    )

    if resp.status_code == 429 or resp.status_code >= 500:
        raise AIRetryableError(f"gemini {resp.status_code}: {resp.text[:300]}")
    if resp.status_code >= 400:
        raise AIBadRequest(f"gemini {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    usage_meta = data.get("usageMetadata", {})
    return text, {
        "input_tokens": usage_meta.get("promptTokenCount", 0),
        "output_tokens": usage_meta.get("candidatesTokenCount", 0),
        "model": model,
    }


def _ollama_complete(system: str, user: str, timeout: float) -> Tuple[str, Dict]:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.2")

    try:
        resp = httpx.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=timeout,
        )
    except httpx.ConnectError as e:
        raise AIRetryableError(f"ollama connection failed (is it running?): {e}")

    if resp.status_code == 429 or resp.status_code >= 500:
        raise AIRetryableError(f"ollama {resp.status_code}: {resp.text[:300]}")
    if resp.status_code >= 400:
        raise AIBadRequest(f"ollama {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    text = data["message"]["content"]
    return text, {
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "model": model,
    }


_PROVIDERS: Dict[str, Callable[[str, str, float], Tuple[str, Dict]]] = {
    "groq": _groq_complete,
    "gemini": _gemini_complete,
    "ollama": _ollama_complete,
}


# ---------------------------------------------------------------------------
# Public interface — this is the ONLY function the rest of the app calls.
# ---------------------------------------------------------------------------

def complete(
    user_prompt: str,
    system_prompt: str,
    timeout: float = 15.0,
    max_retries: int = 2,
) -> Tuple[str, Dict]:
    """
    Call the configured LLM provider and return (raw_text, usage_dict).

    usage_dict contains: provider, model, input_tokens, output_tokens,
    estimated_cost_usd.

    Retry policy: 429/5xx get retried with exponential backoff (max_retries
    attempts beyond the first try). 400s are never retried — that's a bug in
    our prompt, not a transient failure.
    """
    provider = os.getenv("AI_PROVIDER", "groq").lower()
    if provider not in _PROVIDERS:
        raise AIError(f"Unknown AI_PROVIDER '{provider}'. Choose one of: {list(_PROVIDERS)}")
    fn = _PROVIDERS[provider]

    attempt = 0
    last_err: Exception = AIError("no attempts made")

    while attempt <= max_retries:
        try:
            text, usage = fn(system_prompt, user_prompt, timeout)
            usage["provider"] = provider
            usage["estimated_cost_usd"] = _estimate_cost(provider, usage)
            return text, usage

        except AIBadRequest:
            # Never retry — surface immediately.
            raise

        except (AIRetryableError, httpx.TimeoutException) as e:
            last_err = e
            attempt += 1
            if attempt > max_retries:
                break
            backoff = 0.5 * (2 ** (attempt - 1))
            logger.warning(
                f"provider={provider} event=retryable_error attempt={attempt} "
                f"backoff_s={backoff} error={e}"
            )
            time.sleep(backoff)

    raise AIError(f"{provider} call failed after {attempt} attempt(s): {last_err}")