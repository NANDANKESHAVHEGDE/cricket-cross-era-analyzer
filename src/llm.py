"""
Thin LiteLLM wrapper.

LiteLLM gives one interface over many providers (OpenAI, Anthropic, local, ...),
so the model is swappable via the LLM_MODEL env var. If no API key is present,
`available()` returns False and callers fall back to deterministic behaviour --
which means the whole pipeline still runs and the repo is demonstrable offline.
"""
from __future__ import annotations

import json
import os

import litellm

DEFAULT_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


def available() -> bool:
    """True if some provider key is configured."""
    return any(
        os.environ.get(k)
        for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_API_KEY", "LITELLM_API_KEY")
    )


def complete(system: str, user: str, model: str | None = None, temperature: float = 0.4) -> str:
    resp = litellm.completion(
        model=model or DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return resp["choices"][0]["message"]["content"]


def complete_json(system: str, user: str, model: str | None = None) -> list | dict:
    """Ask for JSON and parse it, stripping accidental code fences."""
    raw = complete(system + "\nRespond with ONLY valid JSON, no prose, no fences.",
                   user, model=model, temperature=0.5)
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)
