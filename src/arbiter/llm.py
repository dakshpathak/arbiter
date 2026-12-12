"""Small OpenAI-compatible chat client for the judge and the simulated user.

Works with Groq, OpenRouter, Ollama, vLLM or OpenAI. Tries each model in order, backs off
on rate limits, and parses JSON replies even when the model wraps them in prose or fences.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_env: str | None = "GROQ_API_KEY"
    models: list[str] = Field(default_factory=lambda: ["llama-3.3-70b-versatile",
                                                       "llama-3.1-8b-instant"])
    temperature: float = 0.0
    timeout_s: float = 60.0
    max_retries: int = 3


class LLMError(Exception):
    pass


class ChatModel(Protocol):
    async def complete(self, messages: list[dict[str, str]], *, temperature: float | None = None
                       ) -> str: ...


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
        start = text.find("{", start + 1)
    for c in candidates:
        try:
            value = json.loads(c)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    raise LLMError(f"no JSON object in model reply: {text[:200]!r}")


class OpenAICompatChat:
    def __init__(self, config: LLMConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._client = client or httpx.AsyncClient()
        self._api_key = os.environ.get(config.api_key_env) if config.api_key_env else None
        if config.api_key_env and not self._api_key:
            raise LLMError(f"environment variable {config.api_key_env} is not set "
                           f"(needed for {config.base_url})")
        self._url = config.base_url.rstrip("/") + "/chat/completions"

    async def complete(self, messages: list[dict[str, str]], *, temperature: float | None = None
                       ) -> str:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        errors: list[str] = []
        for model in self.config.models:
            for attempt in range(self.config.max_retries):
                payload: dict[str, Any] = {
                    "model": model, "messages": messages,
                    "temperature": self.config.temperature if temperature is None else temperature,
                }
                if "gpt-oss" in model:
                    payload["reasoning_effort"] = "low"
                try:
                    resp = await self._client.post(self._url, json=payload, headers=headers,
                                                   timeout=self.config.timeout_s)
                except httpx.HTTPError as exc:
                    errors.append(f"{model}: {exc!r}")
                    await asyncio.sleep(min(8, 2 ** attempt))
                    continue
                if resp.status_code == 429:
                    wait = _retry_after(resp)
                    errors.append(f"{model}: rate limited")
                    if wait > 20:  # long cooldown: move on to the next model
                        break
                    await asyncio.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    errors.append(f"{model}: HTTP {resp.status_code}")
                    await asyncio.sleep(min(8, 2 ** attempt))
                    continue
                if resp.status_code >= 400:
                    errors.append(f"{model}: HTTP {resp.status_code} {resp.text[:160]}")
                    break
                content = resp.json()["choices"][0]["message"].get("content") or ""
                return content.strip()
        raise LLMError("all judge/simulator models failed: " + "; ".join(errors[-6:]))

    async def aclose(self) -> None:
        await self._client.aclose()


def _retry_after(resp: httpx.Response) -> float:
    try:
        return max(1.0, float(resp.headers.get("retry-after", "5")))
    except ValueError:
        return 5.0
