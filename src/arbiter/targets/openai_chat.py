"""Test a model + system prompt directly, with mocked tools.

Useful before an agent exists, or to compare models and prompt versions: the model sees
the same tool schemas your agent would, and tool calls get canned results from the config.

Tool mocks in arbiter.yaml:

    tools:
      - name: check_availability
        description: Free times for a doctor on a date
        parameters: {type: object, properties: {doctor_id: {type: string}, date: {type: string}}}
        mock:
          - when: {doctor_id: dr-iyer}
            result: {free_times: ["15:30", "16:00"]}
          - result: {free_times: []}          # default
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from arbiter.models import AgentReply, ToolCall
from arbiter.targets.base import TargetError


def mock_result(tool: dict[str, Any], args: dict[str, Any]) -> Any:
    mock = tool.get("mock")
    if mock is None:
        return {"ok": True}
    if not isinstance(mock, list):
        return mock
    for rule in mock:
        when = rule.get("when") or {}
        if all(str(args.get(k)) == str(v) for k, v in when.items()):
            return rule.get("result")
    return {"error": "no mock matched these arguments"}


class OpenAIChatConversation:
    def __init__(self, target: OpenAIChatTarget) -> None:
        self.t = target
        self.greeting = target.greeting
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": target.system_prompt}]
        if self.greeting:
            self.messages.append({"role": "assistant", "content": self.greeting})

    async def _chat(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.t.model, "messages": self.messages,
                                   "temperature": self.t.temperature}
        if self.t.tool_schemas:
            payload["tools"] = self.t.tool_schemas
        resp = await self.t.client.post(self.t.url, json=payload, headers=self.t.headers,
                                        timeout=self.t.timeout_s)
        if resp.status_code >= 400:
            raise TargetError(f"model call failed: HTTP {resp.status_code} {resp.text[:200]}")
        return resp.json()["choices"][0]["message"]

    async def send(self, text: str) -> AgentReply:
        self.messages.append({"role": "user", "content": text})
        started = time.perf_counter()
        calls: list[ToolCall] = []
        for _ in range(self.t.max_tool_rounds + 1):
            msg = await self._chat()
            tool_calls = msg.get("tool_calls") or []
            self.messages.append({k: v for k, v in msg.items() if k in
                                  ("role", "content", "tool_calls")})
            if not tool_calls:
                elapsed = (time.perf_counter() - started) * 1000
                return AgentReply(text=(msg.get("content") or "").strip(), tool_calls=calls,
                                  latency_ms=elapsed, total_ms=elapsed)
            for tc in tool_calls:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                tool = self.t.tools_by_name.get(fn.get("name"), {})
                result = mock_result(tool, args) if tool else {"error": "unknown tool"}
                calls.append(ToolCall(name=fn.get("name", "?"), arguments=args, result=result))
                self.messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                                      "content": json.dumps(result, ensure_ascii=False)})
        raise TargetError("model kept calling tools without answering")

    async def close(self) -> None:
        return None


class OpenAIChatTarget:
    def __init__(
        self,
        model: str,
        root: Path,
        base_url: str = "https://api.groq.com/openai/v1",
        api_key_env: str | None = "GROQ_API_KEY",
        system_prompt: str | None = None,
        system_prompt_file: str | None = None,
        greeting: str = "",
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        timeout_s: float = 60.0,
        max_tool_rounds: int = 4,
    ) -> None:
        if system_prompt_file:
            system_prompt = (root / system_prompt_file).read_text(encoding="utf-8")
        if not system_prompt:
            raise TargetError("openai_chat target needs system_prompt or system_prompt_file")
        key = os.environ.get(api_key_env) if api_key_env else None
        if api_key_env and not key:
            raise TargetError(f"environment variable {api_key_env} is not set")
        self.name = f"{model} via {base_url}"
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.system_prompt = system_prompt
        self.greeting = greeting
        self.tools_by_name = {t["name"]: t for t in tools or []}
        self.tool_schemas = [
            {"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": t.get("parameters") or {"type": "object", "properties": {}}}}
            for t in tools or []
        ]
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_tool_rounds = max_tool_rounds
        self.client = httpx.AsyncClient()

    async def open(self) -> OpenAIChatConversation:
        return OpenAIChatConversation(self)

    async def aclose(self) -> None:
        await self.client.aclose()
