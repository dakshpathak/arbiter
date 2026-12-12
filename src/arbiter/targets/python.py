"""Test any agent written in Python, in-process.

    target:
      type: python
      factory: my_agent.evals:make_agent   # module:callable, imported relative to the suite

The factory returns an object with `async reply(history) -> AgentReply | str | dict` where
history is a list of {"role": "user"|"assistant", "content": str}, and an optional
`greeting` attribute. It is called once per conversation, so state never leaks between runs.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import time
from pathlib import Path
from typing import Any

from arbiter.models import AgentReply
from arbiter.targets.base import TargetError


def _coerce(value: Any) -> AgentReply:
    if isinstance(value, AgentReply):
        return value
    if isinstance(value, str):
        return AgentReply(text=value)
    if isinstance(value, dict):
        return AgentReply(**value)
    raise TargetError(f"agent returned {type(value).__name__}; expected AgentReply, str or dict")


class PythonConversation:
    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.greeting = getattr(agent, "greeting", "") or ""
        self.history: list[dict[str, str]] = (
            [{"role": "assistant", "content": self.greeting}] if self.greeting else [])

    async def send(self, text: str) -> AgentReply:
        self.history.append({"role": "user", "content": text})
        started = time.perf_counter()
        out = self.agent.reply(list(self.history))
        if inspect.isawaitable(out):
            out = await out
        reply = _coerce(out)
        if reply.latency_ms is None:
            reply.latency_ms = (time.perf_counter() - started) * 1000
        self.history.append({"role": "assistant", "content": reply.text})
        return reply

    async def close(self) -> None:
        closer = getattr(self.agent, "aclose", None)
        if closer:
            await closer()


class PythonTarget:
    def __init__(self, factory: str, root: Path, kwargs: dict[str, Any] | None = None) -> None:
        if ":" not in factory:
            raise TargetError("python target factory must look like 'module.path:callable'")
        module_name, attr = factory.split(":", 1)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            self._factory = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            raise TargetError(f"cannot import {factory}: {exc}") from exc
        self._kwargs = kwargs or {}
        self.name = f"python:{factory}"

    async def open(self) -> PythonConversation:
        agent = self._factory(**self._kwargs)
        if inspect.isawaitable(agent):
            agent = await agent
        return PythonConversation(agent)

    async def aclose(self) -> None:
        return None
