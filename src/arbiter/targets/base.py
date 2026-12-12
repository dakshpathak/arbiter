from __future__ import annotations

from pathlib import Path
from typing import Protocol

from arbiter.models import AgentReply


class TargetError(Exception):
    pass


class Conversation(Protocol):
    """One live conversation with the agent under test."""

    greeting: str

    async def send(self, text: str) -> AgentReply: ...

    async def close(self) -> None: ...


class Target(Protocol):
    name: str

    async def open(self) -> Conversation: ...

    async def aclose(self) -> None: ...


def build_target(kind: str, options: dict, root: Path, turn_timeout_s: float = 60.0) -> Target:
    if kind == "vesper":
        from arbiter.targets.vesper import VesperTarget

        return VesperTarget(turn_timeout_s=turn_timeout_s, **options)
    if kind == "openai_chat":
        from arbiter.targets.openai_chat import OpenAIChatTarget

        return OpenAIChatTarget(root=root, **options)
    if kind == "python":
        from arbiter.targets.python import PythonTarget

        return PythonTarget(root=root, **options)
    raise TargetError(f"unknown target type {kind!r} (use vesper, openai_chat or python)")
