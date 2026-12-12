"""Adapter for the Vesper voice agent (or anything speaking its WebSocket protocol).

Uses Vesper's text mode, so tests exercise the full agent loop (prompt, tools, database,
handoff, latency) without audio. Point it at an Vesper server started with an in-memory
database so test bookings never touch real data.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import websockets

from arbiter.models import AgentReply, ToolCall
from arbiter.targets.base import TargetError


class VesperConversation:
    def __init__(self, ws: Any, turn_timeout_s: float) -> None:
        self.ws = ws
        self.turn_timeout_s = turn_timeout_s
        self.greeting = ""
        self.session_id: str | None = None

    async def _recv(self) -> dict[str, Any] | None:
        msg = await asyncio.wait_for(self.ws.recv(), timeout=self.turn_timeout_s)
        if isinstance(msg, bytes):
            return None  # TTS audio; text mode ignores it
        return json.loads(msg)

    async def start(self) -> None:
        sentences: list[str] = []
        while True:
            event = await self._recv()
            if event is None:
                continue
            if event["type"] == "ready":
                self.session_id = event.get("session_id")
            elif event["type"] == "agent_text":
                sentences.append(event["text"])
            elif event["type"] == "state" and event.get("state") == "idle" and self.session_id:
                break
        self.greeting = " ".join(sentences)

    async def send(self, text: str) -> AgentReply:
        await self.ws.send(json.dumps({"type": "text", "text": text}))
        sentences: list[str] = []
        tools: list[ToolCall] = []
        reply = AgentReply()
        thinking = done = False
        while True:
            event = await self._recv()
            if event is None:
                continue
            kind = event["type"]
            if kind == "agent_text":
                sentences.append(event["text"])
            elif kind == "tool":
                try:
                    args = json.loads(event.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {"_raw": event.get("arguments")}
                tools.append(ToolCall(name=event["name"], arguments=args, result=event.get("result")))
            elif kind == "handoff":
                reply.handoff = True
                reply.meta["handoff_reason"] = event.get("reason")
            elif kind == "error":
                reply.meta.setdefault("errors", []).append(event.get("message"))
            elif kind == "turn_metrics":
                reply.latency_ms = event.get("first_sentence_ms")
                reply.total_ms = event.get("total_ms")
                reply.meta["provider"] = event.get("provider")
                done = True
            elif kind == "state":
                if event.get("state") == "thinking":
                    thinking = True
                elif event.get("state") == "idle":
                    if done:
                        break  # turn fully finished; nothing stale left for the next send
                    if not thinking:
                        # The call is with staff (handed off): the agent won't answer.
                        reply.meta["no_agent_turn"] = True
                        break
        reply.text = " ".join(sentences)
        reply.tool_calls = tools
        return reply

    async def close(self) -> None:
        await self.ws.close()


class VesperTarget:
    def __init__(self, url: str = "ws://localhost:8000/ws/call", turn_timeout_s: float = 60.0
                 ) -> None:
        self.url = url
        self.name = f"vesper ({url})"
        self.turn_timeout_s = turn_timeout_s

    async def open(self) -> VesperConversation:
        try:
            ws = await websockets.connect(self.url, max_size=2**24, open_timeout=10)
        except (OSError, websockets.exceptions.WebSocketException) as exc:
            raise TargetError(f"cannot connect to Vesper at {self.url}: {exc}. "
                              "Is the server running?") from exc
        conv = VesperConversation(ws, self.turn_timeout_s)
        try:
            await conv.start()
        except TimeoutError as exc:
            await ws.close()
            raise TargetError("Vesper connected but never sent its greeting") from exc
        return conv

    async def aclose(self) -> None:
        return None
