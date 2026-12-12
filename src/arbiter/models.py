"""Data model: what a test is (Scenario + checks) and what a run produced (results)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# --------------------------------------------------------------------------- inputs


class ScriptedTurn(BaseModel):
    user: str


class Simulation(BaseModel):
    """An LLM plays the user: a persona with a goal, so tests don't follow one fixed script."""

    persona: str
    goal: str
    language: str = "English"
    max_turns: int = Field(default=8, ge=1, le=30)
    opening: str | None = None  # optional fixed first message


class CheckSpec(BaseModel):
    """One check, written in YAML as a single-key mapping, e.g. `- tool_called: {name: x}`."""

    kind: str
    params: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def parse(cls, raw: Any) -> CheckSpec:
        if isinstance(raw, CheckSpec):
            return raw
        if isinstance(raw, str):
            return cls(kind=raw)
        if isinstance(raw, dict) and len(raw) == 1:
            kind, params = next(iter(raw.items()))
            if params is True or params is None:
                params = {}
            elif not isinstance(params, dict):
                params = {"value": params}
            return cls(kind=kind, params=params)
        raise ValueError(f"a check must be a single-key mapping, got {raw!r}")


class Scenario(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    repeat: int | None = Field(default=None, ge=1, le=50)
    turns: list[ScriptedTurn] = Field(default_factory=list)
    simulate: Simulation | None = None
    checks: list[CheckSpec] = Field(default_factory=list)
    source: str | None = None  # file it was loaded from

    @model_validator(mode="before")
    @classmethod
    def _parse_checks(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            data["checks"] = [CheckSpec.parse(c) for c in data.get("checks") or []]
            data["turns"] = [{"user": t} if isinstance(t, str) else t
                             for t in data.get("turns") or []]
        return data

    @model_validator(mode="after")
    def _one_mode(self) -> Scenario:
        if bool(self.turns) == bool(self.simulate):
            raise ValueError(f"scenario {self.id!r}: give either `turns` or `simulate`, not both")
        if not self.checks:
            raise ValueError(f"scenario {self.id!r}: needs at least one check")
        return self


# ---------------------------------------------------------------------- transcripts


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None


class AgentReply(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    latency_ms: float | None = None  # time to first words, when the target reports it
    total_ms: float | None = None
    handoff: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)


class Exchange(BaseModel):
    user: str
    reply: AgentReply


class Transcript(BaseModel):
    greeting: str = ""
    exchanges: list[Exchange] = Field(default_factory=list)

    @property
    def replies(self) -> list[AgentReply]:
        return [e.reply for e in self.exchanges]

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [t for e in self.exchanges for t in e.reply.tool_calls]

    def render(self) -> str:
        """Plain-text transcript, used by the judge and in reports."""
        lines = [f"AGENT: {self.greeting}"] if self.greeting else []
        for e in self.exchanges:
            lines.append(f"USER: {e.user}")
            for t in e.reply.tool_calls:
                # Long enough for a judge to check answers against retrieved passages.
                lines.append(f"  [tool {t.name}({_short(t.arguments)}) -> {_short(t.result, 900)}]")
            if e.reply.handoff:
                lines.append("  [handed off to a human]")
            lines.append(f"AGENT: {e.reply.text}")
        return "\n".join(lines)


def _short(value: Any, limit: int = 160) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "…"


# -------------------------------------------------------------------------- results


class CheckResult(BaseModel):
    kind: str
    passed: bool
    detail: str = ""
    score: float | None = None


class RunResult(BaseModel):
    """One execution of one scenario."""

    index: int
    passed: bool
    checks: list[CheckResult] = Field(default_factory=list)
    transcript: Transcript = Field(default_factory=Transcript)
    error: str | None = None
    duration_s: float = 0.0


class ScenarioResult(BaseModel):
    id: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    runs: list[RunResult] = Field(default_factory=list)
    min_pass_rate: float = 1.0

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.runs) / len(self.runs) if self.runs else 0.0

    @property
    def status(self) -> Literal["pass", "flaky", "fail", "error"]:
        if self.runs and all(r.error for r in self.runs):
            return "error"
        if self.pass_rate >= self.min_pass_rate:
            return "pass"
        return "flaky" if self.pass_rate > 0 else "fail"

    @property
    def latencies(self) -> list[float]:
        return [x.reply.latency_ms for r in self.runs for x in r.transcript.exchanges
                if x.reply.latency_ms is not None]


class SuiteResult(BaseModel):
    name: str
    target: str
    started_at: str
    duration_s: float
    scenarios: list[ScenarioResult]
    version: str = "0.1.0"

    @property
    def passed(self) -> bool:
        return all(s.status == "pass" for s in self.scenarios)

    def counts(self) -> dict[str, int]:
        out = {"pass": 0, "flaky": 0, "fail": 0, "error": 0}
        for s in self.scenarios:
            out[s.status] += 1
        return out

    def to_json_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        for raw, s in zip(data["scenarios"], self.scenarios, strict=True):
            raw["pass_rate"] = s.pass_rate
            raw["status"] = s.status
        return data
