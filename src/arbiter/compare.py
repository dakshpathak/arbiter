"""Compare a run against a baseline and flag regressions: the CI gate."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ScenarioDiff(BaseModel):
    id: str
    before: float | None  # pass rate
    after: float | None
    p50_before: float | None = None
    p50_after: float | None = None
    change: str  # regressed | improved | new | removed | same | slower
    note: str = ""


class Comparison(BaseModel):
    diffs: list[ScenarioDiff] = Field(default_factory=list)

    @property
    def regressions(self) -> list[ScenarioDiff]:
        return [d for d in self.diffs if d.change in ("regressed", "slower")]


def _load(path_or_data: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_data, dict):
        return path_or_data
    return json.loads(Path(path_or_data).read_text(encoding="utf-8"))


def _p50(scenario: dict[str, Any]) -> float | None:
    values = [x["reply"]["latency_ms"] for r in scenario["runs"]
              for x in r["transcript"]["exchanges"] if x["reply"].get("latency_ms") is not None]
    return statistics.median(values) if values else None


def compare(baseline: str | Path | dict[str, Any], current: str | Path | dict[str, Any],
            pass_rate_tolerance: float = 0.0, latency_tolerance: float = 0.3) -> Comparison:
    base = {s["id"]: s for s in _load(baseline)["scenarios"]}
    cur = {s["id"]: s for s in _load(current)["scenarios"]}
    out = Comparison()
    for sid in [*cur, *[k for k in base if k not in cur]]:
        b, c = base.get(sid), cur.get(sid)
        if b is None:
            out.diffs.append(ScenarioDiff(id=sid, before=None, after=c["pass_rate"], change="new",
                                          p50_after=_p50(c)))
            continue
        if c is None:
            out.diffs.append(ScenarioDiff(id=sid, before=b["pass_rate"], after=None,
                                          change="removed", p50_before=_p50(b)))
            continue
        before, after = b["pass_rate"], c["pass_rate"]
        p50b, p50a = _p50(b), _p50(c)
        dropped = after < before - pass_rate_tolerance - 1e-9
        rose = after > before + 1e-9
        # Latency is judged on its own, so a pass-rate gain can't hide a slowdown.
        slower = bool(p50b and p50a and p50a > p50b * (1 + latency_tolerance))
        notes = []
        if dropped or rose:
            notes.append(f"pass rate {before:.0%} → {after:.0%}")
        if slower:
            notes.append(f"median latency {p50b:.0f} → {p50a:.0f} ms")
        change = ("regressed" if dropped else "slower" if slower
                  else "improved" if rose else "same")
        note = "; ".join(notes)
        out.diffs.append(ScenarioDiff(id=sid, before=before, after=after, p50_before=p50b,
                                      p50_after=p50a, change=change, note=note))
    return out
