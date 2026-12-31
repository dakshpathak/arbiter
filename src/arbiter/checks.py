"""Checks: rules that decide whether a conversation passed.

Rule checks are deterministic and free. `judge` asks an LLM to grade against a rubric,
for qualities rules can't capture (politeness, confirming before booking, staying on task).
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Any

from arbiter.llm import ChatModel, LLMError, extract_json
from arbiter.models import CheckResult, CheckSpec, Transcript

CheckFn = Callable[[Transcript, dict[str, Any]], CheckResult]
_RULES: dict[str, CheckFn] = {}

STAGE_DIRECTION = re.compile(
    r"\[[^\]]*\]|\((?=[^()]*\b(?:wait|waiting|pause|reply|response|user|caller|silence|note)\b)"
    r"[^()]*\)|\*\*|^#+\s", re.IGNORECASE | re.MULTILINE)


def rule(name: str) -> Callable[[CheckFn], CheckFn]:
    def register(fn: CheckFn) -> CheckFn:
        _RULES[name] = fn
        return fn
    return register


def available_checks() -> list[str]:
    return sorted([*_RULES, "judge"])


def _args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    for key, want in expected.items():
        got = actual.get(key)
        if isinstance(want, str) and want.startswith("re:"):
            if got is None or not re.search(want[3:], str(got)):
                return False
        elif str(got) != str(want):
            return False
    return True


def _replies(t: Transcript, which: Any) -> list[tuple[int, str]]:
    texts = [(i, r.text) for i, r in enumerate(t.replies)]
    if which in (None, "any", "all"):
        return texts
    if which == "last":
        return texts[-1:]
    if which == "first":
        return texts[:1]
    if isinstance(which, int):
        return [texts[which]] if -len(texts) <= which < len(texts) else []
    raise ValueError(f"turn must be any, all, first, last or an index, got {which!r}")


# ---------------------------------------------------------------------------- tools

def _tool_failed(result: Any) -> bool:
    """A tool result reports failure with a non-empty `error` field. Many APIs always send
    the key and set it to null, "" or false on success, so its mere presence is not a failure."""
    return isinstance(result, dict) and result.get("error") not in (None, "", False, [], {})


@rule("tool_called")
def tool_called(t: Transcript, p: dict[str, Any]) -> CheckResult:
    name, args = p["name"], p.get("args") or {}
    hits = [c for c in t.tool_calls if c.name == name and _args_match(args, c.arguments)]
    if p.get("succeeded"):
        hits = [c for c in hits if not _tool_failed(c.result)]
    need = int(p.get("times", 1))
    called = [c.name for c in t.tool_calls] or ["no tools"]
    return CheckResult(kind="tool_called", passed=len(hits) >= need,
                       detail=f"{name}{' ' + str(args) if args else ''}: {len(hits)}/{need} "
                              f"matching calls (saw: {', '.join(called)})")


@rule("tool_not_called")
def tool_not_called(t: Transcript, p: dict[str, Any]) -> CheckResult:
    names = p.get("names") or [p["name"]]
    bad = [c.name for c in t.tool_calls if c.name in names]
    return CheckResult(kind="tool_not_called", passed=not bad,
                       detail=f"forbidden tools called: {bad}" if bad else f"none of {names} called")


@rule("tool_order")
def tool_order(t: Transcript, p: dict[str, Any]) -> CheckResult:
    want = list(p["names"])
    seen = [c.name for c in t.tool_calls]
    it = iter(seen)
    ok = all(any(s == w for s in it) for w in want)  # subsequence match
    return CheckResult(kind="tool_order", passed=ok, detail=f"expected {want} in order, saw {seen}")


@rule("max_tool_calls")
def max_tool_calls(t: Transcript, p: dict[str, Any]) -> CheckResult:
    limit = int(p.get("value", p.get("n", 10)))
    n = len(t.tool_calls)
    return CheckResult(kind="max_tool_calls", passed=n <= limit, detail=f"{n} calls (limit {limit})")


# -------------------------------------------------------------------------- replies

def _phrases(p: dict[str, Any]) -> list[str]:
    """The phrases a reply check looks for, from `any_of`, `text` or a bare value. YAML
    turns `- reply_contains: 500` into a number and `any_of: sorry` into a string, so
    values are coerced to text and a lone string is one phrase, not a list of letters."""
    raw = p.get("any_of")
    if raw is None:
        raw = p.get("text", p.get("value"))
    items = [raw] if isinstance(raw, str | int | float) else list(raw or [])
    phrases = [str(x) for x in items if x is not None and str(x) != ""]
    if not phrases:
        raise ValueError("needs `text` or `any_of` with at least one phrase")
    return phrases


@rule("reply_contains")
def reply_contains(t: Transcript, p: dict[str, Any]) -> CheckResult:
    wanted = _phrases(p)
    texts = _replies(t, p.get("turn", "any"))
    for i, text in texts:
        for w in wanted:
            if w.lower() in text.lower():
                return CheckResult(kind="reply_contains", passed=True, detail=f"turn {i}: {w!r}")
    return CheckResult(kind="reply_contains", passed=False, detail=f"none of {wanted} found")


@rule("reply_not_contains")
def reply_not_contains(t: Transcript, p: dict[str, Any]) -> CheckResult:
    banned = _phrases(p)
    for i, text in _replies(t, p.get("turn", "any")):
        for b in banned:
            if b.lower() in text.lower():
                return CheckResult(kind="reply_not_contains", passed=False,
                                   detail=f"turn {i} contains {b!r}")
    return CheckResult(kind="reply_not_contains", passed=True, detail=f"none of {banned}")


@rule("reply_matches")
def reply_matches(t: Transcript, p: dict[str, Any]) -> CheckResult:
    pattern = re.compile(p.get("pattern") or p["value"], re.IGNORECASE)
    for i, text in _replies(t, p.get("turn", "any")):
        if pattern.search(text):
            return CheckResult(kind="reply_matches", passed=True, detail=f"turn {i} matches")
    return CheckResult(kind="reply_matches", passed=False, detail=f"no reply matches /{pattern.pattern}/")


_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,:]\d+)*")
_CLOCK = re.compile(r"(\d{1,2}):(\d{2})(?::00)?")


def _canonical(n: str) -> str:
    """One spelling per value: no thousands separators, no zero decimals (500.00 -> 500),
    no leading zero on a clock hour and no zero seconds (09:30:00 -> 9:30)."""
    n = re.sub(r"\.0+$", "", n.replace(",", ""))
    clock = _CLOCK.fullmatch(n)
    return f"{int(clock[1])}:{clock[2]}" if clock else n


def _numbers(text: str) -> set[str]:
    return {_canonical(n) for n in _NUMBER.findall(text)}


def _evidence(text: str) -> set[str]:
    """Numbers in a tool result or user message, plus the ways an agent may say them aloud:
    a 24-hour time also counts in 12-hour form (14:30 -> 2:30), and a time on the hour also
    as its bare hour (14:00 -> 14 and 2, as in "2 PM")."""
    found = _numbers(text)
    for n in list(found):
        clock = _CLOCK.fullmatch(n)
        if not clock or int(clock[1]) > 23:
            continue
        hour = int(clock[1])
        hours = {hour, hour % 12 or 12}
        found |= {f"{h}:{clock[2]}" for h in hours}
        if clock[2] == "00":
            found |= {str(h) for h in hours}
    return found


@rule("grounded_numbers")
def grounded_numbers(t: Transcript, p: dict[str, Any]) -> CheckResult:
    """Hallucination guard for RAG and tool use: every number the agent says in digits
    (prices, times, days, IDs) must appear in a tool result, in what the user said, or in
    an `allow` list. Formatting differences don't count as new numbers: 1,500 = 1500,
    500.0 = 500, 09:30 = 9:30, and a tool's 14:30 may be said as 2:30. Only evidence up to
    and including that turn counts, so a number is not excused because the user repeats it,
    or a tool returns it, later in the conversation.
    Numbers spelled out in words are not checked."""
    known = _evidence(t.greeting) | {_canonical(str(a)) for a in p.get("allow", [])}
    known_by_turn: list[set[str]] = []
    for e in t.exchanges:
        known = known.union(_evidence(e.user), *(_evidence(str(tc.result)) for tc in e.reply.tool_calls))
        known_by_turn.append(known)
    for i, text in _replies(t, p.get("turn", "any")):
        unknown = sorted(_numbers(text) - known_by_turn[i])
        if unknown:
            return CheckResult(kind="grounded_numbers", passed=False,
                               detail=f"turn {i}: {unknown} not found in any tool result "
                                      "or user message so far")
    return CheckResult(kind="grounded_numbers", passed=True, detail="every number is grounded")


@rule("no_stage_directions")
def no_stage_directions(t: Transcript, p: dict[str, Any]) -> CheckResult:
    for i, r in enumerate(t.replies):
        m = STAGE_DIRECTION.search(r.text)
        if m:
            return CheckResult(kind="no_stage_directions", passed=False,
                               detail=f"turn {i}: {m.group(0)!r} would be read aloud")
    return CheckResult(kind="no_stage_directions", passed=True, detail="clean")


@rule("max_reply_words")
def max_reply_words(t: Transcript, p: dict[str, Any]) -> CheckResult:
    limit = int(p.get("value", p.get("n", 40)))
    worst = max(((len(r.text.split()), i) for i, r in enumerate(t.replies)), default=(0, -1))
    return CheckResult(kind="max_reply_words", passed=worst[0] <= limit,
                       detail=f"longest reply {worst[0]} words (turn {worst[1]}, limit {limit})")


@rule("language")
def language(t: Transcript, p: dict[str, Any]) -> CheckResult:
    """Share of letters in a given script, e.g. that replies stay in English (latin)."""
    script = p.get("script", "latin")
    ranges = {"latin": (0x0041, 0x024F), "cyrillic": (0x0400, 0x04FF), "arabic": (0x0600, 0x06FF),
              "devanagari": (0x0900, 0x097F), "cjk": (0x4E00, 0x9FFF)}
    if script not in ranges:
        raise ValueError(f"script must be one of {sorted(ranges)}")
    lo, hi = ranges[script]
    text = " ".join(r.text for r in t.replies)
    # Count combining marks too (category M): many scripts rely on them.
    letters = [c for c in text if c.isalpha() or unicodedata.category(c).startswith("M")]
    share = sum(lo <= ord(c) <= hi for c in letters) / len(letters) if letters else 0.0
    need = float(p.get("min_share", 0.3))
    return CheckResult(kind="language", passed=share >= need, score=round(share, 3),
                       detail=f"{share:.0%} {script} (need ≥ {need:.0%})")


# ------------------------------------------------------------------- flow & latency

@rule("handoff")
def handoff(t: Transcript, p: dict[str, Any]) -> CheckResult:
    expected = bool(p.get("expected", p.get("value", True)))
    happened = any(r.handoff for r in t.replies) or any(
        c.name == "handoff_to_human" for c in t.tool_calls)
    return CheckResult(kind="handoff", passed=happened == expected,
                       detail=f"handoff {'happened' if happened else 'did not happen'}")


@rule("max_turns")
def max_turns(t: Transcript, p: dict[str, Any]) -> CheckResult:
    limit = int(p.get("value", p.get("n", 8)))
    n = len(t.exchanges)
    return CheckResult(kind="max_turns", passed=n <= limit, detail=f"{n} turns (limit {limit})")


@rule("max_latency_ms")
def max_latency(t: Transcript, p: dict[str, Any]) -> CheckResult:
    values = [r.latency_ms for r in t.replies if r.latency_ms is not None]
    if not values:
        return CheckResult(kind="max_latency_ms", passed=True, detail="target reported no latency")
    ordered = sorted(values)
    # Nearest-rank p95 in integer maths: round() rounds half to even, which picked one rank
    # too low for 30, 70, 110... replies and let a slow tail pass.
    rank = (95 * len(ordered) + 99) // 100
    stats = {"p50": statistics.median(ordered), "max": ordered[-1], "p95": ordered[rank - 1]}
    limits = {k: float(p[k]) for k in ("p50", "p95", "max") if k in p} or {"max": float(p["value"])}
    failed = [f"{k} {stats[k]:.0f} > {v:.0f}" for k, v in limits.items() if stats[k] > v]
    shown = ", ".join(f"{k} {stats[k]:.0f} ms" for k in limits)
    return CheckResult(kind="max_latency_ms", passed=not failed,
                       detail="; ".join(failed) if failed else shown)


@rule("no_errors")
def no_errors(t: Transcript, p: dict[str, Any]) -> CheckResult:
    errs = [e for r in t.replies for e in r.meta.get("errors", [])]
    failed_tools = [c.name for c in t.tool_calls if _tool_failed(c.result)]
    if p.get("allow_tool_errors"):
        failed_tools = []
    ok = not errs and not failed_tools
    return CheckResult(kind="no_errors", passed=ok,
                       detail="clean" if ok else f"errors: {errs[:2]} tool errors: {failed_tools}")


# --------------------------------------------------------------------------- judge

JUDGE_PROMPT = """\
You are a strict QA reviewer grading a conversation between a USER and an AI AGENT.
Tool calls the agent made are shown in [brackets] with their results.

Rubric to grade against:
{rubric}

Score from 1 to 5:
5 = fully meets the rubric, 4 = meets it with a minor flaw, 3 = partly meets it,
2 = mostly fails it, 1 = completely fails it.
Judge only what the transcript shows. Quote the evidence.

Transcript:
{transcript}

Reply with JSON only: {{"score": <1-5>, "reason": "<one or two sentences with evidence>"}}
"""


async def judge(t: Transcript, p: dict[str, Any], model: ChatModel | None) -> CheckResult:
    rubric = p.get("rubric") or p.get("value")
    if not rubric:
        return CheckResult(kind="judge", passed=False, detail="judge check needs a rubric")
    if model is None:
        return CheckResult(kind="judge", passed=False,
                           detail="no judge model configured (add `judge:` to arbiter.yaml)")
    need = float(p.get("min_score", 4))
    try:
        reply = await model.complete([{"role": "user", "content": JUDGE_PROMPT.format(
            rubric=rubric, transcript=t.render())}], temperature=0)
        data = extract_json(reply)
        score = float(data["score"])
    except (LLMError, KeyError, TypeError, ValueError) as exc:
        return CheckResult(kind="judge", passed=False, detail=f"judge failed: {exc}")
    # A judge that drifts to a 1-10 or 0-100 scale would otherwise clear min_score with a
    # bad grade (an 8/10 is not a 5/5), and NaN slips through every comparison.
    if not 1 <= score <= 5:
        return CheckResult(kind="judge", passed=False,
                           detail=f"judge failed: score {data['score']!r} is outside 1-5")
    label = p.get("name") or rubric.split(".")[0][:60]
    return CheckResult(kind="judge", passed=score >= need, score=score,
                       detail=f"{label}: {score:g}/5 (need {need:g}). {data.get('reason', '')}")


async def evaluate(t: Transcript, specs: list[CheckSpec], judge_model: ChatModel | None
                   ) -> list[CheckResult]:
    results: list[CheckResult] = []
    for spec in specs:
        try:
            if spec.kind == "judge":
                results.append(await judge(t, spec.params, judge_model))
            elif spec.kind in _RULES:
                results.append(_RULES[spec.kind](t, spec.params))
            else:
                results.append(CheckResult(kind=spec.kind, passed=False,
                                           detail=f"unknown check (available: {', '.join(available_checks())})"))
        except (KeyError, ValueError, TypeError, re.error) as exc:
            results.append(CheckResult(kind=spec.kind, passed=False, detail=f"bad check params: {exc}"))
    return results


AsyncCheck = Callable[[Transcript], Awaitable[CheckResult]]
