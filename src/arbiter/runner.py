"""Runs scenarios against a target: concurrently, with repeats, never letting one failure
stop the suite."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime

from arbiter.checks import evaluate
from arbiter.llm import ChatModel, LLMError
from arbiter.models import Exchange, RunResult, Scenario, ScenarioResult, SuiteResult, Transcript
from arbiter.simulator import SimulatedUser
from arbiter.targets.base import Target, TargetError

Progress = Callable[[Scenario, RunResult], None]


async def run_conversation(scenario: Scenario, target: Target, simulator: ChatModel | None,
                           turn_timeout_s: float) -> Transcript:
    conv = await asyncio.wait_for(target.open(), timeout=turn_timeout_s)
    transcript = Transcript(greeting=conv.greeting)
    try:
        if scenario.turns:
            for turn in scenario.turns:
                reply = await asyncio.wait_for(conv.send(turn.user), timeout=turn_timeout_s)
                transcript.exchanges.append(Exchange(user=turn.user, reply=reply))
        else:
            assert scenario.simulate is not None
            if simulator is None:
                raise LLMError("simulated scenarios need a `simulator:` or `judge:` model")
            user = SimulatedUser(scenario.simulate, simulator)
            for _ in range(scenario.simulate.max_turns):
                message, done = await user.next_message(transcript)
                if done or not message:
                    break
                reply = await asyncio.wait_for(conv.send(message), timeout=turn_timeout_s)
                transcript.exchanges.append(Exchange(user=message, reply=reply))
    finally:
        await conv.close()
    return transcript


async def run_once(scenario: Scenario, index: int, target: Target, judge: ChatModel | None,
                   simulator: ChatModel | None, turn_timeout_s: float) -> RunResult:
    started = time.perf_counter()
    try:
        transcript = await run_conversation(scenario, target, simulator, turn_timeout_s)
    except TimeoutError:
        return RunResult(index=index, passed=False, duration_s=time.perf_counter() - started,
                         error=f"timed out: no reply within {turn_timeout_s:.0f}s")
    except (TargetError, LLMError, OSError, ConnectionError) as exc:
        return RunResult(index=index, passed=False, duration_s=time.perf_counter() - started,
                         error=f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # a broken target must not take down the whole suite
        return RunResult(index=index, passed=False, duration_s=time.perf_counter() - started,
                         error=f"unexpected {type(exc).__name__}: {exc}")
    checks = await evaluate(transcript, scenario.checks, judge)
    return RunResult(index=index, passed=all(c.passed for c in checks), checks=checks,
                     transcript=transcript, duration_s=time.perf_counter() - started)


async def run_suite(
    scenarios: list[Scenario],
    target: Target,
    *,
    name: str = "agent-evals",
    judge: ChatModel | None = None,
    simulator: ChatModel | None = None,
    repeat: int = 1,
    concurrency: int = 2,
    min_pass_rate: float = 1.0,
    turn_timeout_s: float = 60.0,
    on_progress: Progress | None = None,
) -> SuiteResult:
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    gate = asyncio.Semaphore(concurrency)
    results = {s.id: ScenarioResult(id=s.id, description=s.description, tags=s.tags,
                                    min_pass_rate=min_pass_rate) for s in scenarios}

    async def job(scenario: Scenario, index: int) -> None:
        async with gate:
            run = await run_once(scenario, index, target, judge, simulator or judge,
                                 turn_timeout_s)
        results[scenario.id].runs.append(run)
        if on_progress:
            on_progress(scenario, run)

    await asyncio.gather(*(job(s, i) for s in scenarios for i in range(s.repeat or repeat)))
    for r in results.values():
        r.runs.sort(key=lambda run: run.index)
    return SuiteResult(name=name, target=target.name, started_at=started_at,
                       duration_s=round(time.perf_counter() - t0, 2),
                       scenarios=[results[s.id] for s in scenarios])
