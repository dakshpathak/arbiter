import asyncio
import json
from pathlib import Path

import httpx
import pytest

from arbiter.models import AgentReply, Scenario
from arbiter.runner import run_suite
from arbiter.targets import TargetError, build_target
from arbiter.targets.openai_chat import OpenAIChatTarget, mock_result
from tests.fakes import FakeJudge, FakeTarget

ROOT = Path(__file__).resolve().parent.parent


def scenario(**kw):
    base = {"id": "s", "turns": ["hello"], "checks": [{"reply_contains": {"text": "ok"}}]}
    return Scenario(**{**base, **kw})


async def test_repeats_and_flaky_status():
    target = FakeTarget(lambda n: ["ok" if n % 2 == 0 else "nope"])
    result = await run_suite([scenario()], target, repeat=4)
    s = result.scenarios[0]
    assert len(s.runs) == 4 and s.pass_rate == 0.5 and s.status == "flaky"
    assert [r.index for r in s.runs] == [0, 1, 2, 3]
    assert all(c.closed for c in target.conversations)


async def test_errors_and_timeouts_are_captured_not_raised():
    class Slow:
        greeting = ""
        async def send(self, text):
            await asyncio.sleep(5)
        async def close(self):
            pass

    class SlowTarget(FakeTarget):
        async def open(self):
            return Slow()

    boom = FakeTarget(lambda n: [ConnectionError("socket closed")])
    r1 = await run_suite([scenario(id="boom")], boom)
    r2 = await run_suite([scenario(id="slow")], SlowTarget(None), turn_timeout_s=0.2)
    assert r1.scenarios[0].status == "error" and "socket closed" in r1.scenarios[0].runs[0].error
    assert "timed out" in r2.scenarios[0].runs[0].error


async def test_simulated_user_drives_the_conversation():
    sim = FakeJudge(json.dumps({"message": "where is order 1001?", "done": False}),
                    json.dumps({"message": "thanks!", "done": True}))
    target = FakeTarget(lambda n: [AgentReply(text="It shipped, ok")])
    s = Scenario(id="sim", simulate={"persona": "Priya", "goal": "order status", "max_turns": 5},
                 checks=[{"max_turns": 1}])
    result = await run_suite([s], target, simulator=sim)
    run = result.scenarios[0].runs[0]
    assert run.passed, run.checks
    assert target.conversations[0].sent == ["where is order 1001?"]
    assert "It shipped" in sim.prompts[1]  # the simulator saw the agent's reply


async def test_simulated_user_reads_string_flags_and_null_messages():
    sim = FakeJudge('{"message": "where is order 1001?", "done": "false"}',
                    '{"message": "and when does it arrive?", "done": "False"}',
                    '{"message": null, "done": "true"}')
    target = FakeTarget(lambda n: [AgentReply(text="It shipped"), AgentReply(text="Friday")])
    s = Scenario(id="sim", simulate={"persona": "Priya", "goal": "order status", "max_turns": 5},
                 checks=["no_errors"])
    result = await run_suite([s], target, simulator=sim)
    assert target.conversations[0].sent == ["where is order 1001?", "and when does it arrive?"]
    assert result.scenarios[0].runs[0].passed


async def test_simulated_scenario_without_model_errors_clearly():
    s = Scenario(id="sim", simulate={"persona": "p", "goal": "g"}, checks=["no_errors"])
    result = await run_suite([s], FakeTarget(lambda n: []))
    assert "simulator" in result.scenarios[0].runs[0].error


async def test_python_target_end_to_end():
    target = build_target("python", {"factory": "tests.sample_agent:make_agent"}, ROOT)
    s = scenario(turns=["where is my order?"], checks=[
        {"tool_called": {"name": "lookup_order", "args": {"order_id": "1001"}}},
        {"reply_contains": {"text": "2 days"}}])
    result = await run_suite([s], target, repeat=2)
    assert result.scenarios[0].status == "pass"
    assert result.scenarios[0].runs[0].transcript.greeting == "Hello, how can I help?"


def test_bad_target_configs():
    with pytest.raises(TargetError, match="unknown target"):
        build_target("smoke-signals", {}, ROOT)
    with pytest.raises(TargetError, match="module.path:callable"):
        build_target("python", {"factory": "nocolon"}, ROOT)
    with pytest.raises(TargetError, match="cannot import"):
        build_target("python", {"factory": "nope.mod:fn"}, ROOT)


def test_tool_mock_rules():
    tool = {"mock": [{"when": {"order_id": "1001"}, "result": {"status": "shipped"}},
                     {"result": {"error": "not found"}}]}
    assert mock_result(tool, {"order_id": "1001"}) == {"status": "shipped"}
    assert mock_result(tool, {"order_id": "9"}) == {"error": "not found"}
    assert mock_result({"mock": {"fixed": 1}}, {}) == {"fixed": 1}


async def test_openai_chat_target_runs_tool_loop_with_mocks(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "k")
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": "t1", "type": "function", "function": {
                    "name": "lookup_order", "arguments": "{\"order_id\": \"1001\"}"}}]}}]})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant",
                                                                  "content": "It has shipped."}}]})

    target = OpenAIChatTarget(model="m", root=ROOT, api_key_env="FAKE_KEY", system_prompt="be nice",
                              tools=[{"name": "lookup_order", "parameters": {"type": "object"},
                                      "mock": [{"when": {"order_id": "1001"}, "result": {"status": "shipped"}}]}])
    target.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    conv = await target.open()
    reply = await conv.send("where is 1001?")
    assert reply.text == "It has shipped."
    assert reply.tool_calls[0].result == {"status": "shipped"}
    assert calls[1]["messages"][-1] == {"role": "tool", "tool_call_id": "t1",
                                        "content": "{\"status\": \"shipped\"}"}
    assert calls[0]["tools"][0]["function"]["name"] == "lookup_order"


def test_openai_chat_needs_key(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(TargetError, match="MISSING_KEY"):
        OpenAIChatTarget(model="m", root=ROOT, api_key_env="MISSING_KEY", system_prompt="x")
