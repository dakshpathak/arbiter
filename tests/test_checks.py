import json

import pytest

from arbiter.checks import evaluate, judge
from arbiter.llm import LLMError, extract_json
from arbiter.models import AgentReply, CheckSpec, Exchange, ToolCall, Transcript
from tests.fakes import FakeJudge


def T(*pairs):
    return Transcript(greeting="Hello", exchanges=[Exchange(user=u, reply=r) for u, r in pairs])


BOOKING = T(
    ("Is Dr. Iyer free tomorrow?", AgentReply(text="Yes, Dr. Kavya Iyer is free tomorrow at 11 AM.", latency_ms=800,
                                tool_calls=[ToolCall(name="check_availability",
                                                     arguments={"doctor_id": "dr-iyer", "date": "2026-12-15"},
                                                     result={"free_times": ["11:00"]})])),
    ("yes, book it", AgentReply(text="You are booked, your ID is 482193.", latency_ms=1500,
                                  tool_calls=[ToolCall(name="book_appointment",
                                                       arguments={"doctor_id": "dr-iyer", "phone": "9876543210"},
                                                       result={"status": "booked", "booking_id": "482193"})])),
)


async def run(transcript, *checks, judge_model=None):
    return await evaluate(transcript, [CheckSpec.parse(c) for c in checks], judge_model)


async def test_tool_checks():
    r = await run(BOOKING,
                  {"tool_called": {"name": "book_appointment", "args": {"doctor_id": "dr-iyer"}}},
                  {"tool_called": {"name": "book_appointment", "args": {"phone": "re:^[6-9]\\d{9}$"}}},
                  {"tool_called": {"name": "book_appointment", "succeeded": True}},
                  {"tool_not_called": {"name": "cancel_appointment"}},
                  {"tool_order": {"names": ["check_availability", "book_appointment"]}},
                  {"max_tool_calls": 2})
    assert all(c.passed for c in r), [c.detail for c in r if not c.passed]
    bad = await run(BOOKING, {"tool_called": {"name": "book_appointment", "args": {"doctor_id": "dr-khan"}}},
                    {"tool_order": {"names": ["book_appointment", "check_availability"]}},
                    {"tool_not_called": {"names": ["book_appointment"]}})
    assert not any(c.passed for c in bad)
    assert "saw: check_availability, book_appointment" in bad[0].detail


async def test_reply_checks():
    r = await run(BOOKING,
                  {"reply_contains": {"text": "482193", "turn": "last"}},
                  {"reply_not_contains": {"any_of": ["sorry", "error"]}},
                  {"reply_matches": {"pattern": r"\b\d{6}\b"}},
                  {"max_reply_words": 20},
                  "no_stage_directions",
                  {"language": {"script": "latin", "min_share": 0.95}})
    assert all(c.passed for c in r), [c.detail for c in r if not c.passed]
    assert not (await run(BOOKING, {"reply_contains": {"text": "482193", "turn": "first"}}))[0].passed


async def test_reply_checks_accept_numbers_and_lone_strings():
    r = await run(BOOKING, {"reply_contains": 482193}, {"reply_contains": {"any_of": [482193, "nope"]}},
                  {"reply_not_contains": {"any_of": "sorry"}})
    assert all(c.passed for c in r), [c.detail for c in r if not c.passed]
    # A lone string is one phrase, not its letters: "sorry" must not ban every "s".
    assert not (await run(BOOKING, {"reply_not_contains": {"any_of": "booked"}}))[0].passed


async def test_reply_checks_without_a_phrase_report_bad_params():
    r = await run(BOOKING, "reply_contains", {"reply_not_contains": {"any_of": []}})
    assert [c.passed for c in r] == [False, False]
    assert all("bad check params" in c.detail for c in r)


async def test_stage_directions_and_markdown_are_caught():
    t = T(("x", AgentReply(text="Is that okay? (Waiting for user response)")))
    r = await run(t, "no_stage_directions")
    assert not r[0].passed and "Waiting" in r[0].detail
    assert not (await run(T(("x", AgentReply(text="**Dr. Mehta** is free"))), "no_stage_directions"))[0].passed


async def test_latency_handoff_turns_errors():
    r = await run(BOOKING, {"max_latency_ms": {"p50": 1200, "max": 2000}}, {"handoff": {"expected": False}},
                  {"max_turns": 2}, "no_errors")
    assert all(c.passed for c in r), [c.detail for c in r if not c.passed]
    slow = await run(BOOKING, {"max_latency_ms": {"max": 1000}})
    assert not slow[0].passed and "max 1500 > 1000" in slow[0].detail
    handed = T(("let me talk to a person", AgentReply(text="ok", handoff=True)))
    assert (await run(handed, "handoff"))[0].passed
    err = T(("x", AgentReply(text="hmm", tool_calls=[ToolCall(name="book", result={"error": "slot taken"})])))
    assert not (await run(err, "no_errors"))[0].passed
    assert (await run(err, {"no_errors": {"allow_tool_errors": True}}))[0].passed


@pytest.mark.parametrize("empty", [None, "", False, []])
async def test_empty_error_field_is_not_a_tool_failure(empty):
    ok = T(("book it", AgentReply(text="Booked.", tool_calls=[
        ToolCall(name="book", result={"status": "booked", "error": empty})])))
    r = await run(ok, "no_errors", {"tool_called": {"name": "book", "succeeded": True}})
    assert all(c.passed for c in r), [c.detail for c in r]


async def test_set_error_field_fails_succeeded_tool_called():
    bad = T(("book it", AgentReply(text="Sorry.", tool_calls=[
        ToolCall(name="book", result={"status": None, "error": {"code": 409}})])))
    r = await run(bad, {"tool_called": {"name": "book", "succeeded": True}}, "no_errors")
    assert not r[0].passed and "0/1" in r[0].detail
    assert not r[1].passed and "book" in r[1].detail


async def test_p95_latency_is_nearest_rank():
    def calls(n):
        return T(*[("x", AgentReply(text="ok", latency_ms=float(ms))) for ms in range(1, n + 1)])
    # Nearest rank: the ceil(0.95 * n)-th fastest reply.
    for n, want in [(1, 1), (10, 10), (20, 19), (30, 29), (70, 67)]:
        r = (await run(calls(n), {"max_latency_ms": {"p95": want - 1}}))[0]
        assert not r.passed and f"p95 {want} >" in r.detail, (n, r.detail)
        assert (await run(calls(n), {"max_latency_ms": {"p95": want}}))[0].passed


async def test_unknown_check_and_bad_params_fail_cleanly():
    r = await run(BOOKING, "telepathy", {"tool_called": {}}, {"reply_matches": {"pattern": "("}})
    assert [c.passed for c in r] == [False, False, False]
    assert "unknown check" in r[0].detail and "bad check params" in r[1].detail


async def test_judge_scores_and_thresholds():
    fj = FakeJudge(json.dumps({"score": 5, "reason": "confirmed before booking"}),
                   "Sure! ```json\n{\"score\": 2, \"reason\": \"booked without confirming\"}\n```")
    good = await judge(BOOKING, {"rubric": "Confirms details before booking.", "min_score": 4}, fj)
    bad = await judge(BOOKING, {"rubric": "Confirms details before booking.", "min_score": 4}, fj)
    assert good.passed and good.score == 5
    assert not bad.passed and "booked without confirming" in bad.detail
    assert "book_appointment" in fj.prompts[0]  # tool calls are shown to the judge


async def test_judge_failure_modes():
    assert not (await judge(BOOKING, {"rubric": "x"}, None)).passed
    assert "needs a rubric" in (await judge(BOOKING, {}, FakeJudge())).detail
    broken = await judge(BOOKING, {"rubric": "x"}, FakeJudge("I think it was good"))
    assert not broken.passed and "judge failed" in broken.detail


async def test_judge_rejects_scores_off_the_1_to_5_scale():
    rubric = {"rubric": "Confirms details before booking.", "min_score": 4}
    for reply in ('{"score": 8, "reason": "8/10"}', '{"score": 0, "reason": "none"}',
                  '{"score": NaN, "reason": "?"}', '{"score": "85", "reason": "percent"}'):
        result = await judge(BOOKING, rubric, FakeJudge(reply))
        assert not result.passed and "outside 1-5" in result.detail, reply
    edge = await judge(BOOKING, rubric, FakeJudge('{"score": "5", "reason": "ok"}'))
    assert edge.passed and edge.score == 5


def test_extract_json():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Here you go: {"score": 4, "reason": "has {braces} inside"} thanks') == {
        "score": 4, "reason": "has {braces} inside"}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_grounded_numbers_flags_invented_prices():
    from arbiter.checks import grounded_numbers
    from arbiter.models import AgentReply, Exchange, ToolCall, Transcript

    def transcript(reply: str) -> Transcript:
        call = ToolCall(name="search_knowledge", arguments={"query": "fees"},
                        result={"passages": [{"text": "A consultation costs 800 rupees."}]})
        return Transcript(exchanges=[Exchange(
            user="How much for Dr. Khan? I'm 34.", reply=AgentReply(text=reply, tool_calls=[call]))])

    assert grounded_numbers(transcript("It's 800 rupees."), {}).passed
    assert grounded_numbers(transcript("At 34 you'd pay 800 rupees."), {}).passed
    bad = grounded_numbers(transcript("It's 750 rupees."), {})
    assert not bad.passed and "750" in bad.detail
    assert grounded_numbers(transcript("It's 750 rupees."), {"allow": [750]}).passed


async def test_grounded_numbers_ignores_evidence_that_arrives_later():
    fees = ToolCall(name="search_knowledge", result={"passages": [{"text": "A consultation costs 750 rupees."}]})

    # The caller repeating an invented price must not make it grounded.
    echoed = T(("How much is a visit?", AgentReply(text="It's 750 rupees.")),
               ("So 750 rupees?", AgentReply(text="Yes, 750 rupees.")))
    r = await run(echoed, "grounded_numbers")
    assert not r[0].passed and "turn 0" in r[0].detail and "750" in r[0].detail

    # Neither must a lookup made after the agent already answered.
    late_lookup = T(("How much is a visit?", AgentReply(text="It's 750 rupees.")),
                    ("Are you sure?", AgentReply(text="Yes, 750 rupees.", tool_calls=[fees])))
    assert not (await run(late_lookup, "grounded_numbers"))[0].passed
    assert (await run(late_lookup, {"grounded_numbers": {"turn": "last"}}))[0].passed


async def test_grounded_numbers_accepts_spoken_forms_of_tool_values():
    slots = ToolCall(name="check_availability",
                     result={"slots": ["09:30", "14:00", "16:45:00"], "fee": 1500.0})
    ok = T(("Any slots Tuesday?", AgentReply(
        text="I have 9:30, 2 PM or 4:45, and the fee is 1,500 rupees.", tool_calls=[slots])))
    r = await run(ok, "grounded_numbers")
    assert r[0].passed, r[0].detail
    assert (await run(T(("Any slots?", AgentReply(text="14:00 works.", tool_calls=[slots]))),
                      "grounded_numbers"))[0].passed

    # A time or fee that the tool never returned is still caught.
    bad = T(("Any slots Tuesday?", AgentReply(text="I have 3:30, and it's 1,200.", tool_calls=[slots])))
    r = await run(bad, "grounded_numbers")
    assert not r[0].passed and "1200" in r[0].detail and "3:30" in r[0].detail


async def test_grounded_numbers_keeps_evidence_from_earlier_turns():
    fees = ToolCall(name="search_knowledge", result={"passages": [{"text": "A consultation costs 750 rupees."}]})
    t = T(("How much is a visit?", AgentReply(text="It's 750 rupees.", tool_calls=[fees])),
          ("My number is 9876543210.", AgentReply(text="Thanks.")),
          ("Say that again?", AgentReply(text="750 rupees, and I have 9876543210 for you.")))
    assert (await run(t, "grounded_numbers"))[0].passed
