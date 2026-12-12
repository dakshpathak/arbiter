import pytest
from pydantic import ValidationError

from arbiter.config import ConfigError, load_scenarios, load_suite
from arbiter.models import CheckSpec, Scenario


def test_scenario_accepts_plain_string_turns_and_single_key_checks():
    s = Scenario(id="a", turns=["hi", {"user": "bye"}],
                 checks=[{"tool_called": {"name": "x"}}, "no_stage_directions", {"max_turns": 3}])
    assert [t.user for t in s.turns] == ["hi", "bye"]
    assert s.checks[0] == CheckSpec(kind="tool_called", params={"name": "x"})
    assert s.checks[1].kind == "no_stage_directions"
    assert s.checks[2].params == {"value": 3}


@pytest.mark.parametrize("bad", [
    {"id": "a", "checks": ["no_errors"]},                                         # no turns, no simulate
    {"id": "a", "turns": ["x"], "simulate": {"persona": "p", "goal": "g"}, "checks": ["no_errors"]},
    {"id": "a", "turns": ["x"]},                                                  # no checks
    {"id": "Bad Id", "turns": ["x"], "checks": ["no_errors"]},
])
def test_invalid_scenarios_are_rejected(bad):
    with pytest.raises(ValidationError):
        Scenario(**bad)


def test_load_suite_and_multi_doc_scenarios(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_URL", "ws://example:9000/ws/call")
    (tmp_path / "arbiter.yaml").write_text(
        "name: t\ntarget:\n  type: vesper\n  url: ${AGENT_URL}\n  other: ${UNSET_VAR_X:-fallback}\nrepeat: 2\n")
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "a.yaml").write_text(
        "id: one\nturns: [hi]\nchecks: [no_errors]\ntags: [smoke]\n---\n"
        "id: two\nturns: [yo]\nchecks: [no_errors]\n")
    suite = load_suite(tmp_path / "arbiter.yaml")
    assert suite.target.options["url"] == "ws://example:9000/ws/call"
    assert suite.target.options["other"] == "fallback"
    assert [s.id for s in load_scenarios(suite)] == ["one", "two"]
    assert [s.id for s in load_scenarios(suite, tags=["smoke"])] == ["one"]
    assert load_scenarios(suite)[0].source == "scenarios/a.yaml"


def test_duplicate_ids_are_an_error(tmp_path):
    (tmp_path / "arbiter.yaml").write_text("target: {type: vesper}\n")
    (tmp_path / "scenarios").mkdir()
    for f in ("a", "b"):
        (tmp_path / "scenarios" / f"{f}.yaml").write_text("id: same\nturns: [hi]\nchecks: [no_errors]\n")
    with pytest.raises(ConfigError, match="duplicate"):
        load_scenarios(load_suite(tmp_path / "arbiter.yaml"))


def test_missing_config_has_a_helpful_message(tmp_path):
    with pytest.raises(ConfigError, match="arbiter init"):
        load_suite(tmp_path / "nope.yaml")
