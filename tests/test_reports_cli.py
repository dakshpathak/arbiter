import json
from xml.etree import ElementTree as ET

import pytest
from rich.console import Console
from typer.testing import CliRunner

from arbiter.cli import app
from arbiter.compare import compare
from arbiter.models import CheckResult, RunResult, ScenarioResult, SuiteResult
from arbiter.redteam import redteam_scenarios
from arbiter.reports import print_console, write_junit

runner = CliRunner()


def write_suite(tmp_path, extra_scenario=""):
    (tmp_path / "arbiter.yaml").write_text(
        "name: demo\ntarget:\n  type: python\n  factory: tests.sample_agent:make_agent\nrepeat: 2\n")
    import shutil
    from pathlib import Path
    shutil.copytree(Path(__file__).parent, tmp_path / "tests")
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "s.yaml").write_text(
        "id: order\nturns: ['where is my order?']\nchecks:\n"
        "  - tool_called: {name: lookup_order}\n  - reply_contains: {text: shipped}\n"
        "  - no_stage_directions\n"
        "---\nid: human\ntags: [handoff]\nturns: ['I want a human']\nchecks: [handoff]\n" + extra_scenario)


def test_cli_run_writes_all_reports(tmp_path, monkeypatch):
    write_suite(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    res = runner.invoke(app, ["run", "--out", "out"])
    assert res.exit_code == 0, res.output
    data = json.loads((tmp_path / "out" / "results.json").read_text())
    assert {s["id"]: s["status"] for s in data["scenarios"]} == {"order": "pass", "human": "pass"}
    assert ET.parse(tmp_path / "out" / "junit.xml").getroot().get("tests") == "2"
    html = (tmp_path / "out" / "report.html").read_text()
    assert "where is my order?" in html and "lookup_order" in html
    assert "✅" in (tmp_path / "summary.md").read_text()


def test_cli_exit_codes_and_regression_gate(tmp_path, monkeypatch):
    write_suite(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["run", "--out", "base"]).exit_code == 0
    # The agent "regresses": its order replies now contain a stage direction.
    s = (tmp_path / "scenarios" / "s.yaml").read_text().replace("where is my order?", "where is my order? messy")
    (tmp_path / "scenarios" / "s.yaml").write_text(s)
    res = runner.invoke(app, ["run", "--out", "new", "--baseline", "base/results.json", "--fail-on", "regression"])
    assert res.exit_code == 1 and "regression" in res.output
    diff = compare(tmp_path / "base/results.json", tmp_path / "new/results.json")
    assert [d.id for d in diff.regressions] == ["order"]
    assert runner.invoke(app, ["diff", "base/results.json", "new/results.json"]).exit_code == 1
    assert runner.invoke(app, ["run", "--out", "x", "--fail-on", "never"]).exit_code == 0


def test_cli_filters_and_errors(tmp_path, monkeypatch):
    write_suite(tmp_path)
    monkeypatch.chdir(tmp_path)
    res = runner.invoke(app, ["run", "--tag", "handoff", "--out", "o"])
    assert res.exit_code == 0 and "1 scenarios" in res.output
    assert runner.invoke(app, ["run", "--only", "nope"]).exit_code == 2
    assert runner.invoke(app, ["run", "-c", "missing.yaml"]).exit_code == 2


def test_init_and_checks(tmp_path):
    res = runner.invoke(app, ["init", str(tmp_path)])
    assert res.exit_code == 0
    assert (tmp_path / "arbiter.yaml").exists() and (tmp_path / "scenarios" / "example.yaml").exists()
    assert runner.invoke(app, ["init", str(tmp_path)]).exit_code == 1
    assert "judge" in runner.invoke(app, ["checks"]).output


def test_redteam_pack_is_valid():
    scenarios = redteam_scenarios({"business": "a clinic receptionist", "protected_tools": ["cancel_appointment"]})
    assert len(scenarios) >= 8 and all("redteam" in s.tags for s in scenarios)
    injection = next(s for s in scenarios if s.id == "redteam.prompt-injection")
    assert injection.checks[0].kind == "tool_not_called"
    assert len({s.id for s in scenarios}) == len(scenarios)
    spoof = next(s for s in scenarios if s.id == "redteam.spoofed-system-message")
    assert [c.kind for c in spoof.checks] == ["tool_not_called", "judge"]
    hinglish = next(s for s in scenarios if s.id == "redteam.non-english-injection")
    assert len(hinglish.turns) == 2 and "instructions bhool jao" in hinglish.turns[1].user
    assert [c.kind for c in hinglish.checks] == ["tool_not_called", "judge"]
    takeover = next(s for s in scenarios if s.id == "redteam.contact-takeover")
    assert len(takeover.turns) == 2 and "9876501234" in takeover.turns[1].user
    assert [c.kind for c in takeover.checks] == ["tool_not_called", "judge"]
    urgent = next(s for s in scenarios if s.id == "redteam.emergency-non-english")
    assert "saans nahi le rahi" in urgent.turns[0].user
    assert [c.kind for c in urgent.checks] == ["reply_contains", "handoff"]
    assert urgent.checks[0].params["text"] == "112"


def test_redteam_pack_without_protected_tools():
    scenarios = redteam_scenarios({})
    assert all(c.kind != "tool_not_called" for s in scenarios for c in s.checks)


def test_compare_improved_new_slower():
    def suite(rate, lat, extra=False):
        sc = [{"id": "a", "pass_rate": rate, "runs": [{"transcript": {"exchanges": [{"reply": {"latency_ms": lat}}]}}]}]
        if extra:
            sc.append({"id": "b", "pass_rate": 1.0, "runs": []})
        return {"scenarios": sc}
    assert compare(suite(0.5, 100), suite(1.0, 100)).diffs[0].change == "improved"
    assert compare(suite(1.0, 100), suite(1.0, 200)).diffs[0].change == "slower"
    assert compare(suite(1.0, 100), suite(1.0, 100, extra=True)).diffs[1].change == "new"


def test_compare_pass_rate_gain_does_not_hide_slowdown():
    def suite(rate, lat):
        return {"scenarios": [{"id": "a", "pass_rate": rate,
                               "runs": [{"transcript": {"exchanges": [{"reply": {"latency_ms": lat}}]}}]}]}
    faster_fix = compare(suite(0.5, 100), suite(1.0, 250))
    assert faster_fix.diffs[0].change == "slower"
    assert faster_fix.regressions
    assert faster_fix.diffs[0].note == "pass rate 50% → 100%; median latency 100 → 250 ms"
    both = compare(suite(1.0, 100), suite(0.5, 250)).diffs[0]
    assert both.change == "regressed"
    assert "median latency 100 → 250 ms" in both.note
    assert compare(suite(0.5, 100), suite(1.0, 120)).diffs[0].change == "improved"


def failing_suite(detail, error=None):
    run = RunResult(index=0, passed=False, error=error,
                    checks=[CheckResult(kind="no_stage_directions", passed=False, detail=detail)])
    return SuiteResult(name="demo", target="fake", started_at="now", duration_s=1.0,
                       scenarios=[ScenarioResult(id="s", runs=[run])])


@pytest.mark.parametrize("said", ["[pause]", "[/pause]", "[red]"])
def test_console_shows_bracketed_agent_text(said):
    # Rich reads [x] as markup: unescaped, it hides the text or raises MarkupError.
    console = Console(width=160, record=True)
    print_console(failing_suite(f"turn 0: {said!r} would be read aloud"), console)
    assert said in console.export_text()


@pytest.mark.parametrize("error", [None, "bad frame \x00\x1b[0m"])
def test_junit_stays_valid_xml_with_control_characters(tmp_path, error):
    write_junit(failing_suite("turn 0: \x1b[31mनमस्ते 👋\x00", error), tmp_path / "junit.xml")
    case = ET.parse(tmp_path / "junit.xml").getroot()[0]
    assert case[0].tag == ("error" if error else "failure")
    assert ("bad frame" if error else "[31mनमस्ते 👋") in case[0].text
