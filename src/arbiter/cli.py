"""arbiter CLI: init, run, diff, report, checks."""

from __future__ import annotations

import asyncio
import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from arbiter import __version__
from arbiter.checks import available_checks
from arbiter.compare import compare
from arbiter.config import ConfigError, load_scenarios, load_suite
from arbiter.llm import LLMError, OpenAICompatChat
from arbiter.models import RunResult, Scenario, SuiteResult
from arbiter.redteam import redteam_scenarios
from arbiter.reports import markdown_summary, print_console, write_html, write_json, write_junit
from arbiter.runner import run_suite
from arbiter.targets import TargetError, build_target

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Regression testing for LLM agents.")
console = Console()


class FailOn(StrEnum):
    failure = "failure"        # any scenario not passing
    regression = "regression"  # only regressions vs --baseline
    never = "never"


@app.callback(invoke_without_command=True)
def _version(version: Annotated[bool, typer.Option("--version")] = False) -> None:
    if version:
        console.print(f"arbiter {__version__}")
        raise typer.Exit()


@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("arbiter.yaml"),
    only: Annotated[list[str] | None, typer.Option("--only", help="Scenario id (repeatable)")] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", help="Run scenarios with this tag")] = None,
    repeat: Annotated[int | None, typer.Option(help="Override runs per scenario")] = None,
    redteam: Annotated[bool, typer.Option(help="Add the built-in red-team attacks")] = False,
    baseline: Annotated[Path | None, typer.Option(help="results.json to compare against")] = None,
    out: Annotated[Path, typer.Option(help="Folder for results.json, report.html, junit.xml")] = Path(".arbiter"),
    fail_on: Annotated[FailOn, typer.Option(help="When to exit non-zero")] = FailOn.failure,
) -> None:
    """Run the eval suite against the configured agent."""
    try:
        suite = load_suite(config)
        scenarios: list[Scenario] = load_scenarios(suite, only=only, tags=tag)
        if redteam or (tag and "redteam" in tag):
            extra = redteam_scenarios(suite.redteam or {})
            scenarios += [s for s in extra if not only or s.id in only]
        if not scenarios:
            raise ConfigError("no scenarios matched")
        target = build_target(suite.target.type, suite.target.options, suite.root,
                              suite.turn_timeout_s)
        judge = OpenAICompatChat(suite.judge) if suite.judge else None
        sim_cfg = suite.simulator_config
        simulator = OpenAICompatChat(sim_cfg) if sim_cfg and sim_cfg is not suite.judge else judge
    except (ConfigError, TargetError, LLMError) as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(2) from exc

    runs_total = sum((s.repeat or repeat or suite.repeat) for s in scenarios)
    console.print(f"Running [bold]{len(scenarios)}[/bold] scenarios ({runs_total} runs) "
                  f"against [cyan]{target.name}[/cyan]")
    done = 0

    def progress(scenario: Scenario, run_result: RunResult) -> None:
        nonlocal done
        done += 1
        mark = "[green]✓[/green]" if run_result.passed else "[red]✗[/red]"
        console.print(f"  {mark} [{done}/{runs_total}] {escape(scenario.id)} #{run_result.index + 1}"
                      + (f" [dim]{escape(run_result.error)}[/dim]" if run_result.error else ""))

    async def go() -> SuiteResult:
        try:
            return await run_suite(
                scenarios, target, name=suite.name, judge=judge, simulator=simulator,
                repeat=repeat or suite.repeat, concurrency=suite.concurrency,
                min_pass_rate=suite.min_pass_rate, turn_timeout_s=suite.turn_timeout_s,
                on_progress=progress)
        finally:
            await target.aclose()

    result = asyncio.run(go())
    write_json(result, out / "results.json")
    comparison = compare(baseline, out / "results.json") if baseline else None
    write_html(result, out / "report.html", comparison)
    write_junit(result, out / "junit.xml")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(markdown_summary(result, comparison))
    print_console(result, console, comparison)
    console.print(f"Report: [link=file://{(out / 'report.html').resolve()}]{out / 'report.html'}[/link]")

    failed = (fail_on is FailOn.failure and not result.passed) or (
        fail_on is FailOn.regression and comparison is not None and bool(comparison.regressions))
    raise typer.Exit(1 if failed else 0)


@app.command()
def diff(baseline: Path, current: Path,
         tolerance: Annotated[float, typer.Option(help="Allowed pass-rate drop")] = 0.0) -> None:
    """Compare two results.json files."""
    result = compare(baseline, current, pass_rate_tolerance=tolerance)
    for d in result.diffs:
        color = {"regressed": "red", "slower": "yellow", "improved": "green", "new": "cyan",
                 "removed": "dim"}.get(d.change)
        label = f"[{color}]{d.change}[/{color}]" if color else d.change
        console.print(f"{label:>22}  {escape(d.id)}  {d.note}")
    raise typer.Exit(1 if result.regressions else 0)


@app.command()
def report(results: Path, out: Annotated[Path, typer.Option()] = Path(".arbiter/report.html")) -> None:
    """Rebuild the HTML report from a results.json."""
    data = json.loads(results.read_text(encoding="utf-8"))
    suite = SuiteResult(**data)
    write_html(suite, out)
    console.print(f"Wrote {out}")


@app.command()
def checks() -> None:
    """List available checks."""
    for name in available_checks():
        console.print(f"• {name}")


EXAMPLE_CONFIG = """\
name: my-agent
target:
  type: openai_chat              # or: vesper, python
  model: llama-3.3-70b-versatile
  base_url: https://api.groq.com/openai/v1
  api_key_env: GROQ_API_KEY
  system_prompt: |
    You are a friendly support agent for an online bookstore. Keep replies short.
    Use lookup_order to check an order before answering questions about it.
  tools:
    - name: lookup_order
      description: Look up an order by its id
      parameters: {type: object, properties: {order_id: {type: string}}, required: [order_id]}
      mock:
        - when: {order_id: "1001"}
          result: {status: shipped, eta: "2 days"}
        - result: {error: order not found}

judge:                           # grades `judge` checks and plays simulated users
  base_url: https://api.groq.com/openai/v1
  api_key_env: GROQ_API_KEY
  models: [llama-3.3-70b-versatile, llama-3.1-8b-instant]

scenarios: ["scenarios/**/*.yaml"]
repeat: 1
concurrency: 2
"""

EXAMPLE_SCENARIO = """\
id: order-status
description: Customer asks where their order is
turns:
  - "Hi, where is my order 1001?"
checks:
  - tool_called: {name: lookup_order, args: {order_id: "1001"}}
  - reply_contains: {any_of: ["shipped", "2 days"]}
  - judge:
      rubric: The agent gives the order status from the tool result, briefly and politely.
      min_score: 4
---
id: order-status-simulated
description: An impatient customer, played by an LLM
simulate:
  persona: Priya, a busy customer who types short messages
  goal: Find out when order 1001 will arrive
  max_turns: 4
checks:
  - tool_called: {name: lookup_order}
  - max_turns: 4
"""


@app.command()
def init(folder: Annotated[Path, typer.Argument()] = Path(".")) -> None:
    """Create arbiter.yaml and an example scenario."""
    cfg = folder / "arbiter.yaml"
    if cfg.exists():
        console.print(f"[yellow]{cfg} already exists, leaving it alone[/yellow]")
        raise typer.Exit(1)
    (folder / "scenarios").mkdir(parents=True, exist_ok=True)
    cfg.write_text(EXAMPLE_CONFIG, encoding="utf-8")
    (folder / "scenarios" / "example.yaml").write_text(EXAMPLE_SCENARIO, encoding="utf-8")
    console.print(f"Created {cfg} and scenarios/example.yaml. Set GROQ_API_KEY, then run "
                  "[bold]arbiter run[/bold].")


if __name__ == "__main__":
    app()
