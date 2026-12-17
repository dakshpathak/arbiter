"""Reports: terminal, JSON, JUnit XML (for CI test tabs), Markdown (GitHub step summary)
and a self-contained HTML page with every transcript."""

from __future__ import annotations

import html
import json
import re
import statistics
from pathlib import Path
from xml.etree import ElementTree as ET

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from arbiter.compare import Comparison
from arbiter.models import SuiteResult

STATUS_STYLE = {"pass": "green", "flaky": "yellow", "fail": "red", "error": "magenta"}
STATUS_ICON = {"pass": "✅", "flaky": "⚠️", "fail": "❌", "error": "💥"}

# Control characters XML 1.0 does not allow, even escaped. One in an agent's reply would make
# CI reject the whole JUnit file.
_XML_INVALID = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _xml_safe(text: str) -> str:
    return _XML_INVALID.sub("\ufffd", text)


def _p50(values: list[float]) -> str:
    return f"{statistics.median(values):.0f} ms" if values else "–"


def print_console(result: SuiteResult, console: Console | None = None,
                  comparison: Comparison | None = None) -> None:
    console = console or Console()
    table = Table(title=escape(f"{result.name} · {result.target}"), title_justify="left")
    table.add_column("Scenario", overflow="fold")
    table.add_column("Status")
    table.add_column("Pass rate", justify="right")
    table.add_column("Median latency", justify="right")
    table.add_column("Failing checks", overflow="fold")
    for s in result.scenarios:
        failing: dict[str, str] = {}
        for run in s.runs:
            if run.error:
                failing.setdefault("error", run.error[:120])
            for c in run.checks:
                if not c.passed:
                    failing.setdefault(c.kind, c.detail[:120])
        notes = "; ".join(f"{k}: {v}" for k, v in failing.items())
        style = STATUS_STYLE[s.status]
        table.add_row(escape(s.id), f"[{style}]{s.status}[/{style}]",
                      f"{s.pass_rate:.0%} ({sum(r.passed for r in s.runs)}/{len(s.runs)})",
                      _p50(s.latencies), escape(notes))
    console.print(table)
    counts = result.counts()
    console.print(
        f"[green]{counts['pass']} passed[/green] · [yellow]{counts['flaky']} flaky[/yellow] · "
        f"[red]{counts['fail']} failed[/red] · [magenta]{counts['error']} errored[/magenta] "
        f"in {result.duration_s:.1f}s")
    if comparison:
        regs = comparison.regressions
        if regs:
            console.print(f"[red bold]{len(regs)} regression(s) vs baseline:[/red bold]")
            for d in regs:
                console.print(f"  [red]• {escape(d.id)}[/red]: {d.note}")
        else:
            console.print("[green]No regressions vs baseline.[/green]")


def write_json(result: SuiteResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def write_junit(result: SuiteResult, path: Path) -> None:
    counts = result.counts()
    suite = ET.Element("testsuite", name=result.name, tests=str(len(result.scenarios)),
                       failures=str(counts["fail"] + counts["flaky"]), errors=str(counts["error"]),
                       time=f"{result.duration_s:.2f}")
    for s in result.scenarios:
        case = ET.SubElement(suite, "testcase", classname=result.name, name=s.id,
                             time=f"{sum(r.duration_s for r in s.runs):.2f}")
        if s.status in ("fail", "flaky"):
            details = []
            for run in s.runs:
                for c in run.checks:
                    if not c.passed:
                        details.append(f"run {run.index}: {c.kind}: {c.detail}")
            fail = ET.SubElement(case, "failure", message=f"{s.status}: pass rate {s.pass_rate:.0%}")
            fail.text = _xml_safe("\n".join(details))
        elif s.status == "error":
            err = ET.SubElement(case, "error", message="target error")
            err.text = _xml_safe("\n".join(r.error or "" for r in s.runs))
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def markdown_summary(result: SuiteResult, comparison: Comparison | None = None) -> str:
    counts = result.counts()
    lines = [f"## Arbiter · {result.name}",
             "",
             f"**{counts['pass']}** passed · **{counts['flaky']}** flaky · **{counts['fail']}** "
             f"failed · **{counts['error']}** errored · {result.duration_s:.1f}s against "
             f"`{result.target}`",
             "",
             "| | Scenario | Pass rate | Median latency | First failing check |",
             "|---|---|---|---|---|"]
    for s in result.scenarios:
        first = next((f"{c.kind}: {c.detail}" for r in s.runs for c in r.checks if not c.passed),
                     next((r.error for r in s.runs if r.error), ""))
        first = (first or "").replace("|", "\\|")[:140]
        lines.append(f"| {STATUS_ICON[s.status]} | `{s.id}` | {s.pass_rate:.0%} | "
                     f"{_p50(s.latencies)} | {first} |")
    if comparison and comparison.diffs:
        regs = comparison.regressions
        lines += ["", f"### vs baseline: {len(regs)} regression(s)"]
        for d in comparison.diffs:
            if d.change != "same":
                lines.append(f"- **{d.change}** `{d.id}` {d.note}")
    return "\n".join(lines) + "\n"


def write_html(result: SuiteResult, path: Path, comparison: Comparison | None = None) -> None:
    e = html.escape
    counts = result.counts()
    all_lat = [v for s in result.scenarios for v in s.latencies]
    total_runs = sum(len(s.runs) for s in result.scenarios)
    passed_runs = sum(r.passed for s in result.scenarios for r in s.runs)
    regress = {d.id: d for d in comparison.regressions} if comparison else {}

    cards = "".join(
        f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div></div>'
        for k, v in [
            ("Scenarios passing", f"{counts['pass']}/{len(result.scenarios)}"),
            ("Runs passing", f"{passed_runs}/{total_runs}"),
            ("Flaky", counts["flaky"]),
            ("Median latency", _p50(all_lat)),
            ("Regressions", len(regress) if comparison else "–"),
        ])

    rows = []
    for s in result.scenarios:
        runs_html = []
        for run in s.runs:
            checks = "".join(
                f'<li class="{"ok" if c.passed else "bad"}"><b>{e(c.kind)}</b> {e(c.detail)}</li>'
                for c in run.checks)
            if run.error:
                checks = f'<li class="bad"><b>error</b> {e(run.error)}</li>' + checks
            convo = []
            if run.transcript.greeting:
                convo.append(f'<div class="m agent"><span>Agent</span>{e(run.transcript.greeting)}</div>')
            for x in run.transcript.exchanges:
                convo.append(f'<div class="m user"><span>User</span>{e(x.user)}</div>')
                for t in x.reply.tool_calls:
                    convo.append(f'<div class="tool">🛠 {e(t.name)}({e(json.dumps(t.arguments, ensure_ascii=False))}) → '
                                 f'{e(json.dumps(t.result, ensure_ascii=False)[:300])}</div>')
                if x.reply.handoff:
                    convo.append('<div class="tool">🙋 handed off to a human</div>')
                lat = f' <i>{x.reply.latency_ms:.0f} ms</i>' if x.reply.latency_ms else ""
                convo.append(f'<div class="m agent"><span>Agent{lat}</span>{e(x.reply.text)}</div>')
            runs_html.append(
                f'<details class="run"><summary>{"✅" if run.passed else "❌"} Run {run.index + 1} '
                f'· {run.duration_s:.1f}s</summary><ul class="checks">{checks}</ul>'
                f'<div class="convo">{"".join(convo)}</div></details>')
        reg = regress.get(s.id)
        rows.append(
            f'<section class="sc {s.status}"><header><span class="badge {s.status}">{s.status}</span>'
            f'<h3>{e(s.id)}</h3><span class="rate">{s.pass_rate:.0%}</span></header>'
            f'<p class="desc">{e(s.description)}{" · " + " ".join("#" + e(t) for t in s.tags) if s.tags else ""}</p>'
            f'{f"<p class=reg>Regression: {e(reg.note)}</p>" if reg else ""}'
            f'{"".join(runs_html)}</section>')

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Arbiter report · {e(result.name)}</title>
<style>
:root{{--bg:#0b0f0e;--p:#121a18;--l:#22302c;--t:#e6efec;--m:#8aa39b;--g:#2dd4bf;--r:#fb7185;--y:#f5b544;--v:#a78bfa}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--t);font:14px/1.55 Inter,system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:28px 20px 60px}}h1{{margin:0;font-size:22px}}.sub{{color:var(--m);margin:4px 0 20px}}
.cards{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:24px}}.card{{background:var(--p);border:1px solid var(--l);border-radius:14px;padding:14px}}
.k{{color:var(--m);font-size:12px}}.v{{font-size:24px;font-weight:700;margin-top:4px}}
.sc{{background:var(--p);border:1px solid var(--l);border-radius:14px;padding:14px 16px;margin-bottom:12px}}
.sc.fail,.sc.error{{border-color:#5a2633}}.sc.flaky{{border-color:#5a4720}}
header{{display:flex;align-items:center;gap:10px}}h3{{margin:0;font-size:15px;font-family:ui-monospace,monospace;flex:1}}
.rate{{font-weight:700}}.badge{{font-size:11px;font-weight:700;text-transform:uppercase;padding:2px 8px;border-radius:999px}}
.badge.pass{{background:#0f3b35;color:var(--g)}}.badge.fail{{background:#3b1520;color:var(--r)}}.badge.flaky{{background:#3b2f12;color:var(--y)}}.badge.error{{background:#2c1d45;color:var(--v)}}
.desc{{color:var(--m);margin:6px 0}}.reg{{color:var(--r);font-weight:600;margin:4px 0}}
details.run{{border-top:1px dashed var(--l);padding:8px 0}}summary{{cursor:pointer;color:var(--m)}}
.checks{{list-style:none;padding:0;margin:8px 0}}.checks li{{padding:3px 0}}.checks li.ok b{{color:var(--g)}}.checks li.bad b{{color:var(--r)}}
.convo{{display:flex;flex-direction:column;gap:6px;background:#0e1513;border-radius:10px;padding:10px}}
.m span{{display:block;font-size:11px;color:var(--m)}}.m span i{{font-style:normal;margin-left:6px}}.m.user{{color:#bff5ec}}.tool{{font:12px ui-monospace,monospace;color:var(--m)}}
@media(max-width:800px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><main>
<h1>Arbiter · {e(result.name)}</h1>
<p class="sub">{e(result.target)} · {e(result.started_at)} · {result.duration_s:.1f}s</p>
<div class="cards">{cards}</div>
{"".join(rows)}
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
