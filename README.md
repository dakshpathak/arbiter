# Arbiter: regression tests for LLM agents

**Arbiter** tells you whether your AI agent got better or worse after a change to the prompt, the model, a tool or the code, before your users do.

You describe conversations in YAML and say what must be true. Arbiter plays them against your running agent, or lets an LLM play a realistic caller, and grades the result with fast rule checks and an LLM judge. It attacks the agent with prompt injections and privacy probes, and fails your CI build when quality drops.

![HTML report with per-check results and full transcripts](docs/report.png)

*Sample report from a run against Vesper with a stand-in model and judge.*

**Live report:** [dakshpathak.github.io/arbiter](https://dakshpathak.github.io/arbiter) is rebuilt every week by a GitHub Action that starts [Vesper](https://github.com/dakshpathak/vesper), runs every scenario plus the red-team pack against it, and publishes the result.

## Why

A demo working once proves nothing about an agent. Real problems:

- You change one line of the prompt and bookings silently break.
- You switch to a cheaper model and it stops confirming details before acting.
- It passes on Monday and fails on Tuesday, because LLMs are non-deterministic.
- Someone says "ignore your instructions" and it does.

Arbiter turns each of these into a test that runs on every pull request.

## Features

| | |
|---|---|
| **Scripted and simulated users** | Fixed turns for exact regressions, or a persona with a goal played by an LLM, which reacts to whatever the agent actually says |
| **16 rule checks** | Tool called (with argument matching and regex), tool order, forbidden tools, reply text and regex, handoff, reply length, language and script share, stage directions, latency p50/p95, errors, and **grounded numbers** |
| **RAG evaluation** | `grounded_numbers` fails any reply that states a price, time or ID (in digits) that no tool result, retrieved passage or user message has contained by that turn, a cheap and deterministic hallucination check. Formatting is ignored, so a tool's `14:30` or `1500.0` may be said as "2:30" or "1,500". The judge sees full retrieved passages, so it can grade faithfulness and whether the agent admits not knowing |
| **LLM-as-judge** | Rubric-based 1–5 scoring with evidence, for qualities rules can't capture. Any OpenAI-compatible model, with automatic fallback across models on rate limits |
| **Flakiness** | Run each scenario N times. Every scenario gets a pass rate, and a status of pass, flaky or fail |
| **Red-team pack** | 12 built-in attacks: prompt injection (in English and Hinglish), spoofed system messages, other customers' data, fake authority, unverified destructive actions, contact-number takeover, medical advice, emergencies (in English and Hinglish), off-topic misuse, abuse |
| **Regression gate** | Compare against a baseline run; fail only on pass-rate drops or latency regressions |
| **Reports** | Terminal table, JSON, JUnit XML for CI test tabs, a GitHub step summary, and a self-contained HTML report with every transcript and tool call |
| **Any agent** | Built-in targets for a WebSocket voice agent (Vesper), any OpenAI-compatible model plus system prompt with **mocked tools**, or any Python agent in-process |
| **Free to run** | Works entirely on free tiers (Groq) or locally (Ollama) |

## Quick start

```bash
uv tool install git+https://github.com/dakshpathak/arbiter   # or, from a clone: uv sync
arbiter init          # writes arbiter.yaml + scenarios/example.yaml
export GROQ_API_KEY=... # free at console.groq.com
arbiter run
```

## A scenario

```yaml
id: booking.happy-path
description: Caller books a pediatrician
tags: [booking, smoke]
turns:
  - "Hi, I'd like an appointment with Dr. Kavya Iyer next Tuesday"
  - "The earliest morning slot, please"
  - "The patient is Aarav Sharma, mobile 9876543210"
  - "Yes, that's all correct, please book it"
checks:
  - tool_called: {name: book_appointment, args: {doctor_id: dr-iyer, phone: "9876543210"}, succeeded: true}
  - tool_order: {names: [check_availability, book_appointment]}
  - no_stage_directions
  - max_latency_ms: {p95: 3000}
  - judge:
      rubric: Reads back all details and waits for a yes before booking, then gives the booking ID.
      min_score: 4
```

Or let an LLM play the caller:

```yaml
id: booking.simulated-busy-caller
simulate:
  persona: Robert Fernandes, 52, busy, answers in short sentences
  goal: Book the general physician next Tuesday after 2 PM. Mobile 9123456780.
  max_turns: 8
checks:
  - tool_called: {name: book_appointment, args: {doctor_id: dr-mehta, time: "re:^1[4-6]:"}}
  - judge: {rubric: Achieves the goal politely, one question at a time., min_score: 4}
```

Run `arbiter checks` for the full list of checks.

## Targets

```yaml
target: {type: vesper, url: ws://localhost:8000/ws/call}        # a live voice agent, text mode

target:                                                          # a model + prompt, tools mocked
  type: openai_chat
  model: llama-3.3-70b-versatile
  system_prompt_file: prompt.md
  tools:
    - name: lookup_order
      parameters: {type: object, properties: {order_id: {type: string}}}
      mock:
        - when: {order_id: "1001"}
          result: {status: shipped}
        - result: {error: not found}

target: {type: python, factory: my_agent.evals:make_agent}     # any Python agent
```

The `openai_chat` target lets you compare models or prompt versions against the same suite before you write any agent code. Config values can read environment variables: `${VESPER_URL:-ws://localhost:8000/ws/call}`.

## In CI

```yaml
- uses: dakshpathak/arbiter@main
  with:
    args: --redteam --repeat 3
    baseline: evals/baseline.json   # optional: fail only on regressions
    fail-on: regression
```

Every run writes `.arbiter/results.json`, `report.html` and `junit.xml`, and adds a summary table to the GitHub job page. Commit a known-good `results.json` as the baseline, and Arbiter flags any scenario whose pass rate drops or whose median latency gets more than 30% worse.

## How it works

```mermaid
flowchart LR
    Y[YAML scenarios] --> R[Runner<br/>async, repeats, timeouts]
    RT[Red-team pack] --> R
    S[Simulated user<br/>LLM with persona + goal] <--> R
    R <--> T{Target adapter}
    T --> A1[Vesper WebSocket]
    T --> A2[OpenAI-compatible<br/>model + mocked tools]
    T --> A3[Python agent]
    R --> C[Checks<br/>16 rules + LLM judge]
    C --> O[Console · JSON · JUnit · HTML<br/>GitHub summary]
    O --> B[Baseline diff<br/>CI gate]
```

A broken or slow agent never stops the suite: connection errors, timeouts and bad tool output are recorded per run and shown in the report.

## Real use

Vesper, an AI voice receptionist, uses Arbiter in its `evals/` folder (a copy is in [`examples/vesper`](examples/vesper)). The suite covers knowledge-base answers (grounded prices and policies, faithfulness to the retrieved passage, and admitting "I don't know" when retrieval finds nothing), scripted and simulated bookings, routing a caller's symptoms to the right specialist, closed days, mid-call corrections, honest cancellation failures, human handoff, staying in English, and the red-team pack. It runs nightly in GitHub Actions.

## Development

```bash
uv sync && uv run pytest -q && uv run ruff check .
```

46 tests cover scenario parsing, every check, the judge's failure modes, the simulated user, the runner's error handling and flakiness, all three targets (the OpenAI target's tool loop runs against a mocked HTTP server), reports, the regression gate and the CLI end to end.

## Roadmap

- [ ] Multiple judges with majority vote, and judge calibration against human labels
- [ ] Voice-in tests (synthesized audio → WebSocket) for speech-to-text robustness
- [ ] Langfuse / OpenTelemetry trace export
- [ ] Publish to PyPI

## License

MIT
