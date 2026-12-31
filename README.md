# Agent Flight Recorder

**Make LLM agents testable.** Record an agent's model calls to a cassette, replay them deterministically with no network and no API key, and fail the build when the agent's behaviour regresses.

[![CI](https://github.com/bygokul/agent-flight-recorder/actions/workflows/ci.yml/badge.svg)](https://github.com/bygokul/agent-flight-recorder/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

---

## The problem

Agent code is the least-tested code in most repositories, and not because anyone wants it that way. Testing an agent means calling a model, which is slow, nondeterministic, costs money, and needs a key CI doesn't have. So the tests don't get written, and agents ship on vibes.

Worse: the regressions that matter usually aren't failures. The agent still answers correctly — it just now takes nine tool calls instead of four, or costs 3× more, or quietly stopped calling the search tool. Nothing goes red. You find out from the invoice.

Flight Recorder makes an agent run into an artifact you can commit, replay, assert on, and diff.

```console
$ afr record -n research -- python my_agent.py
recorded 3 model call(s), 2 tool call(s) → cassettes/research

$ afr eval evals/agent-suite.yaml
case                 checks  tools  cost      tokens
research-agent       ✓ 8/8   2      $0.00865  2,269

   case            metric         change
▲  research-agent  tool_calls     4 → 9 (+125%)
▲  research-agent  output_tokens  310 → 1,847 (+496%)

FAIL 2 metric regression(s)
$ echo $?
2
```

That run happened with no API key, no network, and no spend.

---

## Quickstart

Run the included regression suite with Git and [uv](https://docs.astral.sh/uv/).
The first run downloads dependencies. The examples replay saved responses locally
without a model API key. The PyPI package named `agent-flight-recorder` is a different project.

```bash
git clone https://github.com/bygokul/agent-flight-recorder.git
cd agent-flight-recorder
uv run --frozen --no-dev afr verify all
uv run --frozen --no-dev afr eval evals/agent-suite.yaml --summary
```

The first command after setup checks the saved recordings. The second reports
which assertions passed and whether any tracked metrics regressed.

### In CI

The action expects `afr` on the runner’s PATH. After setup in this checkout, the executable is in `.venv/bin`.

```yaml
- uses: bygokul/agent-flight-recorder/.github/actions/agent-evals@main
  with:
    suite: evals/agent-suite.yaml
    comment: false
    fail-on-regression: true   # set false while you learn the noise floor
```

No `secrets:` block. That is the point.

---

## An eval suite

```yaml
name: refactor-agent
cassettes: cassettes/*

assertions:                       # gate this run — pass or fail
  - no_errors: {}
  - not_truncated: {}
  - tool_sequence: {contains: [read_file, run_tests]}
  - tool_budget: {max: 6}
  - contains: {text: "def add"}

metrics:                          # track over time — regression or not
  tool_calls:    {direction: lower_is_better, tolerance: 0.25, budget: 6}
  cost_usd:      {direction: lower_is_better, tolerance: 0.20, budget: 0.50}
  output_tokens: {direction: lower_is_better, tolerance: 0.30}

baseline: baseline.json
```

**Exit codes are the contract**: `0` clean, `1` assertions failed, `2` metrics regressed. Three states rather than two, so a team can adopt the gate in stages — fail on assertions today, watch metrics until the noise floor is understood, then start failing on regressions.

---

## Design decisions worth arguing about

### 1. Intercept HTTP, not the SDK

The recorder patches the transport layer, so one implementation covers the Anthropic, OpenAI, Gemini and Ollama SDKs — and it doesn't break when an SDK renames a method, because it never touches the SDK's Python surface.

The subtlety that makes this actually work: **there is more than one httpx.** The OpenAI SDK moved to `httpx2`, a separate distribution with the same API. Patching `httpx.HTTPTransport` alone silently misses every OpenAI call — no error, it just quietly hits the network during what you believed was an offline replay. So every installed httpx-compatible library gets patched, and `afr version` tells you which ones. "Silently recorded nothing" is the failure mode this project is engineered against.

Detection also falls back to the *shape of the request body*, because real deployments put a gateway in front of the model — LiteLLM, an internal proxy, a self-hosted shim — and a recorder that only recognises vendor hostnames records nothing from any of them.

### 2. Matching is a cascade, and failure is diagnosed

An agent re-run is not a deterministic sequence of identical requests: prompts carry timestamps, tool results carry fresh UUIDs, a retry reorders things. A matcher that only does exact-hash comparison fails on the second run and reports nothing more useful than "no match".

| Strategy | Matches on | Strength |
|---|---|---|
| `exact` | byte-identical canonical request | strongest |
| `normalized` | identical after dropping volatile paths | |
| `sequence` | next unconsumed call, in order | weakest, opt-out under `--strict` |

When nothing matches you get a JSON-path diff against the closest recorded candidate:

```
no recorded call matches this request
closest recorded call: span 1
  messages[0].content: 'What does calc.py do?' → 'A different prompt'
3 recorded call(s) still unconsumed
```

That diff had to survive an obstacle: every provider SDK catches transport exceptions and re-raises its own `APIConnectionError`, destroying it. So drift is answered with a 400 whose body *is* the diagnosis, and re-raised as the root cause when the block exits, with the SDK's error chained underneath.

### 3. Determinism is engineered, not hoped for

Spans carry millisecond offsets from the run's start, never wall-clock timestamps — so a cassette recorded on Tuesday and replayed on Friday produces byte-identical spans, and "did the agent change?" is a question about the agent rather than about the clock. During replay the clock is frozen, `random` is seeded, and `uuid4` walks a fixed sequence. Each is opt-out, because pinning global state is a real intrusion.

### 4. Redaction is on by default, at record time

Cassettes are meant to be committed — that's what makes CI free. It also means a cassette containing a live API key is a credential leak with a permanent home in your git history. Redaction runs **before anything touches disk**; redacting on read would be theatre.

Two complementary strategies, because either alone leaks: **by key** (anything under `authorization`, `x-api-key`, …, whatever its shape) and **by value** (known credential patterns anywhere in a payload — including a key pasted into a prompt, which key-based redaction would miss). `afr verify` re-scans committed cassettes, and is worth a pre-commit hook.

### 5. Cost is computed from recorded usage — with the cache tiers priced apart

A cache read is **0.1×** the input rate; a one-hour cache write is **2×**. That's a 20× spread, and collapsing them into "cached tokens" produces a cost report wrong by more than the number it reports — on a long agent loop, which is exactly where the money goes. Output is priced separately again (5× input on every current model), so "total tokens" hides the thing you actually pay for.

Unknown models cost `0.0` and are **reported by name**, because an invented rate is worse than an absent one, and a `$0` line that looks like a pass is worse than both.

### 6. The gate is statistically honest

LLM agents are nondeterministic. With one sample per case you cannot distinguish a regression from noise, so a baseline records the spread it observed (`afr baseline --runs 5`), and a change inside that spread is reported as **noise** rather than failing the build. A gate that cries wolf gets disabled within a week, and then nothing is watching.

`direction` and `budget` answer different questions and are checked separately: direction asks "worse than last time?" (relative, tolerant); budget asks "over the line?" (absolute). A budget must hold even when the baseline already breaches it — otherwise a bad baseline silently becomes the new normal.

---

## Recording sources

| Source | Produces | Replayable |
|---|---|---|
| HTTP interception (`afr record`) | `interactive` | ✅ can drive a live agent offline |
| Claude Code (`afr ingest`) | `observed` | ❌ trace only |
| Your own instrumentation | either | depends |

The `interactive` / `observed` split is honest rather than cosmetic. A Claude Code session carries no request payloads, so it *cannot* re-drive an agent — but it can be evaluated, costed, diffed and viewed. Modelling that explicitly beats shipping a cassette that looks replayable and fails confusingly later.

**Claude Code is a free source of real agent traces**, which is how this project got realistic fixtures with no API budget:

```bash
claude -p "review the auth module" --output-format stream-json --verbose > run.jsonl
afr ingest run.jsonl
```

You get real tool sequences, real cache behaviour and real token usage. Its self-reported cost is kept as a label rather than used as *the* cost — it's subscription-billed and priced differently from public API rates, and quietly mixing the two would make every cost comparison meaningless.

---

## Assertions

| Assertion | Checks |
|---|---|
| `tool_budget` | how many tools were called — the single most useful agent assertion |
| `tool_sequence` | an ordered *subsequence*, so an extra lookup doesn't fail the build |
| `tool_used` / `tool_not_used` | a specific tool was (or wasn't) reached for |
| `no_tool_errors` | no tool returned an error |
| `contains` / `not_contains` / `matches` | output content (`scope: final \| all \| tools`) |
| `json_output` | the answer parses as JSON, with required keys |
| `no_errors` / `no_refusal` / `not_truncated` | run health |
| `max_turns` | model-call count |
| `cost_budget` / `token_budget` / `latency` | resource ceilings |
| `model_is` | pins the model — catches an accidental downgrade in a config change |

Any assertion takes `warn_only: true` to report without failing.

---

## Development

```bash
git clone https://github.com/bygokul/agent-flight-recorder && cd agent-flight-recorder
uv sync
uv run pytest -q
uv run ruff check .
uv run mypy               # strict
```

CI runs the suite on Python 3.11/3.12/3.13 plus macOS, then does three things worth calling out:

- **Dogfoods the gate** — the project runs its own eval suite against its own committed cassettes.
- **Proves the offline claim** — replays a cassette with `api.anthropic.com` blackholed in `/etc/hosts`. If any call escaped to the network, the job fails.
- **Installs the built wheel** and checks the injected `sitecustomize.py` actually shipped inside it — easy to leave out of a wheel, impossible to notice locally.

No job has a `secrets:` block, so a test that reached a provider would fail rather than quietly cost money.

---

## Limitations

- **Recording buffers streamed responses.** SSE is reassembled into a single message so downstream code can't tell a stream from a plain call — but that means recording removes streaming's latency benefit. Replay is unaffected.
- **Only HTTP-based providers.** An SDK using gRPC or a non-httpx client isn't intercepted; `afr version` tells you what can be.
- **Tool *execution* isn't replayed.** Cassettes replay the model's side. If your tools hit a real database, replay still hits that database — mock it as you would in any test.
- **`observed` cassettes can't drive an agent** (see above).
- **LLM-as-judge is not implemented.** Deliberately: the deterministic base has to work first, because a suite that needs a model to grade it can't run on every pull request. It's on the roadmap as an *optional* layer with cached verdicts.

---

## Why this exists

Project 2 in a series on making AI agents dependable. The first, [cartograph-mcp](https://github.com/bygokul/cartograph-mcp), gives agents a structural map of a codebase so they stop grepping blindly. This one asks the next question: once an agent is doing real work, how do you know when it gets worse?

## License

MIT
