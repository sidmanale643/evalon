# Evalon

**Local, terminal-first observability and evaluation for Python agents.**

Evalon records agent runs as traces in local SQLite, turns reviewed traces into
versioned dataset cases, and runs deterministic, Python, and rubric-based
evaluations. The terminal UI covers both trace inspection and evaluation
history. There is no hosted service, cloud account, or web dashboard.

## What it records

- Root traces and nested spans
- Function, tool, and provider inputs and outputs
- Events, metrics, token usage, latency, errors, and optional cost estimates
- Sessions that group related traces

Evalon's trace, dataset, evaluator, and run data stays on the machine that
produced it. **Everything shares one system database** at
`~/.evalon/evalon-runs.sqlite`. Scope by project name (suites, traces, TUI
`--project`) — do not create per-repo `runs.sqlite` files.

## Install

Evalon supports Python 3.11+ and uses [UV](https://docs.astral.sh/uv/).

```bash
uv add evalon
```

For a local checkout:

```bash
git clone https://github.com/sidmanale643/evalon.git
cd evalon
uv sync --all-extras --dev
```

## Quick start: evaluate an agent in five minutes

From a local checkout:

```bash
uv sync --all-extras --dev
cd examples/support-agent
export PYTHONPATH="$PWD"

uv run evalon run suite.yaml --concurrency 2
uv run evalon run suite.yaml --static-only --min-pass-rate 1.0
```

That flow:

1. Imports `cases.yaml` as a versioned dataset
2. Creates suite `support-agent/support regression`
3. Calls `agent:run_case` for each case
4. Scores with static evaluators (exact match, JSON path, tool limits, errors)

See [`examples/support-agent/README.md`](examples/support-agent/README.md) for
export, background workers, and CI threshold checks:

```bash
uv run evalon run suite.yaml --background --min-pass-rate 1.0
# then, with the printed run id:
uv run evalon eval show RUN_ID --wait --min-pass-rate 1.0
```

### Wire with a coding agent

If you use Codex, Claude Code, Cursor, or Grok Build, point the agent at the
Evalon skills under [`skills/`](skills/):

| Skill | Purpose |
|-------|---------|
| [`evalon-audit`](skills/evalon-audit/SKILL.md) | Profile the agent and model failure risks (read-only) |
| [`evalon-wire`](skills/evalon-wire/SKILL.md) | Scaffold `evalon-evals/<slug>/` adapter + static smoke suite and run it |

Typical prompt:

```text
Use the evalon-wire skill to wire Evalon into this repo for <agent>.
Create a static-only smoke harness under evalon-evals/<slug>/ and run it.
```

Copy or symlink the skill into your agent’s skills directory if it does not
read this repository’s `skills/` tree by default.

### Optional: record traces while developing

```python
import evalon

evalon.init("support-agent")


@evalon.observe
def answer(question: str) -> str:
    return f"Answering: {question}"


print(answer("Where is my order?"))
```

```bash
uv run python main.py
uv run evalon   # opens the terminal viewer on the same SQLite database
```

## One database

All projects write to the same SQLite file:

```text
~/.evalon/evalon-runs.sqlite
```

```python
evalon.init("support-agent")  # always the system DB unless you override
```

```bash
uv run evalon                              # open the TUI on the system DB
uv run evalon --project support-agent      # filter one project
```

Override only for tests or deliberate isolation:

| Mechanism | Use |
|-----------|-----|
| (default) | `~/.evalon/evalon-runs.sqlite` |
| `EVALON_HOME` | Change the data directory (default `~/.evalon`) |
| `EVALON_DB` | Point at a full SQLite path |
| `--database PATH` / `output=` | Same override for CLI / SDK |

Prefer filtering with suite `project` / `--project` over separate database files.

## Instrument provider calls

Evalon wraps existing OpenAI-compatible and Anthropic clients while preserving
their normal calling interface. Wrapped calls become spans and capture request
details, responses, token usage, latency, and errors.

Install provider SDKs when Evalon should create clients for you:

```bash
uv add "evalon[providers]"
```

```python
import evalon

evalon.init("support-agent")
client = evalon.openai()


@evalon.observe
def answer(question: str) -> str:
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=question,
    )
    return response.output_text
```

You can also wrap an already configured client:

```python
from openai import OpenAI
import evalon

evalon.init("support-agent")
client = evalon.openai(OpenAI(timeout=30))
```

Available wrappers are `evalon.openai()`, `evalon.openrouter()`, and
`evalon.anthropic()`. A provider call outside an active trace creates its own
root trace, so it remains visible.

For optional model cost estimates, install the cost extra:

```bash
uv add "evalon[cost]"
```

## Add explicit traces and tools

Use `trace` when you want to control a boundary, attach metadata, or record
an output yourself. Use `tool` to create a child span for a function.

```python
import evalon

evalon.init("support-agent", environment="development")


@evalon.tool
def lookup_order(order_id: str) -> dict[str, str]:
    return {"order_id": order_id, "status": "delivered"}


def handle(order_id: str) -> dict[str, str]:
    with evalon.trace("handle-order", input={"order_id": order_id}) as run:
        result = lookup_order(order_id)
        run.record_output(result)
        run.record_metric("orders_looked_up", 1)
        return result
```

Evalon also exposes `session`, `span`, `record_event`, `record_metric`, and
`record_output` for more detailed instrumentation.

## Evaluation CLI

`evalon` with no workflow subcommand opens the trace viewer. Dataset, suite,
judge, and eval workflows are available as:

```bash
evalon [--database PATH] dataset|suite|judge|eval|run ...
```

The database is always the system file above unless you pass `--database`.

## Create and version a dataset

Dataset edits always publish a new immutable version. Prefer YAML for review:

```yaml
# cases.yaml
dataset:
  name: support-cases
  description: Support agent regression cases
cases:
  - case_id: refund-policy
    input:
      question: Can I request a refund?
    expected_output:
      answer: Refunds are available within 30 days.
    tags: [refunds, p0]
  - case_id: order-status
    input:
      question: Where is my order?
    expected_output:
      answer: Your order has been delivered.
    tags: [orders]
```

`expected` is accepted as an alias for `expected_output`. A bare list of cases
is also valid.

```bash
# Create dataset from the file header (dataset.name) or path stem
uv run evalon dataset import cases.yaml
# Or import into an existing dataset:
# uv run evalon dataset import support-cases cases.yaml

uv run evalon dataset show support-cases
uv run evalon dataset export support-cases cases.yaml
uv run evalon dataset diff support-cases --from-version 1 --to-version 2
```

Add one case without a file:

```bash
uv run evalon dataset add support-cases \
  --case-id refund-policy \
  --input '{"question":"Can I request a refund?"}' \
  --expected '{"answer":"Refunds are available within 30 days."}'
```

Capture an observed trace (expected is never set silently):

```bash
uv run evalon dataset add support-cases \
  --case-id observed-refund \
  --from-trace TRACE_ID
# optional: --use-trace-output-as-expected | --use-trace-output-as-reference
```

## Define a suite (YAML)

A suite binds a dataset, a Python target (`module:callable`), and evaluators.
The target receives `case.input` and may be sync or async.

```yaml
# suite.yaml
name: support regression
project: support-agent
version: "1"
target: agent:run_case
dataset_file: cases.yaml

evaluators:
  - catalog: static.json_path_equal
    params:
      path: $.answer
      expected: Refunds are available within 30 days.
  - catalog: static.maximum_tool_calls
    params:
      max: 3
  - type: python
    name: no secrets
    configuration:
      callable: evals.judges:no_secret_leak
  # Optional LLM judge (requires provider credentials):
  # - catalog: llm.correctness
  #   params:
  #     provider: openrouter
  #     model: openai/gpt-4.1-mini
```

Apply and run:

```bash
uv run evalon suite apply suite.yaml
uv run evalon suite list
uv run evalon suite export "support regression" suite.exported.yaml
uv run evalon run suite.yaml --concurrency 4 --timeout-seconds 30
# or: uv run evalon run "support regression" --static-only
```

`evalon run path/to/suite.yaml` applies the file (create or update by
`project` + `name` + `version`) then executes. Use `--apply-only` to load
without running. Per-case candidate timeouts can be set with
`candidate_timeout_seconds` in the suite file or `--timeout-seconds` on the CLI.

### Suite from Python

```python
from evalon.evals import (
    EvalStore,
    EvalSuite,
    EvaluatorDefinition,
    EvaluatorType,
    apply_suite_file,
)

store = EvalStore()  # ~/.evalon/evalon-runs.sqlite
applied = apply_suite_file(store, "suite.yaml")
print(applied.suite.id)

# Or construct a suite directly:
suite = store.create_suite(
    EvalSuite(
        name="support regression",
        project="support-agent",
        dataset_id="DATASET_ID",
        target_ref="agent:run_case",
        evaluators=[
            EvaluatorDefinition(
                name="exact answer",
                version="1",
                evaluator_type=EvaluatorType.STATIC,
                configuration={"type": "exact_match"},
            ),
        ],
    )
)
```

Built-in static evaluator types cover exact match, contains, excludes, regular
expressions, JSON Schema, JSON path equality, required or forbidden tools, tool
order and arguments, tool-call count, latency, token and cost limits, and
candidate execution errors. Configuration is validated before any candidate
case starts.

## Add a custom Python evaluator

Custom evaluators are loaded only from an explicit `module:callable`
configuration. They receive the shared `EvaluationContext`. Exceptions become
an `evaluator_error` for that result and do not crash the run.

```python
from evalon.evals import EvaluationContext, evaluator


@evaluator(name="no secret leak", version="1")
def no_secret_leak(context: EvaluationContext) -> dict:
    text = str(context.candidate_output)
    passed = "api_key" not in text
    return {
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "reason": "Candidate output must not expose an API key.",
        "evidence": [],
    }
```

## Select predefined evaluators

Evalon ships a catalog of static heuristics and binary LLM judges. List them:

```bash
uv run evalon judge catalog
```

In the TUI, open **Datasets** or **Judges**, select a dataset, press **c**
(Configure), check the evaluators you want, fill required values (for example
`max` tool calls or an LLM `provider`/`model`), then **Save suite** or
**Save & run**. Selections are bound to a suite (`dataset + target + evaluators`).

From Python:

```python
from evalon.evals import EvalStore, EvalSuite, list_catalog, materialize

# Inspect the catalog
for entry in list_catalog():
    print(entry.id, entry.evaluator_type.value, entry.name)

# Materialize selections into suite-ready definitions
max_tools, _ = materialize("static.maximum_tool_calls", {"max": 3})
correct, judge = materialize(
    "llm.correctness",
    {"provider": "openrouter", "model": "openai/gpt-4.1-mini"},
)

store = EvalStore()
if judge is not None:
    judge = store.create_judge_definition(judge)
suite = store.create_suite(
    EvalSuite(
        name="support checks",
        project="support-agent",
        dataset_id="DATASET_ID",
        target_ref="agent:run_case",
        evaluators=[max_tools, correct],
    )
)
if judge is not None:
    store.bind_judge_to_suite(suite.id, judge.id)
```

Predefined static types include exact match, contains/excludes, regex, JSON
schema and path checks, required/forbidden tools, tool order and arguments,
maximum or exact tool-call counts, latency/token/cost caps, and error-free
execution. The five predefined LLM judges cover user goal completion,
correctness and grounding, instruction following, tool and action quality, and
safety and authorization.

## Create and test an LLM judge

Judges store the provider, model, rubric, temperature, retry policy, and
included context. Prefer declaring them in suite YAML via `catalog: llm.*`,
or create a reusable judge:

```bash
uv run evalon judge create correctness \
  --provider openrouter \
  --model openai/gpt-4.1-mini \
  --rubric "Pass only if the answer is correct, complete, and supported."

uv run evalon judge test JUDGE_ID \
  --input '{"question":"Can I request a refund?"}' \
  --output '{"answer":"Yes, within 30 days."}' \
  --expected '{"answer":"Refunds are available within 30 days."}'

uv run evalon judge attach JUDGE_ID --suite SUITE_ID
```

Every judge call creates its own trace linked to the candidate trace. Judge
latency, tokens, errors, and cost are stored separately from candidate
execution.

List catalog presets:

```bash
uv run evalon judge catalog
```

## Run, monitor, rerun, and compare

```bash
uv run evalon run suite.yaml --concurrency 4
uv run evalon eval run SUITE_ID --concurrency 4
uv run evalon eval list --project support-agent
uv run evalon eval show RUN_ID
uv run evalon eval rerun RUN_ID
uv run evalon eval baseline RUN_ID
uv run evalon eval compare BASELINE_RUN_ID RUN_ID
```

Use `--background` to execute candidates and judges in a worker process. The
command returns the durable run ID and worker PID immediately. Results remain
in SQLite after the CLI exits.

## CI and exports

Foreground runs support minimum pass rate, maximum regression, maximum cost,
and maximum latency thresholds. Progress is written to stderr; use `--json`
for machine-readable stdout.

```bash
uv run evalon run suite.yaml \
  --json \
  --static-only \
  --min-pass-rate 0.95 \
  --max-cost 1.00 \
  --max-latency-ms 5000

# Background worker: thresholds are checked after completion
uv run evalon run suite.yaml --background --min-pass-rate 0.95
uv run evalon eval show RUN_ID --wait --min-pass-rate 0.95

uv run evalon eval export RUN_ID \
  --format junit --output evalon-junit.xml
```

Exports support JSON, Markdown, CSV, and JUnit. Exit codes distinguish
configuration (`2`), execution (`3`), evaluation (`4`), threshold (`5`), and
storage (`6`) failures.

## Privacy and scope

Evalon is local observability and evaluation software:

- Trace and evaluation data share one system SQLite database (`~/.evalon`), or
  an explicitly selected JSONL/SQLite path when you override.
- Observed trace rows are immutable from all dataset and evaluation workflows.
- The TUI uses a separate writable evaluation store for explicit dataset and
  run actions; its observability store remains read-only.
- There is no Supabase integration, cloud synchronization, hosted dashboard,
  annotation marketplace, or prompt playground.
- Static evaluators never make network requests. LLM judges run only when
  selected and confirmed, and their cost is reported separately.
- Set `EVALON_REDACT=0` only if you intentionally want to disable the default
  redaction of common secret-like fields.

## Project layout

```text
evalon/
├── common/      # errors, JSON helpers, system paths (~/.evalon)
├── observe/     # tracing SDK: client, traces, tools, providers
├── storage/     # SQLite/JSONL traces + EvalStore
├── evals/       # datasets, suites, runners, judges, evaluators
├── cli/         # dataset/suite/judge/eval/run workflows
├── tui/         # Textual observability + evaluation UI
├── web/         # local read-only HTTP API
└── clustering/  # optional semantic trace clustering
```

## Development

```bash
uv sync --all-extras --dev
uv run python -m compileall -q evalon
uv run pytest
```

## Browser frontend

The browser frontend reads the same local SQLite database as the terminal UI.
It is intentionally read-only: recording, dataset changes, and evaluation
execution remain CLI operations.

In one terminal, start the local API (defaults to `~/.evalon/evalon-runs.sqlite`):

```bash
uv run python -m evalon.web
```

In a second terminal, start Vite from the repository's `frontend` directory:

```bash
cd /Users/sidmanale/Development/evalon/frontend
npm install
npm run dev
```

Open the URL Vite prints, normally `http://localhost:5173`. The development
server proxies `/api` requests to the local API on port 8000.

Contributions that keep Evalon focused on reliable local observability and
evaluation are welcome. Please include focused verification with every change.
