# Evalon

[![CI](https://github.com/sidmanale643/evalon/actions/workflows/ci.yml/badge.svg)](https://github.com/sidmanale643/evalon/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Evalon adds local tracing, debugging, and evaluation to Python agents. Traces
are stored in SQLite on your machine and can be inspected in the built-in
terminal UI.

## What is in this repository?

```text
evalon/       Python package: tracing, storage, provider wrappers, evals, and TUI
docs/         Architecture and release documentation
.github/      CI, issue forms, dependency updates, and pull-request template
```

Evalon is intentionally local-first. It records trace data to SQLite by
default and does not require a hosted account or service.

## First trace

Create a UV project and install Evalon:

```bash
uv init evalon-quickstart
cd evalon-quickstart
uv add evalon
```

Put this in `main.py`:

```python
import evalon

evalon.init("my-agent")


@evalon.observe
def greet(name: str) -> str:
    return f"Hello, {name}!"


print(greet("Ada"))
```

Run it, then open the trace viewer:

```bash
uv run python main.py
uv run evalon
```

`evalon.init("my-agent")` and the `evalon` command use the same default
database: `~/.evalon/evalon-runs.sqlite`. The `@evalon.observe` decorator
creates a trace, records the function arguments and return value, and records
any exception. It works with both synchronous and asynchronous functions.

To use another database, pass the same path when recording and viewing:

```python
evalon.init("my-agent", output="runs.sqlite")
```

```bash
uv run evalon runs.sqlite
```

You can also set `EVALON_DB` instead of passing a path.

## Provider tracing

Install the optional provider SDKs:

```bash
uv add "evalon[providers]"
```

Create an instrumented client and use it in your agent:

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

The provider wrappers preserve the official SDK interface while recording
requests, responses, token usage, latency, errors, and cost when available.
Supported constructors are:

```python
openai_client = evalon.openai()
async_openai_client = evalon.openai(async_client=True)
anthropic_client = evalon.anthropic()
openrouter_client = evalon.openrouter()
```

When a wrapped provider is called inside `observe` or `trace`, the LLM call is
recorded as a span in that trace. When it is called outside an active trace,
Evalon automatically creates a root trace for the call, so instrumentation
does not silently disappear.

### Wrap an existing client

You do not have to let Evalon construct the SDK client:

```python
from openai import OpenAI
import evalon

evalon.init("support-agent")

sdk_client = OpenAI(timeout=30)
client = evalon.openai(sdk_client)
```

The same pattern works with `evalon.anthropic(existing_client)` and
`evalon.openrouter(existing_client)`. If your application already installs its
provider SDK, the base `evalon` package is enough. The `providers` extra is only
needed when you want Evalon to install the OpenAI and Anthropic SDKs for you.

## Advanced tracing

Use explicit trace and tool APIs when you need control over trace names,
expected values, metadata, or trace boundaries:

```python
import evalon

evalon.init("support-agent")


@evalon.tool
async def lookup_order(order_id: str) -> dict[str, str]:
    return {"order_id": order_id, "status": "delivered"}


async def run_case(question: str) -> str:
    async with evalon.trace(
        "refund-policy-case",
        input=question,
        expected="Explain the refund policy",
        metadata={"suite": "refunds"},
    ):
        result = await agent.run(question)
        evalon.record_output(result)
        return result
```

`evalon.observe` is the default for complete agent runs. Use `evalon.trace`
when the trace boundary or recorded output needs to be managed manually.
Decorated tools automatically become child spans when called within either
kind of trace.

## Query stored traces

`evalon.init` returns the active client, including its local storage:

```python
client = evalon.init("support-agent")

traces = client.storage.query(project="support-agent", status="success")
trace = client.storage.get_trace("trace_abc123")
error_count = client.storage.count(status="error")
```

The browser dashboard remains available when a web view is more convenient:

```bash
uv run evalon-dashboard
```

## Development

Evalon supports Python 3.11 and later and uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sidmanale643/evalon.git
cd evalon
uv sync --group dev
uv run python -m compileall -q evalon
uv build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow,
[docs/architecture.md](docs/architecture.md) for the data model, and
[SECURITY.md](SECURITY.md) to report vulnerabilities privately.

## License

Evalon is released under the [MIT License](LICENSE).
