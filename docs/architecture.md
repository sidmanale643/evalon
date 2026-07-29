# Evalon architecture

Evalon is a local-first observability and evaluation library for Python agent
applications. The public API is exposed from `evalon/__init__.py`; it creates
and manages a process-local `EvalonClient`.

## Trace model

The local SQLite store uses this hierarchy:

```text
Session
  Trace
    Span
      Event
      Metric
```

- A session groups traces from one agent lifecycle.
- A trace represents one observed agent run or explicit trace context.
- A span represents a nested LLM, tool, or custom operation.
- Events retain chronological detail, while metrics retain aggregate numeric
  values such as latency, tokens, calls, errors, and cost.

`contextvars` keeps active traces and sessions isolated across concurrent async
work, so callers do not need to pass trace handles through their application.

## Modules

| Path | Responsibility |
| --- | --- |
| `evalon/client.py` | Client lifecycle, trace/session contexts, and query facade |
| `evalon/trace.py` | Trace, span, event, metric, and session data models |
| `evalon/storage.py` | SQLite persistence and JSONL compatibility storage |
| `evalon/providers.py` | OpenAI, Anthropic, and OpenRouter instrumentation wrappers |
| `evalon/tools.py` | Sync and async tool instrumentation |
| `evalon/evals/` | Dataset-backed evaluation models, checks, and runners |
| `evalon/tui/` | Local terminal trace inspector |

## Storage and privacy

`evalon.init()` writes to `~/.evalon/evalon-runs.sqlite` unless given an
explicit output path or `EVALON_DB`. SQLite is the default storage format;
`.jsonl` outputs are retained for compatibility. Trace inputs and outputs may
contain sensitive application data, so do not commit local databases or paste
private traces into public issues.
