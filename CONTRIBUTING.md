# Contributing to Evalon

Thanks for contributing. For substantial changes, open an issue first so the
problem and intended scope can be agreed before implementation begins.

## Development setup

Evalon requires Python 3.11 or later and uses uv.

```bash
git clone https://github.com/sidmanale643/evalon.git
cd evalon
uv sync --group dev
```

Before opening a pull request, run:

```bash
uv run python -m compileall -q evalon
uv build
```

## Pull requests

- Keep each pull request focused on one change.
- Add or update user documentation when behavior changes.
- Do not include credentials, local trace databases, build output, or generated
  dependency directories.
- Explain what you verified in the pull request description.

## Reporting bugs

Use the bug-report template and include a minimal reproduction, the Evalon and
Python versions, and the command or code that failed. Remove secrets and
private trace data before submitting an issue.
