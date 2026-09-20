"""Command routing for Evalon's terminal viewer and local evaluation workflows."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from evalon.cli.commands import (
    _compare_command,
    _dataset_command,
    _evaluation_command,
    _export_run_command,
    _generation_command,
    _judge_command,
    _run_suite_command,
    _suite_command,
    _trace_command,
)
from evalon.cli.parser import _parser
from evalon.cli.util import COMMANDS, ExitCode, _error
from evalon.common.errors import EvalonStorageError


def main(argv: Sequence[str] | None = None) -> None:
    """Run the web app, viewer, or evaluation CLI without eager UI imports."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] == "--web":
        from evalon.web.launcher import main as web_main

        web_arguments = arguments[1:] if arguments else []
        raise SystemExit(web_main(web_arguments))
    if arguments in (["--help"], ["-h"]):
        _print_top_help()
        return
    if not _is_workflow_invocation(arguments):
        _run_viewer(arguments)
        return
    try:
        code = _run_command(arguments)
    except EvalonStorageError as error:
        _error(str(error))
        code = ExitCode.STORAGE
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        _error(str(error))
        code = ExitCode.CONFIGURATION
    raise SystemExit(int(code))


def _is_workflow_invocation(arguments: list[str]) -> bool:
    if not arguments:
        return False
    if arguments[0] in COMMANDS:
        return True
    # Permit `evalon --database PATH dataset ...` without treating an arbitrary
    # positional database named "dataset" as a workflow command.
    if (
        len(arguments) >= 3
        and arguments[0] == "--database"
        and arguments[2] in COMMANDS
    ):
        return True
    # `evalon suite.yaml` / `evalon path/to/suite.yml` apply+run convenience.
    if len(arguments) == 1 and _looks_like_suite_path(arguments[0]):
        return True
    return (
        len(arguments) >= 3
        and arguments[0] == "--database"
        and _looks_like_suite_path(arguments[2])
    )


def _looks_like_suite_path(value: str) -> bool:
    path = Path(value)
    return path.suffix.lower() in {".yaml", ".yml", ".json"}


def _run_viewer(arguments: list[str]) -> None:
    from evalon.tui.app import main as viewer_main

    original = sys.argv
    try:
        sys.argv = ["evalon", *arguments]
        viewer_main()
    finally:
        sys.argv = original


def _print_top_help() -> None:
    print(
        """usage:
  evalon
  evalon --web [--database PATH]
  evalon [DATABASE] [--project PROJECT] [--refresh SECONDS]
  evalon [--database PATH] dataset COMMAND ...
  evalon [--database PATH] suite COMMAND ...
  evalon generate validate PATH [--json]
  evalon [--database PATH] judge COMMAND ...
  evalon [--database PATH] eval COMMAND ...
  evalon [--database PATH] run SUITE_OR_FILE ...
  evalon [--database PATH] trace COMMAND ...

Local observability and evaluation for Python agents.

workflows:
  dataset   create, inspect, validate, import, export, and diff datasets
  suite     apply suite YAML, version suites, add catalog evaluators
  generate  validate a local, approval-gated test-generation draft
  judge     create, inspect, validate, test, and run rubric judges
  eval      run, monitor, rerun, compare, validate, watch, and export results
  run       apply a suite file (if needed) and execute it
  trace     list and inspect observed traces; promote into dataset cases

examples:
  evalon
  evalon --project support-agent
  evalon --web --database ./isolated.sqlite
  evalon dataset import cases.yaml
  evalon suite apply suite.yaml
  evalon suite add-evaluator SUITE --catalog static.exact_match
  evalon run suite.yaml
  evalon trace list --project support-agent
  evalon eval export RUN_ID --format junit

All data is stored in one system database (~/.evalon/evalon-runs.sqlite).
Filter by --project / suite project; only use --database for deliberate isolation.

Run `evalon dataset --help`, `evalon suite --help`, `evalon generate --help`, `evalon judge --help`,
`evalon eval --help`, `evalon run --help`, or `evalon trace --help`
for command details."""
    )


def _run_command(arguments: list[str]) -> ExitCode:
    # Bare suite path → apply and run.
    if len(arguments) == 1 and _looks_like_suite_path(arguments[0]):
        arguments = ["run", arguments[0]]
    elif (
        len(arguments) >= 3
        and arguments[0] == "--database"
        and _looks_like_suite_path(arguments[2])
    ):
        arguments = [arguments[0], arguments[1], "run", arguments[2], *arguments[3:]]

    parser = _parser()
    args = parser.parse_args(arguments)
    if args.command == "dataset":
        return _dataset_command(args)
    if args.command == "generate":
        return _generation_command(args)
    if args.command == "suite":
        return _suite_command(args)
    if args.command == "run":
        return _run_suite_command(args)
    if args.command == "trace":
        return _trace_command(args)
    if args.command == "judge":
        return _judge_command(args)
    if args.command == "eval" and args.eval_command in {
        "run",
        "list",
        "show",
        "rerun",
        "watch",
        "baseline",
        "validate",
    }:
        return _evaluation_command(args)
    if args.command == "eval" and args.eval_command == "compare":
        return _compare_command(args)
    if args.command == "eval" and args.eval_command == "export":
        return _export_run_command(args)
    raise ValueError(f"Unsupported workflow: {args.command}")
