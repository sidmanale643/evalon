"""Argparse construction for Evalon CLI workflows."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from evalon.common.paths import default_db_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalon",
        description="Local Evalon evaluation workflows. Run `evalon --help` for the trace viewer.",
    )
    parser.add_argument(
        "--database",
        default=str(default_db_path()),
        metavar="PATH",
        help=(
            "SQLite database path. Default: the single system DB at "
            "EVALON_DB or ~/.evalon/evalon-runs.sqlite. Prefer the default "
            "and scope with suite/project names instead of per-repo files."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("dataset", help="create and version datasets")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)

    generation = commands.add_parser(
        "generate", help="validate local agent-aware test-generation drafts"
    )
    generation_commands = generation.add_subparsers(
        dest="generate_command", required=True
    )
    generation_validate = generation_commands.add_parser(
        "validate", help="validate a draft directory without publishing or running"
    )
    generation_validate.add_argument("path", type=Path)
    generation_validate.add_argument("--json", action="store_true")

    create = dataset_commands.add_parser("create", help="create an empty dataset")
    create.add_argument("name")
    create.add_argument("--description")
    create.add_argument("--metadata", default="{}", metavar="JSON")

    listing = dataset_commands.add_parser("list", help="list datasets")
    listing.add_argument("--all", action="store_true", help="include archived datasets")
    listing.add_argument("--json", action="store_true", help="print JSON")

    show = dataset_commands.add_parser("show", help="show a dataset version")
    show.add_argument("dataset")
    show.add_argument("--version", type=int)
    show.add_argument("--json", action="store_true", help="print JSON")

    validate = dataset_commands.add_parser(
        "validate", help="validate a stored dataset version"
    )
    validate.add_argument("dataset")
    validate.add_argument("--version", type=int)

    add = dataset_commands.add_parser(
        "add", help="add one case as a new dataset version"
    )
    add.add_argument("dataset")
    add.add_argument("--case-id", required=True)
    add.add_argument("--input", metavar="JSON")
    add.add_argument("--expected", metavar="JSON")
    add.add_argument("--reference", metavar="JSON")
    add.add_argument("--tags", default="[]", metavar="JSON")
    add.add_argument("--notes")
    add.add_argument("--metadata", default="{}", metavar="JSON")
    add.add_argument("--from-trace", metavar="TRACE_ID")
    add.add_argument("--use-trace-output-as-expected", action="store_true")
    add.add_argument("--use-trace-output-as-reference", action="store_true")
    add.add_argument("--source-project")
    add.add_argument("--change-note")

    edit = dataset_commands.add_parser("edit", help="edit a case in a new version")
    edit.add_argument("dataset")
    edit.add_argument("case_id")
    edit.add_argument("--input", metavar="JSON")
    edit.add_argument("--expected", metavar="JSON")
    edit.add_argument("--reference", metavar="JSON")
    edit.add_argument("--tags", metavar="JSON")
    edit.add_argument("--notes")
    edit.add_argument("--metadata", metavar="JSON")

    archive_case = dataset_commands.add_parser(
        "archive-case", help="remove a case in a new version"
    )
    archive_case.add_argument("dataset")
    archive_case.add_argument("case_id")
    archive = dataset_commands.add_parser("archive", help="archive a dataset")
    archive.add_argument("dataset")

    importing = dataset_commands.add_parser(
        "import",
        help="import JSONL or YAML cases (dataset name optional when the file names it)",
    )
    importing.add_argument(
        "dataset_or_path",
        help="dataset id/name, or a cases file path when creating from the file alone",
    )
    importing.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="cases file path when the first argument is a dataset id/name",
    )
    importing.add_argument(
        "--name",
        help="dataset name when importing a file without an existing dataset",
    )
    importing.add_argument("--change-note")

    exporting = dataset_commands.add_parser(
        "export", help="export a dataset version as JSONL or YAML"
    )
    exporting.add_argument("dataset")
    exporting.add_argument("path", type=Path)
    exporting.add_argument("--version", type=int)

    diff = dataset_commands.add_parser("diff", help="compare two dataset versions")
    diff.add_argument("dataset")
    diff.add_argument("--from-version", type=int, required=True)
    diff.add_argument("--to-version", type=int, required=True)

    set_checks = dataset_commands.add_parser(
        "set-checks",
        help="publish dataset-level deterministic check defaults from JSON",
    )
    set_checks.add_argument("dataset")
    set_checks.add_argument("--checks", required=True, metavar="JSON_LIST")
    set_checks.add_argument("--change-note")

    set_row_checks = dataset_commands.add_parser(
        "set-row-checks",
        help="publish per-row static check overrides from JSON",
    )
    set_row_checks.add_argument("dataset")
    set_row_checks.add_argument("case_id")
    set_row_checks.add_argument("--checks", required=True, metavar="JSON_OBJECT")

    judge = commands.add_parser("judge", help="judge configuration and execution")
    judge_commands = judge.add_subparsers(dest="judge_command", required=True)
    judge_create = judge_commands.add_parser("create", help="create a reusable judge")
    judge_create.add_argument("name")
    judge_create.add_argument(
        "--provider", required=True, choices=("openai", "openrouter", "anthropic")
    )
    judge_create.add_argument("--model", required=True)
    _add_judge_definition_arguments(judge_create, rubric_required=True)

    judge_update = judge_commands.add_parser(
        "update", help="create a new immutable version of a judge"
    )
    judge_update.add_argument("judge")
    judge_update.add_argument("--name")
    judge_update.add_argument(
        "--provider", choices=("openai", "openrouter", "anthropic")
    )
    judge_update.add_argument("--model")
    _add_judge_definition_arguments(judge_update, rubric_required=True)

    judge_list = judge_commands.add_parser("list", help="list persisted judges")
    judge_list.add_argument("--json", action="store_true")
    judge_catalog = judge_commands.add_parser(
        "catalog", help="list predefined static and LLM catalog entries"
    )
    judge_catalog.add_argument("--json", action="store_true")
    judge_catalog.add_argument(
        "--type",
        choices=("static", "llm_judge"),
        dest="catalog_type",
    )
    judge_show = judge_commands.add_parser("show", help="show one judge")
    judge_show.add_argument("judge")
    judge_validate = judge_commands.add_parser("validate", help="validate one judge")
    judge_validate.add_argument("judge")
    judge_test = judge_commands.add_parser("test", help="judge supplied sample values")
    judge_test.add_argument("judge")
    judge_test.add_argument("--input", required=True, metavar="JSON")
    judge_test.add_argument("--output", required=True, metavar="JSON")
    judge_test.add_argument("--expected", metavar="JSON")
    judge_run = judge_commands.add_parser("run", help="judge an observed trace")
    judge_run.add_argument("judge")
    judge_run.add_argument("--trace", required=True, metavar="TRACE_ID")
    judge_run.add_argument("--force", action="store_true")
    judge_attach = judge_commands.add_parser("attach", help="attach a judge to a suite")
    judge_attach.add_argument("judge")
    judge_attach.add_argument("--suite", required=True)
    judge_role = judge_attach.add_mutually_exclusive_group()
    judge_role.add_argument(
        "--required", dest="role", action="store_const", const="required"
    )
    judge_role.add_argument(
        "--advisory", dest="role", action="store_const", const="advisory"
    )
    judge_attach.set_defaults(role="required")
    judge_detach = judge_commands.add_parser(
        "detach", help="detach a judge from a suite"
    )
    judge_detach.add_argument("judge")
    judge_detach.add_argument("--suite", required=True)

    evaluation = commands.add_parser("eval", help="run and inspect evaluations")
    eval_commands = evaluation.add_subparsers(dest="eval_command", required=True)
    eval_run = eval_commands.add_parser("run", help="start a suite run")
    eval_run.add_argument("suite")
    eval_run.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="case concurrency (default: suite run.concurrency or 1)",
    )
    eval_run.add_argument("--case", action="append", default=[])
    eval_run.add_argument("--tag", action="append", default=[])
    eval_run.add_argument(
        "--evaluator-type",
        action="append",
        choices=("static", "python", "llm_judge"),
        default=[],
    )
    eval_run.add_argument("--static-only", action="store_true")
    eval_run.add_argument("--name")
    eval_run.add_argument("--baseline")
    eval_run.add_argument("--background", action="store_true")
    eval_run.add_argument("--json", action="store_true")
    eval_run.add_argument("--min-pass-rate", type=float)
    eval_run.add_argument("--max-regression", type=float)
    eval_run.add_argument("--max-cost", type=float)
    eval_run.add_argument("--max-latency-ms", type=float)
    eval_run.add_argument(
        "--timeout-seconds",
        type=float,
        dest="candidate_timeout_seconds",
        help="per-case candidate timeout in seconds",
    )

    eval_list = eval_commands.add_parser("list", help="list stored runs")
    eval_list.add_argument("--project")
    eval_list.add_argument("--suite")
    eval_list.add_argument("--dataset")
    eval_list.add_argument("--status")
    eval_list.add_argument("--limit", type=int, default=100)
    eval_list.add_argument("--json", action="store_true")
    eval_show = eval_commands.add_parser(
        "show", help="show a stored run; optionally wait and assert thresholds"
    )
    eval_show.add_argument("run_id")
    eval_show.add_argument("--json", action="store_true")
    eval_show.add_argument(
        "--wait",
        action="store_true",
        help="poll until the run reaches a terminal status",
    )
    eval_show.add_argument(
        "--wait-interval",
        type=float,
        default=1.0,
        help="seconds between polls when --wait is set (default 1)",
    )
    eval_show.add_argument(
        "--wait-timeout",
        type=float,
        default=3600.0,
        help="max seconds to wait (default 3600)",
    )
    eval_show.add_argument("--min-pass-rate", type=float)
    eval_show.add_argument("--max-regression", type=float)
    eval_show.add_argument("--max-cost", type=float)
    eval_show.add_argument("--max-latency-ms", type=float)
    eval_show.add_argument(
        "--baseline",
        help="baseline run id for --max-regression checks",
    )
    eval_rerun = eval_commands.add_parser("rerun", help="rerun failed or errored cases")
    eval_rerun.add_argument("run_id")
    eval_rerun.add_argument("--concurrency", type=int, default=1)
    eval_rerun.add_argument("--json", action="store_true")
    eval_watch = eval_commands.add_parser("watch", help="evaluate completed traces")
    eval_watch.add_argument("suite")
    eval_watch.add_argument("--project", required=True)
    eval_watch.add_argument("--sample-percent", type=float, default=100.0)
    eval_watch.add_argument("--interval", type=float, default=2.0)
    eval_watch.add_argument("--once", action="store_true")
    baseline = eval_commands.add_parser(
        "baseline", help="mark a completed run baseline"
    )
    baseline.add_argument("run_id")
    eval_commands.add_parser("validate", help="validate evaluation storage")
    compare = eval_commands.add_parser("compare", help="compare two stored runs")
    compare.add_argument("baseline_run_id")
    compare.add_argument("candidate_run_id")
    compare.add_argument("--json", action="store_true")
    compare.add_argument("--regressions-only", action="store_true")
    export = eval_commands.add_parser("export", help="export a stored run")
    export.add_argument("run_id")
    export.add_argument(
        "--format", choices=("json", "markdown", "csv", "junit"), required=True
    )
    export.add_argument("--output", type=Path)

    suite = commands.add_parser("suite", help="create and inspect evaluation suites")
    suite_commands = suite.add_subparsers(dest="suite_command", required=True)
    suite_apply = suite_commands.add_parser(
        "apply",
        help="publish an immutable suite version from a YAML/JSON file",
    )
    suite_apply.add_argument("path", type=Path)
    suite_apply.add_argument(
        "--dataset",
        help="override dataset id or name from the suite file",
    )
    suite_apply.add_argument("--json", action="store_true")
    suite_create = suite_commands.add_parser(
        "create",
        help="create a suite without a YAML file",
    )
    suite_create.add_argument("name")
    suite_create.add_argument("--project", required=True)
    suite_create.add_argument("--dataset", required=True, help="dataset id or name")
    suite_create.add_argument("--target", required=True, help="module:callable")
    suite_create.add_argument("--version", default="1")
    suite_create.add_argument("--description")
    suite_create.add_argument(
        "--catalog",
        action="append",
        default=[],
        help="catalog evaluator id (repeatable)",
    )
    suite_create.add_argument("--json", action="store_true")
    suite_add = suite_commands.add_parser(
        "add-evaluator",
        help="publish a new suite version with an added catalog evaluator",
    )
    suite_add.add_argument("suite", help="suite id or name (latest version)")
    suite_add.add_argument(
        "--catalog",
        required=True,
        help="catalog id, e.g. static.exact_match or llm.correctness",
    )
    suite_add.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="catalog parameter (repeatable)",
    )
    suite_add.add_argument("--param-json", metavar="JSON", help="JSON object of params")
    suite_add.add_argument("--name", help="override evaluator name")
    suite_add.add_argument(
        "--role",
        choices=("required", "advisory"),
        default="required",
    )
    suite_add.add_argument(
        "--provider",
        help="LLM catalog provider (openai|openrouter|anthropic)",
    )
    suite_add.add_argument("--model", help="LLM catalog model id")
    suite_add.add_argument("--json", action="store_true")
    suite_list = suite_commands.add_parser("list", help="list evaluation suites")
    suite_list.add_argument("--project")
    suite_list.add_argument("--all", action="store_true", help="include archived")
    suite_list.add_argument(
        "--latest",
        action="store_true",
        help="show only the latest version per project/name",
    )
    suite_list.add_argument("--json", action="store_true")
    suite_show = suite_commands.add_parser("show", help="show one evaluation suite")
    suite_show.add_argument("suite")
    suite_show.add_argument("--json", action="store_true")
    suite_export = suite_commands.add_parser(
        "export", help="export a suite as YAML or JSON"
    )
    suite_export.add_argument("suite")
    suite_export.add_argument("path", type=Path)
    suite_export.add_argument(
        "--dataset-as",
        choices=("name", "id"),
        default="name",
        help="write dataset as name (default) or id",
    )

    trace = commands.add_parser("trace", help="inspect and promote observed traces")
    trace_commands = trace.add_subparsers(dest="trace_command", required=True)
    trace_list = trace_commands.add_parser("list", help="list stored traces")
    trace_list.add_argument("--project")
    trace_list.add_argument("--status")
    trace_list.add_argument("--limit", type=int, default=50)
    trace_list.add_argument("--json", action="store_true")
    trace_show = trace_commands.add_parser("show", help="show one trace")
    trace_show.add_argument("trace_id")
    trace_show.add_argument("--json", action="store_true")
    trace_cluster = trace_commands.add_parser(
        "cluster",
        help="group semantically similar traces with a small local embedding model",
    )
    trace_cluster.add_argument("--project", required=True)
    trace_cluster.add_argument(
        "--status",
        default="error",
        help="trace status to cluster (default: error)",
    )
    trace_cluster.add_argument(
        "--all-statuses",
        action="store_true",
        help="cluster all trace statuses in the project",
    )
    trace_cluster.add_argument("--limit", type=int, default=500)
    trace_cluster.add_argument(
        "--similarity",
        type=float,
        default=0.78,
        help="minimum cosine similarity for a connection (default: 0.78)",
    )
    trace_cluster.add_argument(
        "--neighbors",
        type=int,
        default=5,
        help="mutual nearest neighbors considered per trace (default: 5)",
    )
    trace_cluster.add_argument(
        "--min-cluster-size",
        type=int,
        default=2,
    )
    trace_cluster.add_argument(
        "--model",
        default="BAAI/bge-small-en-v1.5",
        help="fastembed model identifier",
    )
    trace_cluster.add_argument("--json", action="store_true")
    trace_capture = trace_commands.add_parser(
        "capture",
        help="promote a finished trace into a dataset case (new dataset version)",
    )
    trace_capture.add_argument("trace_id")
    trace_capture.add_argument("--dataset", required=True, help="dataset id or name")
    trace_capture.add_argument("--case-id", required=True)
    trace_capture.add_argument("--expected", metavar="JSON")
    trace_capture.add_argument("--tags", default="[]", metavar="JSON")
    trace_capture.add_argument("--notes")
    trace_capture.add_argument("--metadata", default="{}", metavar="JSON")
    trace_capture.add_argument(
        "--use-trace-output-as-expected",
        action="store_true",
    )
    trace_capture.add_argument(
        "--use-trace-output-as-reference",
        action="store_true",
    )
    trace_capture.add_argument("--change-note")

    run = commands.add_parser(
        "run",
        help="run a suite by id/name or apply a suite file and run it",
    )
    run.add_argument(
        "suite",
        help="suite id, suite name, or path to suite YAML/JSON",
    )
    run.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="case concurrency (default: suite run.concurrency or 1)",
    )
    run.add_argument("--case", action="append", default=[])
    run.add_argument("--tag", action="append", default=[])
    run.add_argument(
        "--evaluator-type",
        action="append",
        choices=("static", "python", "llm_judge"),
        default=[],
    )
    run.add_argument("--static-only", action="store_true")
    run.add_argument("--name")
    run.add_argument("--baseline")
    run.add_argument("--background", action="store_true")
    run.add_argument("--json", action="store_true")
    run.add_argument("--min-pass-rate", type=float)
    run.add_argument("--max-regression", type=float)
    run.add_argument("--max-cost", type=float)
    run.add_argument("--max-latency-ms", type=float)
    run.add_argument(
        "--timeout-seconds",
        type=float,
        dest="candidate_timeout_seconds",
        help="per-case candidate timeout in seconds",
    )
    run.add_argument(
        "--dataset",
        help="override dataset id/name when suite argument is a file",
    )
    run.add_argument(
        "--apply-only",
        action="store_true",
        help="apply a suite file without running cases",
    )
    return parser


def _add_judge_definition_arguments(
    parser: argparse.ArgumentParser, *, rubric_required: bool
) -> None:
    """Add rubric and runtime configuration shared by judge create and update."""
    updating = parser.prog.endswith(" judge update")
    default: Any = argparse.SUPPRESS if updating else None
    rubric = parser.add_mutually_exclusive_group(required=rubric_required)
    rubric.add_argument("--rubric", default=default)
    rubric.add_argument("--rubric-file", type=Path, default=default)
    parser.add_argument("--base-url", default=default)
    parser.add_argument(
        "--temperature", type=float, default=(argparse.SUPPRESS if updating else 0.0)
    )
    parser.add_argument("--timeout-seconds", type=float, default=default)
    parser.add_argument(
        "--max-retries", type=int, default=(argparse.SUPPRESS if updating else 2)
    )
    parser.add_argument(
        "--retry-delay-seconds",
        type=float,
        default=(argparse.SUPPRESS if updating else 0.25),
    )
    parser.add_argument(
        "--included-context-fields",
        metavar="JSON",
        default=default,
        help="JSON list of context fields passed to the judge",
    )
