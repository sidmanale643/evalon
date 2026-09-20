"""Shared CLI helpers and exit codes."""

from __future__ import annotations

import argparse
import json
import sys
from enum import IntEnum
from pathlib import Path
from typing import Any


class ExitCode(IntEnum):
    OK = 0
    CONFIGURATION = 2
    EXECUTION = 3
    EVALUATION = 4
    THRESHOLD = 5
    STORAGE = 6


COMMANDS = {"dataset", "generate", "judge", "eval", "suite", "run", "trace"}


def _resolve_dataset(store: Any, identifier: str) -> Any:
    dataset = store.get_dataset(identifier)
    if dataset is not None:
        return dataset
    for candidate in store.list_datasets(include_archived=True):
        if candidate.name == identifier:
            return candidate
    raise ValueError(f"Dataset {identifier!r} does not exist")


def _resolve_suite(store: Any, identifier: str) -> Any:
    suite = store.get_suite(identifier)
    if suite is not None:
        return suite
    # project/name:version or name:version
    if ":" in identifier and not identifier.startswith("suite_"):
        name_part, version = identifier.rsplit(":", 1)
        project = None
        name = name_part
        if "/" in name_part:
            project, name = name_part.split("/", 1)
        matches = [
            item
            for item in store.list_suites(project=project, include_archived=True)
            if item.name == name and item.version == version
        ]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(f"Evaluation suite {identifier!r} does not exist")
        raise ValueError(f"Suite {identifier!r} is ambiguous; use its ID")
    matches = [
        item
        for item in store.list_suites(include_archived=True)
        if item.name == identifier
    ]
    if not matches:
        raise ValueError(f"Evaluation suite {identifier!r} does not exist")
    if len(matches) == 1:
        return matches[0]
    # Prefer the latest version when only the name is given.
    from evalon.storage.eval_store import _version_sort_key

    return max(matches, key=lambda item: _version_sort_key(item.version))


def _resolve_judge(store: Any, identifier: str) -> Any:
    direct = store.get_judge_definition(identifier)
    if direct is not None:
        return direct
    matches = [
        item
        for item in store.list_judge_definitions(include_archived=True)
        if identifier in {item.id, item.name}
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"Judge {identifier!r} does not exist")
    raise ValueError(f"Judge name {identifier!r} is ambiguous; use its ID")


def _judge_rubric(args: argparse.Namespace) -> str | None:
    rubric = getattr(args, "rubric", None)
    rubric_file = getattr(args, "rubric_file", None)
    if rubric_file is not None:
        return Path(rubric_file).read_text(encoding="utf-8")
    return rubric


def _judge_context_fields(args: argparse.Namespace) -> list[str] | None:
    raw = getattr(args, "included_context_fields", None)
    if raw is None:
        return None
    return _array(raw)


def _judge_to_dict(definition: Any) -> dict[str, Any]:
    return definition.to_dict()


def _judge_evaluator_definition(definition: Any) -> Any:
    from evalon.evals import judge_definition_to_evaluator

    return judge_definition_to_evaluator(definition)


def _judge_result_payload(result: Any) -> dict[str, Any]:
    return {
        "id": result.id,
        "passed": result.passed,
        "label": result.label,
        "reason": result.reason,
        "evidence": result.evidence,
        "evaluator_error": result.evaluator_error,
        "judge_trace_id": result.judge_trace_id,
        "judge_definition_id": result.judge_definition_id,
        "duration_ms": result.duration_ms,
        "cost_usd": result.cost_usd,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }


def _print_run_summary(run: Any) -> None:
    passed = sum(case.status.value == "passed" for case in run.case_runs)
    print(
        f"{run.id}\t{run.status.value}\t"
        f"cases={len(run.case_runs)}\tpassed={passed}\t"
        f"score={run.aggregate_score}\t"
        f"candidate_cost=${run.candidate_cost_usd:.6f}\t"
        f"judge_cost=${run.judge_cost_usd:.6f}"
    )
    for case in run.case_runs:
        print(
            f"{case.case_id}\t{case.status.value}\t"
            f"trace={case.candidate_trace_id or ''}"
        )
        for result in case.results:
            print(
                f"  {result.evaluator_name}\t{result.status.value}\t"
                f"score={result.score}\tjudge_trace={result.judge_trace_id or ''}"
            )


def _apply_suite_threshold_defaults(args: argparse.Namespace, suite: Any) -> None:
    """Fill missing CLI threshold flags from suite.metadata.run defaults."""
    from evalon.evals.suites.config import extract_run_options

    defaults = extract_run_options(
        suite.metadata if isinstance(getattr(suite, "metadata", None), dict) else {}
    )
    if args.min_pass_rate is None and "min_pass_rate" in defaults:
        args.min_pass_rate = float(defaults["min_pass_rate"])
    if args.max_cost is None and "max_cost" in defaults:
        args.max_cost = float(defaults["max_cost"])
    if args.max_latency_ms is None and "max_latency_ms" in defaults:
        args.max_latency_ms = float(defaults["max_latency_ms"])
    if args.max_regression is None and "max_regression" in defaults:
        args.max_regression = float(defaults["max_regression"])
    timeout = getattr(args, "candidate_timeout_seconds", None)
    if timeout is None and "candidate_timeout_seconds" in defaults:
        args.candidate_timeout_seconds = float(defaults["candidate_timeout_seconds"])


def _finalize_run_exit(run: Any, args: argparse.Namespace) -> ExitCode:
    from evalon.evals import EvaluationStatus

    threshold_error = _threshold_failure(run, args)
    if threshold_error:
        _error(threshold_error)
        return ExitCode.THRESHOLD
    if run.status in {
        EvaluationStatus.EXECUTION_ERROR,
        EvaluationStatus.EVALUATOR_ERROR,
    }:
        return ExitCode.EXECUTION
    if run.status is EvaluationStatus.FAILED:
        return ExitCode.EVALUATION
    if run.status is EvaluationStatus.CANCELLED:
        return ExitCode.EXECUTION
    return ExitCode.OK


def _wait_for_run(
    store: Any,
    run_id: str,
    *,
    interval: float,
    timeout: float,
) -> Any:
    import time

    from evalon.evals import EvaluationStatus

    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        run = store.get_run(run_id)
        if run is None:
            raise ValueError(f"Eval run {run_id!r} does not exist")
        if run.status in {
            EvaluationStatus.PASSED,
            EvaluationStatus.FAILED,
            EvaluationStatus.EXECUTION_ERROR,
            EvaluationStatus.EVALUATOR_ERROR,
            EvaluationStatus.CANCELLED,
        } or (hasattr(run.status, "terminal") and run.status.terminal):
            return run
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for run {run_id!r} after {timeout}s "
                f"(status={run.status.value})"
            )
        time.sleep(max(0.05, interval))


def _threshold_failure(run: Any, args: argparse.Namespace) -> str | None:
    terminal = [case for case in run.case_runs if case.status.terminal]
    pass_rate = (
        sum(case.status.value == "passed" for case in terminal) / len(terminal)
        if terminal
        else 0.0
    )
    min_pass_rate = getattr(args, "min_pass_rate", None)
    if min_pass_rate is not None and pass_rate < min_pass_rate:
        return f"pass rate {pass_rate:.2%} is below minimum {min_pass_rate:.2%}"
    max_regression = getattr(args, "max_regression", None)
    baseline_id = getattr(args, "baseline", None) or run.baseline_run_id
    if max_regression is not None:
        if not baseline_id:
            return "--max-regression requires a baseline run id"
        from evalon.evals import EvalStore
        from evalon.evals.comparison import compare_runs

        baseline = EvalStore(args.database).get_run(baseline_id)
        if baseline is None:
            return f"baseline run {baseline_id!r} does not exist"
        regression = -compare_runs(baseline, run).pass_rate_delta
        if regression > max_regression:
            return f"pass-rate regression {regression:.2%} exceeds {max_regression:.2%}"
    total_cost = run.candidate_cost_usd + run.judge_cost_usd
    max_cost = getattr(args, "max_cost", None)
    if max_cost is not None and total_cost > max_cost:
        return f"total cost ${total_cost:.6f} exceeds ${max_cost:.6f}"
    latencies = [float(case.metrics.get("latency_ms", 0)) for case in run.case_runs]
    maximum_latency = max(latencies, default=0.0)
    max_latency_ms = getattr(args, "max_latency_ms", None)
    if max_latency_ms is not None and maximum_latency > max_latency_ms:
        return f"maximum latency {maximum_latency:.3f}ms exceeds {max_latency_ms:.3f}ms"
    return None


def _value(value: str) -> Any:
    return json.loads(value)


def _object(value: str) -> dict[str, Any]:
    parsed = _value(value)
    if not isinstance(parsed, dict):
        raise TypeError("Expected a JSON object")
    return parsed


def _array(value: str) -> list[str]:
    parsed = _value(value)
    if not isinstance(parsed, list) or any(
        not isinstance(item, str) for item in parsed
    ):
        raise ValueError("Expected a JSON array of strings")
    return parsed


def _error(message: str) -> None:
    print(f"evalon: {message}", file=sys.stderr)


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
