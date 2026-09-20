"""Persistent, bounded-concurrency evaluation runner and worker entry points."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import os
import subprocess
import sys
import traceback
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

from evalon.common.json import sanitize, utc_now_iso
from evalon.evals.aggregation import (
    aggregate_case_statuses,
    aggregate_evaluation_results,
)
from evalon.evals.case_contract import validate_case_assertions
from evalon.evals.evaluators import (
    evaluate_static,
    validate_evaluator_definition,
)
from evalon.evals.models import (
    DatasetCase,
    EvalCaseRun,
    EvalRun,
    EvaluationContext,
    EvaluationResult,
    EvaluationStatus,
    EvaluatorDefinition,
    EvaluatorType,
)
from evalon.evals.static_checks import resolve_dataset_static_checks
from evalon.observe.client import EvalonClient
from evalon.storage import SqliteStorage
from evalon.storage.eval_store import EvalStore

TargetCallable = Callable[[Any], Any | Awaitable[Any]]
ProgressCallback = Callable[[EvalRun, EvalCaseRun | None], None]


@dataclass(slots=True)
class RunOptions:
    concurrency: int | None = None
    case_ids: set[str] = field(default_factory=set)
    tags: set[str] = field(default_factory=set)
    evaluator_types: set[EvaluatorType] = field(default_factory=set)
    static_only: bool = False
    run_name: str | None = None
    baseline_run_id: str | None = None
    candidate_timeout_seconds: float | None = None
    pythonpath: list[str] = field(default_factory=list)
    working_directory: str | None = None

    def __post_init__(self) -> None:
        if self.concurrency is not None and (
            isinstance(self.concurrency, bool) or self.concurrency < 1
        ):
            raise ValueError("concurrency must be at least 1")
        self.evaluator_types = {
            item if isinstance(item, EvaluatorType) else EvaluatorType(item)
            for item in self.evaluator_types
        }
        if self.candidate_timeout_seconds is not None:
            if (
                isinstance(self.candidate_timeout_seconds, bool)
                or not isinstance(self.candidate_timeout_seconds, int | float)
                or self.candidate_timeout_seconds <= 0
            ):
                raise ValueError("candidate_timeout_seconds must be positive")
            self.candidate_timeout_seconds = float(self.candidate_timeout_seconds)
        if self.pythonpath:
            self.pythonpath = [str(item) for item in self.pythonpath]
        if self.working_directory is not None:
            self.working_directory = str(self.working_directory)


@dataclass(frozen=True, slots=True)
class BackgroundRun:
    run_id: str
    pid: int


def load_callable(reference: str) -> Callable[..., Any]:
    """Load only an explicitly configured ``module:attribute`` callable."""
    if ":" not in reference:
        raise ValueError("Callable references must use module:attribute syntax")
    module_name, attribute_path = reference.split(":", 1)
    if not module_name or not attribute_path:
        raise ValueError("Callable references must use module:attribute syntax")
    value: Any = importlib.import_module(module_name)
    for name in attribute_path.split("."):
        value = getattr(value, name)
    if not callable(value):
        raise TypeError(f"{reference!r} does not resolve to a callable")
    return value


class EvaluationRunner:
    """Execute one suite while streaming durable progress after every result."""

    def __init__(
        self,
        store: EvalStore,
        *,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.store = store
        self.trace_storage = SqliteStorage(store.path)
        self.progress = progress

    def prepare_run(
        self,
        suite_id: str,
        *,
        options: RunOptions | None = None,
    ) -> EvalRun:
        options = options or RunOptions()
        suite = self.store.get_suite(suite_id)
        if suite is None:
            raise ValueError(f"Evaluation suite {suite_id!r} does not exist")
        options = _merge_suite_run_options(suite, options)
        dataset_version = self.store.get_dataset_version(suite.dataset_id)
        if dataset_version is None:
            raise ValueError(f"Dataset {suite.dataset_id!r} has no versions")
        selected_cases = self._selected_cases(dataset_version.cases, options)
        resolved_checks = resolve_dataset_static_checks(
            dataset_version.metadata.get("static_checks")
            if isinstance(dataset_version.metadata, dict)
            else None,
            selected_cases,
        )
        evaluators = self._selected_evaluators(
            [*suite.evaluators, *[item.definition for item in resolved_checks]],
            options,
        )
        selected_ids = {definition.id for definition in evaluators}
        check_bindings = {
            item.definition.id: item.provenance()
            for item in resolved_checks
            if item.definition.id in selected_ids
        }
        for case in selected_cases:
            applicable = [
                definition
                for definition in evaluators
                if definition.id not in check_bindings
                or check_bindings[definition.id]["case_id"] == case.case_id
            ]
            identities = [
                (definition.name, definition.version) for definition in applicable
            ]
            if len(identities) != len(set(identities)):
                raise ValueError(
                    f"Case {case.case_id!r} has multiple evaluators with the same "
                    "name and version"
                )
        self._validate_evaluators(evaluators)
        for case in selected_cases:
            if any(
                definition.evaluator_type is EvaluatorType.STATIC
                and definition.configuration.get("type") == "case_contract"
                and (
                    definition.id not in check_bindings
                    or check_bindings[definition.id]["case_id"] == case.case_id
                )
                for definition in evaluators
            ):
                assertions = (
                    case.metadata.get("assertions")
                    if isinstance(case.metadata, dict)
                    else None
                )
                validate_case_assertions(assertions, case_id=case.case_id)
        if options.baseline_run_id:
            baseline = self.store.get_run(options.baseline_run_id)
            if baseline is None or baseline.suite_id != suite.id:
                raise ValueError(
                    "Baseline must be an existing run for the selected suite"
                )
        working_directory = str(Path(options.working_directory or Path.cwd()).resolve())
        pythonpath = [
            str(Path(item).resolve()) if not Path(item).is_absolute() else str(item)
            for item in options.pythonpath
        ]
        run = EvalRun(
            project=suite.project,
            name=options.run_name,
            dataset_id=suite.dataset_id,
            dataset_version_id=dataset_version.id,
            suite_id=suite.id,
            baseline_run_id=options.baseline_run_id,
            target_configuration={
                "callable": suite.target_ref,
                "working_directory": working_directory,
                "pythonpath": pythonpath,
                "interpreter": sys.executable,
                "command": " ".join(sys.argv),
                "environment_name": os.environ.get("VIRTUAL_ENV")
                or os.environ.get("CONDA_DEFAULT_ENV"),
                "candidate_timeout_seconds": options.candidate_timeout_seconds,
                "concurrency": options.concurrency,
                "evaluator_bindings": check_bindings,
            },
            evaluator_snapshots=evaluators,
            environment={
                "python": sys.version,
                "platform": sys.platform,
            },
            git_commit=_git_commit(),
            case_runs=[
                EvalCaseRun(
                    eval_run_id="pending",
                    case_id=case.case_id,
                    dataset_case_id=case.id,
                    case_input=case.input,
                    expected_output=case.expected_output,
                    case_metadata=case.metadata,
                )
                for case in selected_cases
            ],
        )
        for case_run in run.case_runs:
            case_run.eval_run_id = run.id
        return self.store.create_run(run)

    async def run(
        self,
        suite_id: str,
        *,
        options: RunOptions | None = None,
    ) -> EvalRun:
        options = options or RunOptions()
        run = self.prepare_run(suite_id, options=options)
        stored = (run.target_configuration or {}).get("concurrency")
        concurrency = int(stored if stored is not None else (options.concurrency or 1))
        return await self.resume(run.id, concurrency=concurrency)

    async def resume(self, run_id: str, *, concurrency: int = 1) -> EvalRun:
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f"Evaluation run {run_id!r} does not exist")
        suite = self.store.get_suite(run.suite_id)
        dataset_version = self.store.get_dataset_version(
            run.dataset_id,
            self._version_number(run.dataset_version_id),
        )
        if suite is None or dataset_version is None:
            raise ValueError("Run suite or immutable dataset version is unavailable")
        try:
            target_reference = run.target_configuration.get("callable")
            if not isinstance(target_reference, str) or not target_reference:
                raise ValueError("Run target configuration is missing a callable")
            with _target_environment(run.target_configuration):
                target = load_callable(target_reference)
                self._validate_evaluators(run.evaluator_snapshots, load_python=True)
        except (ImportError, AttributeError, TypeError, ValueError):
            run.status = EvaluationStatus.EVALUATOR_ERROR
            run.ended_at = utc_now_iso()
            self.store.update_run(run)
            raise
        cases = {case.case_id: case for case in dataset_version.cases}
        run.status = EvaluationStatus.RUNNING
        run.started_at = run.started_at or utc_now_iso()
        self.store.update_run(run)
        self._notify(run, None)

        stored = (run.target_configuration or {}).get("concurrency")
        effective = concurrency
        if stored is not None:
            try:
                effective = max(1, int(stored))
            except (TypeError, ValueError):
                effective = max(1, concurrency)
        semaphore = asyncio.Semaphore(max(1, effective))

        async def execute(case_run: EvalCaseRun) -> None:
            async with semaphore:
                if self.store.cancellation_requested(run.id):
                    case_run.status = EvaluationStatus.CANCELLED
                    case_run.ended_at = utc_now_iso()
                    self.store.update_case_run(case_run)
                    return
                case = cases[case_run.case_id]
                await self._execute_case(run, case_run, case, target)

        pending = [
            item
            for item in run.case_runs
            if item.status in {EvaluationStatus.PENDING, EvaluationStatus.RUNNING}
        ]
        await asyncio.gather(*(execute(item) for item in pending))
        refreshed = self.store.get_run(run.id)
        if refreshed is None:
            raise RuntimeError(f"Evaluation run {run.id!r} disappeared")
        refreshed.status = aggregate_case_statuses(
            case.status for case in refreshed.case_runs
        )
        if self.store.cancellation_requested(refreshed.id) and any(
            case.status is EvaluationStatus.CANCELLED for case in refreshed.case_runs
        ):
            refreshed.status = EvaluationStatus.CANCELLED
        scores = [
            case.aggregate_score
            for case in refreshed.case_runs
            if case.aggregate_score is not None
        ]
        refreshed.aggregate_score = fmean(scores) if scores else None
        refreshed.candidate_cost_usd = sum(
            float(case.metrics.get("cost_usd", 0)) for case in refreshed.case_runs
        )
        refreshed.judge_cost_usd = sum(
            result.cost_usd
            for case in refreshed.case_runs
            for result in case.results
            if result.evaluator_type is EvaluatorType.LLM_JUDGE
        )
        refreshed.ended_at = utc_now_iso()
        self.store.update_run(refreshed)
        self._notify(refreshed, None)
        return refreshed

    async def rerun(
        self,
        run_id: str,
        *,
        statuses: Iterable[EvaluationStatus | str] = (
            EvaluationStatus.FAILED,
            EvaluationStatus.EXECUTION_ERROR,
            EvaluationStatus.EVALUATOR_ERROR,
        ),
        concurrency: int = 1,
    ) -> EvalRun:
        original = self.store.get_run(run_id)
        if original is None:
            raise ValueError(f"Evaluation run {run_id!r} does not exist")
        selected = {
            item.case_id
            for item in original.case_runs
            if item.status in {EvaluationStatus(status) for status in statuses}
        }
        if not selected:
            raise ValueError("No cases match the requested rerun statuses")
        return await self.run(
            original.suite_id,
            options=RunOptions(
                concurrency=concurrency,
                case_ids=selected,
                run_name=f"Rerun of {original.id}",
                baseline_run_id=original.id,
            ),
        )

    async def _execute_case(
        self,
        run: EvalRun,
        case_run: EvalCaseRun,
        case: DatasetCase,
        target: TargetCallable,
    ) -> None:
        case_run.status = EvaluationStatus.RUNNING
        case_run.started_at = utc_now_iso()
        self.store.update_case_run(case_run)
        self._notify(run, case_run)
        client = EvalonClient(
            project=run.project,
            output=self.store.path,
            storage=self.trace_storage,
            metadata={
                "eval_run_id": run.id,
                "eval_case_run_id": case_run.id,
                "dataset_id": run.dataset_id,
                "dataset_version_id": run.dataset_version_id,
                "case_id": case.case_id,
                "evaluation_role": "candidate",
            },
        )
        started = perf_counter()
        trace_id: str | None = None
        timeout = _candidate_timeout(run)
        try:
            with client.trace(
                f"eval:{run.id}:{case.case_id}",
                input=case.input,
                expected=case.expected_output,
            ) as trace:
                trace_id = trace.id
                output = await _invoke_target(target, case.input, timeout=timeout)
                trace.record_output(output)
            case_run.candidate_output = sanitize(output)
            case_run.candidate_trace_id = trace_id
            case_run.status = EvaluationStatus.PASSED
        except Exception as exc:  # noqa: BLE001 - target failures are persisted per case
            case_run.candidate_trace_id = trace_id
            error_type = type(exc).__name__
            message = str(exc)
            if isinstance(exc, TimeoutError | asyncio.TimeoutError):
                error_type = "TimeoutError"
                message = (
                    f"Candidate exceeded timeout of {timeout}s"
                    if timeout is not None
                    else message
                )
            case_run.candidate_error = sanitize(
                {
                    "type": error_type,
                    "message": message,
                    "traceback": traceback.format_exception(
                        type(exc), exc, exc.__traceback__
                    ),
                }
            )
            case_run.status = EvaluationStatus.EXECUTION_ERROR

        trace = (
            self.trace_storage.get_trace(case_run.candidate_trace_id)
            if case_run.candidate_trace_id
            else None
        )
        metrics = dict((trace or {}).get("metrics") or {})
        metrics.setdefault("latency_ms", round((perf_counter() - started) * 1000, 3))
        case_run.metrics = metrics
        context = EvaluationContext(
            case_id=case.case_id,
            case_input=case.input,
            candidate_output=case_run.candidate_output,
            expected_output=case.expected_output,
            reference_output=case.reference_output,
            case_metadata=case.metadata,
            candidate_trace=trace,
            spans=list((trace or {}).get("spans") or []),
            tool_calls=_canonical_tool_calls(trace),
            events=list((trace or {}).get("events") or []),
            metrics=metrics,
        )

        existing = {result.evaluator_id: result for result in case_run.results}
        completed: list[EvaluationResult] = []
        bindings = (run.target_configuration or {}).get("evaluator_bindings") or {}
        definitions = [
            definition
            for definition in run.evaluator_snapshots
            if definition.id not in bindings
            or bindings[definition.id].get("case_id") == case.case_id
        ]
        for definition in definitions:
            if (
                case_run.status is EvaluationStatus.EXECUTION_ERROR
                and definition.evaluator_type is not EvaluatorType.STATIC
            ):
                result = EvaluationResult(
                    evaluator_id=definition.id,
                    evaluator_name=definition.name,
                    evaluator_version=definition.version,
                    evaluator_type=definition.evaluator_type,
                    required=definition.required,
                    skipped=True,
                    label="skipped",
                    reason="Candidate execution failed before this evaluator could run",
                    metadata={"candidate_status": case_run.status.value},
                )
            else:
                result = await self._evaluate(definition, context, run, case_run)
            provenance = bindings.get(definition.id)
            if isinstance(provenance, dict):
                result.metadata = sanitize(
                    {
                        **result.metadata,
                        "static_check": provenance,
                    }
                )
            pending = existing.get(definition.id)
            if pending is not None:
                result.id = pending.id
            result.eval_case_run_id = case_run.id
            completed.append(result)
            case_run.results = [
                *completed,
                *[
                    value
                    for key, value in existing.items()
                    if key not in {item.evaluator_id for item in completed}
                ],
            ]
            self.store.update_case_run(case_run)
            self._notify(run, case_run)
        case_run.results = completed
        aggregate = aggregate_evaluation_results(
            completed,
            candidate_status=case_run.status,
        )
        case_run.status = aggregate.status
        case_run.aggregate_score = aggregate.score
        case_run.ended_at = utc_now_iso()
        self.store.update_case_run(case_run)
        self._notify(run, case_run)

    async def _evaluate(
        self,
        definition: EvaluatorDefinition,
        context: EvaluationContext,
        run: EvalRun,
        case_run: EvalCaseRun,
    ) -> EvaluationResult:
        if definition.evaluator_type is EvaluatorType.STATIC:
            return evaluate_static(definition, context)
        if definition.evaluator_type is EvaluatorType.PYTHON:
            from evalon.evals.custom import run_custom_evaluator

            return await run_custom_evaluator(definition, context)
        if definition.evaluator_type is EvaluatorType.LLM_JUDGE:
            from evalon.evals.judges.service import run_judge

            judge_client = EvalonClient(
                project=run.project,
                output=self.store.path,
                storage=self.trace_storage,
                metadata={
                    "eval_run_id": run.id,
                    "eval_case_run_id": case_run.id,
                    "candidate_trace_id": case_run.candidate_trace_id,
                    "evaluation_role": "judge",
                },
            )
            return await run_judge(
                definition,
                context,
                evalon_client=judge_client,
            )
        raise ValueError(f"Unsupported evaluator type: {definition.evaluator_type}")

    @staticmethod
    def _selected_evaluators(
        evaluators: list[EvaluatorDefinition],
        options: RunOptions,
    ) -> list[EvaluatorDefinition]:
        selected = evaluators
        if options.static_only:
            selected = [
                item for item in selected if item.evaluator_type is EvaluatorType.STATIC
            ]
        if options.evaluator_types:
            selected = [
                item
                for item in selected
                if item.evaluator_type in options.evaluator_types
            ]
        if not selected:
            raise ValueError("No evaluators match the run filters")
        return selected

    @staticmethod
    def _selected_cases(
        cases: list[DatasetCase],
        options: RunOptions,
    ) -> list[DatasetCase]:
        selected = [
            case
            for case in cases
            if (not options.case_ids or case.case_id in options.case_ids)
            and (not options.tags or options.tags.intersection(case.tags))
        ]
        if not selected:
            raise ValueError("No dataset cases match the run filters")
        return selected

    @staticmethod
    def _validate_evaluators(
        evaluators: list[EvaluatorDefinition],
        *,
        load_python: bool = False,
    ) -> None:
        for definition in evaluators:
            if definition.evaluator_type is EvaluatorType.STATIC:
                validate_evaluator_definition(definition)
            elif definition.evaluator_type is EvaluatorType.PYTHON:
                reference = definition.configuration.get("callable")
                if not isinstance(reference, str):
                    raise ValueError(
                        f"Python evaluator {definition.name!r} requires callable"
                    )
                if ":" not in reference:
                    raise ValueError(
                        f"Python evaluator {definition.name!r} callable must use "
                        "module:attribute syntax"
                    )
                if load_python:
                    load_callable(reference)
            elif definition.evaluator_type is EvaluatorType.LLM_JUDGE:
                from evalon.evals.judges.service import JudgeConfig

                JudgeConfig.from_definition(definition)

    def _version_number(self, version_id: str) -> int:
        with self.store._connect() as connection:
            row = connection.execute(
                "SELECT version FROM dataset_versions WHERE id = ?",
                (version_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Dataset version {version_id!r} does not exist")
        return int(row["version"])

    def _notify(self, run: EvalRun, case_run: EvalCaseRun | None) -> None:
        if self.progress is not None:
            self.progress(run, case_run)


def start_background_run(
    database: str | Path,
    suite_id: str,
    *,
    options: RunOptions | None = None,
) -> BackgroundRun:
    """Persist a run, spawn its worker, and return both durable run ID and PID."""
    configured = options or RunOptions()
    store = EvalStore(database)
    run = EvaluationRunner(store).prepare_run(suite_id, options=configured)
    stored = (run.target_configuration or {}).get("concurrency")
    concurrency = int(stored if stored is not None else (configured.concurrency or 1))
    process = get_context("spawn").Process(
        target=_worker_resume,
        args=(str(database), run.id, concurrency),
        daemon=False,
    )
    process.start()
    if process.pid is None:
        raise RuntimeError("Evaluation worker did not start")
    return BackgroundRun(run_id=run.id, pid=process.pid)


def _worker_resume(database: str, run_id: str, concurrency: int) -> None:
    asyncio.run(
        EvaluationRunner(EvalStore(database)).resume(
            run_id,
            concurrency=concurrency,
        )
    )


def _merge_suite_run_options(suite: Any, options: RunOptions) -> RunOptions:
    """Fill unset RunOptions fields from suite.metadata.run defaults."""
    from evalon.evals.suites.config import extract_run_options

    defaults = extract_run_options(
        suite.metadata if isinstance(getattr(suite, "metadata", None), dict) else {}
    )
    concurrency = options.concurrency
    if concurrency is None and "concurrency" in defaults:
        concurrency = max(1, int(defaults["concurrency"]))
    if concurrency is None:
        concurrency = 1
    timeout = options.candidate_timeout_seconds
    if timeout is None and "candidate_timeout_seconds" in defaults:
        timeout = float(defaults["candidate_timeout_seconds"])
    pythonpath = list(options.pythonpath)
    if not pythonpath and defaults.get("pythonpath"):
        raw = defaults["pythonpath"]
        pythonpath = (
            [str(item) for item in raw] if isinstance(raw, list) else [str(raw)]
        )
    working_directory = options.working_directory
    if working_directory is None and defaults.get("working_directory"):
        working_directory = str(defaults["working_directory"])
    return RunOptions(
        concurrency=concurrency,
        case_ids=set(options.case_ids),
        tags=set(options.tags),
        evaluator_types=set(options.evaluator_types),
        static_only=options.static_only,
        run_name=options.run_name,
        baseline_run_id=options.baseline_run_id,
        candidate_timeout_seconds=timeout,
        pythonpath=pythonpath,
        working_directory=working_directory,
    )


def _target_environment(configuration: dict[str, Any]):
    """Temporarily apply working directory and pythonpath for target import."""
    from contextlib import contextmanager

    @contextmanager
    def manager():
        working = configuration.get("working_directory")
        pythonpath = configuration.get("pythonpath") or []
        previous_cwd = Path.cwd()
        inserted: list[str] = []
        try:
            if working:
                path = Path(str(working))
                if path.is_dir():
                    os.chdir(path)
            for entry in reversed(list(pythonpath)):
                text = str(entry)
                if text not in sys.path:
                    sys.path.insert(0, text)
                    inserted.append(text)
            yield
        finally:
            for entry in inserted:
                try:
                    sys.path.remove(entry)
                except ValueError:
                    pass
            os.chdir(previous_cwd)

    return manager()


def _candidate_timeout(run: EvalRun) -> float | None:
    raw = (run.target_configuration or {}).get("candidate_timeout_seconds")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


async def _invoke_target(
    target: TargetCallable,
    case_input: Any,
    *,
    timeout: float | None,
) -> Any:
    """Call a sync or async target, optionally bounded by ``timeout`` seconds."""
    if inspect.iscoroutinefunction(target):
        result = target(case_input)
        if timeout is None:
            return await result
        return await asyncio.wait_for(result, timeout=timeout)

    if timeout is None:
        output = target(case_input)
        if inspect.isawaitable(output):
            return await output
        return output

    def call_sync() -> Any:
        value = target(case_input)
        if inspect.isawaitable(value):
            raise TypeError(
                "Target returned an awaitable from a non-async function; "
                "use `async def` for coroutine targets when timeouts are enabled"
            )
        return value

    return await asyncio.wait_for(asyncio.to_thread(call_sync), timeout=timeout)


def _canonical_tool_calls(trace: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [
        sanitize(
            {
                "span_id": span.get("id"),
                "name": span.get("name"),
                "arguments": span.get("input"),
                "output": span.get("output"),
                "status": span.get("status"),
                "latency_ms": span.get("latency_ms"),
                "error": span.get("error"),
            }
        )
        for span in (trace or {}).get("spans", [])
        if span.get("kind") == "tool"
    ]


def _git_commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        return None
