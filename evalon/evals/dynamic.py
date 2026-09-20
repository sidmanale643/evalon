"""Post-hoc evaluation of immutable observed traces."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evalon.common.json import sanitize, utc_now_iso
from evalon.evals.aggregation import aggregate_evaluation_results
from evalon.evals.datasets.service import DatasetService
from evalon.evals.models import (
    DatasetCase,
    EvalCaseRun,
    EvalRun,
    EvalSuite,
    EvaluationContext,
    EvaluationStatus,
    EvaluatorDefinition,
)
from evalon.evals.runners.runner import EvaluationRunner, _canonical_tool_calls
from evalon.storage import SqliteStorage
from evalon.storage.eval_store import EvalStore


@dataclass(frozen=True, slots=True)
class DynamicEvaluation:
    source_trace_id: str
    run_id: str
    case_run_id: str
    result_ids: tuple[str, ...]


class DynamicEvaluationService:
    """Apply evaluator versions after a trace completes, never on its hot path."""

    def __init__(self, store: EvalStore) -> None:
        self.store = store
        self.trace_storage = SqliteStorage(store.path)

    async def evaluate_trace(
        self,
        trace_id: str,
        evaluators: list[EvaluatorDefinition],
        *,
        force: bool = False,
    ) -> DynamicEvaluation:
        trace = self.trace_storage.get_trace(trace_id)
        if trace is None:
            raise ValueError(f"Trace {trace_id!r} does not exist")
        if trace.get("status") == "running":
            raise ValueError("Dynamic evaluation requires a completed trace")
        selected = [
            item
            for item in evaluators
            if force
            or not self.store.has_dynamic_evaluation(
                trace_id,
                item.name,
                item.version,
            )
        ]
        if not selected:
            raise ValueError(
                "Every selected evaluator version already evaluated this trace"
            )

        dataset_id, version, case = self._capture_trace(trace)
        suite = self.store.create_suite(
            EvalSuite(
                name=f"Dynamic trace {trace_id}",
                project=str(trace.get("project") or "unknown"),
                dataset_id=dataset_id,
                target_ref="evalon.evals.dynamic:_identity_target",
                evaluators=selected,
                version=utc_now_iso(),
                metadata={"dynamic": True, "source_trace_id": trace_id},
            )
        )
        run = EvalRun(
            project=suite.project,
            dataset_id=dataset_id,
            dataset_version_id=version.id,
            suite_id=suite.id,
            name=f"Dynamic evaluation of {trace_id}",
            evaluator_snapshots=selected,
            target_configuration={
                "mode": "observed_trace",
                "source_trace_id": trace_id,
            },
            case_runs=[
                EvalCaseRun(
                    eval_run_id="pending",
                    case_id=case.case_id,
                    dataset_case_id=case.id,
                    case_input=case.input,
                    expected_output=case.expected_output,
                    case_metadata=case.metadata,
                )
            ],
        )
        run.case_runs[0].eval_run_id = run.id
        run = self.store.create_run(run)
        case_run = run.case_runs[0]
        case_run.status = EvaluationStatus.PASSED
        case_run.candidate_output = sanitize(trace.get("output"))
        case_run.candidate_trace_id = trace_id
        case_run.metrics = dict(trace.get("metrics") or {})
        case_run.started_at = utc_now_iso()
        self.store.update_case_run(case_run)

        context = EvaluationContext(
            case_id=case.case_id,
            case_input=case.input,
            candidate_output=trace.get("output"),
            expected_output=case.expected_output,
            reference_output=case.reference_output,
            case_metadata=case.metadata,
            candidate_trace=trace,
            spans=list(trace.get("spans") or []),
            tool_calls=_canonical_tool_calls(trace),
            events=list(trace.get("events") or []),
            metrics=dict(trace.get("metrics") or {}),
        )
        pending = {item.evaluator_id: item for item in case_run.results}
        runner = EvaluationRunner(self.store)
        results = []
        for definition in selected:
            result = await runner._evaluate(definition, context, run, case_run)
            if definition.id in pending:
                result.id = pending[definition.id].id
            result.eval_case_run_id = case_run.id
            results.append(result)
            case_run.results = list(results)
            self.store.update_case_run(case_run)
            self.store.record_dynamic_evaluation(
                source_trace_id=trace_id,
                project=run.project,
                evaluator_name=definition.name,
                evaluator_version=definition.version,
                eval_run_id=run.id,
                evaluation_result_id=result.id,
                force=force,
            )

        aggregate = aggregate_evaluation_results(results)
        case_run.status = aggregate.status
        case_run.aggregate_score = aggregate.score
        case_run.ended_at = utc_now_iso()
        self.store.update_case_run(case_run)
        run.status = case_run.status
        run.aggregate_score = aggregate.score
        run.candidate_cost_usd = float(case_run.metrics.get("cost_usd", 0))
        run.judge_cost_usd = sum(result.cost_usd for result in results)
        run.started_at = case_run.started_at
        run.ended_at = case_run.ended_at
        self.store.update_run(run)
        return DynamicEvaluation(
            source_trace_id=trace_id,
            run_id=run.id,
            case_run_id=case_run.id,
            result_ids=tuple(result.id for result in results),
        )

    async def watch_once(
        self,
        project: str,
        evaluators: list[EvaluatorDefinition],
        *,
        sample_percent: float = 100.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DynamicEvaluation]:
        if not 0 <= sample_percent <= 100:
            raise ValueError("sample_percent must be between 0 and 100")
        outcomes: list[DynamicEvaluation] = []
        traces = self.trace_storage.query(
            project=project, status="success", limit=1_000
        )
        for trace in reversed(traces):
            if not _sampled(str(trace["id"]), sample_percent):
                continue
            metadata = trace.get("metadata") or {}
            if metadata_filter and any(
                metadata.get(key) != value for key, value in metadata_filter.items()
            ):
                continue
            available = [
                item
                for item in evaluators
                if not self.store.has_dynamic_evaluation(
                    str(trace["id"]), item.name, item.version
                )
            ]
            if available:
                outcomes.append(await self.evaluate_trace(str(trace["id"]), available))
        return outcomes

    async def watch(
        self,
        project: str,
        evaluators: list[EvaluatorDefinition],
        *,
        sample_percent: float = 100.0,
        metadata_filter: dict[str, Any] | None = None,
        interval_seconds: float = 2.0,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        while not (should_stop and should_stop()):
            await self.watch_once(
                project,
                evaluators,
                sample_percent=sample_percent,
                metadata_filter=metadata_filter,
            )
            await asyncio.sleep(max(0.1, interval_seconds))

    def _capture_trace(self, trace: dict[str, Any]):
        project = str(trace.get("project") or "unknown")
        name = f"Dynamic trace: {trace['id']}"
        dataset = next(
            (item for item in self.store.list_datasets() if item.name == name),
            None,
        )
        service = DatasetService(self.store, trace_storage=self.trace_storage)
        if dataset is None:
            dataset = service.create(
                name,
                description="Cases captured by dynamic trace evaluation",
                metadata={
                    "dynamic": True,
                    "project": project,
                    "source_trace_id": trace["id"],
                },
            )
        current = self.store.get_dataset_version(dataset.id)
        if current is not None:
            existing = next(
                (
                    item
                    for item in current.cases
                    if item.source_trace_id == str(trace["id"])
                ),
                None,
            )
            if existing is not None:
                return dataset.id, current, existing
        case = DatasetCase(
            case_id=str(trace["id"]),
            input=sanitize(trace.get("input")),
            reference_output=sanitize(trace.get("output")),
            metadata={"dynamic": True, "trace_name": trace.get("name")},
            source_trace_id=str(trace["id"]),
            source_project=project,
            source_captured_at=trace.get("started_at"),
        )
        version = service.add_case(
            dataset.id,
            case,
            change_note=f"Capture observed trace {trace['id']}",
        )
        persisted_case = next(
            item for item in version.cases if item.case_id == case.case_id
        )
        return dataset.id, version, persisted_case


def _sampled(trace_id: str, sample_percent: float) -> bool:
    bucket = int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16) % 10_000
    return bucket < round(sample_percent * 100)


def _identity_target(value: Any) -> Any:
    return value
