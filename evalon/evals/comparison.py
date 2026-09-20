"""Deterministic comparison primitives for completed Evalon runs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from evalon.evals.models import EvalCaseRun, EvalRun, EvaluationStatus


class CaseChange(str, Enum):
    IMPROVED = "improved"
    REGRESSED = "regressed"
    FIXED = "fixed"
    NEWLY_FAILING = "newly_failing"
    UNCHANGED = "unchanged"
    ADDED = "added"
    REMOVED = "removed"


@dataclass(frozen=True, slots=True)
class CaseComparison:
    case_id: str
    change: CaseChange
    baseline: EvalCaseRun | None
    candidate: EvalCaseRun | None


@dataclass(frozen=True, slots=True)
class RunComparison:
    baseline_run_id: str
    candidate_run_id: str
    case_comparisons: list[CaseComparison]
    pass_rate_delta: float
    candidate_cost_delta: float
    judge_cost_delta: float
    judge_pass_rate_delta: float
    candidate_latency_delta_ms: float
    judge_latency_delta_ms: float
    input_token_delta: int
    output_token_delta: int
    baseline_dataset_version_id: str
    candidate_dataset_version_id: str

    @property
    def regressions(self) -> list[CaseComparison]:
        return [
            item
            for item in self.case_comparisons
            if item.change in {CaseChange.REGRESSED, CaseChange.NEWLY_FAILING}
        ]


def compare_runs(baseline: EvalRun, candidate: EvalRun) -> RunComparison:
    """Align cases by stable case ID and classify their outcome changes."""
    baseline_cases = {case.case_id: case for case in baseline.case_runs}
    candidate_cases = {case.case_id: case for case in candidate.case_runs}
    if (
        baseline_cases
        and candidate_cases
        and not (baseline_cases.keys() & candidate_cases.keys())
    ):
        raise ValueError("Runs have no aligned case identities to compare")
    comparisons: list[CaseComparison] = []
    for case_id in sorted(baseline_cases.keys() | candidate_cases.keys()):
        old = baseline_cases.get(case_id)
        new = candidate_cases.get(case_id)
        comparisons.append(CaseComparison(case_id, _classify(old, new), old, new))
    return RunComparison(
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
        case_comparisons=comparisons,
        pass_rate_delta=_pass_rate(candidate) - _pass_rate(baseline),
        candidate_cost_delta=candidate.candidate_cost_usd - baseline.candidate_cost_usd,
        judge_cost_delta=candidate.judge_cost_usd - baseline.judge_cost_usd,
        judge_pass_rate_delta=_judge_pass_rate(candidate)
        - _judge_pass_rate(baseline),
        candidate_latency_delta_ms=_candidate_latency(candidate)
        - _candidate_latency(baseline),
        judge_latency_delta_ms=_judge_latency(candidate) - _judge_latency(baseline),
        input_token_delta=_tokens(candidate, "input_tokens")
        - _tokens(baseline, "input_tokens"),
        output_token_delta=_tokens(candidate, "output_tokens")
        - _tokens(baseline, "output_tokens"),
        baseline_dataset_version_id=baseline.dataset_version_id,
        candidate_dataset_version_id=candidate.dataset_version_id,
    )


def comparison_to_dict(comparison: RunComparison) -> dict[str, Any]:
    return {
        "baseline_run_id": comparison.baseline_run_id,
        "candidate_run_id": comparison.candidate_run_id,
        "pass_rate_delta": comparison.pass_rate_delta,
        "candidate_cost_delta": comparison.candidate_cost_delta,
        "judge_cost_delta": comparison.judge_cost_delta,
        "judge_pass_rate_delta": comparison.judge_pass_rate_delta,
        "candidate_latency_delta_ms": comparison.candidate_latency_delta_ms,
        "judge_latency_delta_ms": comparison.judge_latency_delta_ms,
        "input_token_delta": comparison.input_token_delta,
        "output_token_delta": comparison.output_token_delta,
        "baseline_dataset_version_id": comparison.baseline_dataset_version_id,
        "candidate_dataset_version_id": comparison.candidate_dataset_version_id,
        "dataset_versions_differ": (
            comparison.baseline_dataset_version_id
            != comparison.candidate_dataset_version_id
        ),
        "cases": [
            {
                "case_id": item.case_id,
                "change": item.change.value,
                "baseline_status": item.baseline.status.value
                if item.baseline
                else None,
                "candidate_status": item.candidate.status.value
                if item.candidate
                else None,
                "baseline_output": item.baseline.candidate_output
                if item.baseline
                else None,
                "candidate_output": item.candidate.candidate_output
                if item.candidate
                else None,
                "baseline_trace_id": item.baseline.candidate_trace_id
                if item.baseline
                else None,
                "candidate_trace_id": item.candidate.candidate_trace_id
                if item.candidate
                else None,
                "baseline_judge_trace_ids": (
                    [
                        result.judge_trace_id
                        for result in item.baseline.results
                        if result.judge_trace_id
                    ]
                    if item.baseline
                    else []
                ),
                "candidate_judge_trace_ids": (
                    [
                        result.judge_trace_id
                        for result in item.candidate.results
                        if result.judge_trace_id
                    ]
                    if item.candidate
                    else []
                ),
                "evaluator_changes": _evaluator_changes(
                    item.baseline,
                    item.candidate,
                ),
            }
            for item in comparison.case_comparisons
        ],
    }


def _classify(old: EvalCaseRun | None, new: EvalCaseRun | None) -> CaseChange:
    if old is None:
        return CaseChange.ADDED
    if new is None:
        return CaseChange.REMOVED
    old_passed, new_passed = _passed(old), _passed(new)
    if old_passed and not new_passed:
        return CaseChange.NEWLY_FAILING
    if not old_passed and new_passed:
        return CaseChange.FIXED
    old_score, new_score = _score(old), _score(new)
    if old_score is not None and new_score is not None and new_score > old_score:
        return CaseChange.IMPROVED
    if old_score is not None and new_score is not None and new_score < old_score:
        return CaseChange.REGRESSED
    return CaseChange.UNCHANGED


def _passed(case: EvalCaseRun) -> bool:
    return case.status is EvaluationStatus.PASSED


def _score(case: EvalCaseRun) -> float | None:
    if case.aggregate_score is not None:
        return case.aggregate_score
    scores = [result.score for result in case.results if result.score is not None]
    return sum(scores) / len(scores) if scores else None


def _pass_rate(run: EvalRun) -> float:
    terminal = [case for case in run.case_runs if case.status.terminal]
    return sum(_passed(case) for case in terminal) / len(terminal) if terminal else 0.0


def _judge_pass_rate(run: EvalRun) -> float:
    results = [
        result
        for case in run.case_runs
        for result in case.results
        if result.evaluator_type
        and result.evaluator_type.value == "llm_judge"
        and result.passed is not None
    ]
    return (
        sum(result.passed is True for result in results) / len(results)
        if results
        else 0.0
    )


def _candidate_latency(run: EvalRun) -> float:
    values = [
        float(case.metrics.get("latency_ms", 0))
        for case in run.case_runs
        if case.metrics.get("latency_ms") is not None
    ]
    return sum(values) / len(values) if values else 0.0


def _judge_latency(run: EvalRun) -> float:
    values = [
        float(result.duration_ms)
        for case in run.case_runs
        for result in case.results
        if result.evaluator_type
        and result.evaluator_type.value == "llm_judge"
        and result.duration_ms is not None
    ]
    return sum(values) / len(values) if values else 0.0


def _tokens(run: EvalRun, field: str) -> int:
    candidate = sum(int(case.metrics.get(field, 0)) for case in run.case_runs)
    judges = sum(
        int(getattr(result, field)) for case in run.case_runs for result in case.results
    )
    return candidate + judges


def _evaluator_changes(
    baseline: EvalCaseRun | None,
    candidate: EvalCaseRun | None,
) -> list[dict[str, Any]]:
    old = {
        (result.evaluator_name, result.evaluator_version): result
        for result in (baseline.results if baseline else [])
    }
    new = {
        (result.evaluator_name, result.evaluator_version): result
        for result in (candidate.results if candidate else [])
    }
    return [
        {
            "name": key[0],
            "version": key[1],
            "baseline_status": old[key].status.value if key in old else None,
            "candidate_status": new[key].status.value if key in new else None,
            "baseline_score": old[key].score if key in old else None,
            "candidate_score": new[key].score if key in new else None,
        }
        for key in sorted(
            old.keys() | new.keys(), key=lambda item: (str(item[0]), str(item[1]))
        )
    ]
