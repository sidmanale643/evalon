"""Portable, dependency-free exports for persisted evaluation runs."""

from __future__ import annotations

import csv
import io
import json
from typing import Any
from xml.etree import ElementTree

from evalon.evals.models import EvalRun, EvaluationStatus, EvaluatorType


def run_to_dict(run: EvalRun) -> dict[str, Any]:
    payload = run.to_dict()
    for case in payload.get("case_runs", []):
        for result in case.get("results", []):
            if result.get("evaluator_type") == EvaluatorType.LLM_JUDGE.value:
                result.pop("score", None)
    return payload


def export_run(run: EvalRun, format: str) -> str:
    normalized = format.lower()
    if normalized == "json":
        return (
            json.dumps(run_to_dict(run), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        )
    if normalized in {"markdown", "md"}:
        return export_markdown(run)
    if normalized == "csv":
        return export_csv(run)
    if normalized in {"junit", "xml"}:
        return export_junit(run)
    raise ValueError(f"Unsupported export format: {format}")


def export_markdown(run: EvalRun) -> str:
    lines = [
        f"# Eval run {run.id}",
        "",
        f"- Status: `{run.status.value}`",
        f"- Project: `{run.project}`",
        f"- Dataset: `{run.dataset_id}` (`{run.dataset_version_id}`)",
        f"- Candidate cost: `${run.candidate_cost_usd:.6f}`",
        f"- Judge cost: `${run.judge_cost_usd:.6f}`",
        "",
        "| Case | Status | Pass/fail | Numeric score | Candidate trace |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for case in run.case_runs:
        scores = [result.score for result in case.results if result.score is not None]
        score = f"{sum(scores) / len(scores):.3f}" if scores else ""
        outcomes = [
            "PASS" if result.passed else "FAIL"
            for result in case.results
            if result.passed is not None
        ]
        lines.append(
            f"| `{case.case_id}` | `{case.status.value}` | "
            f"{', '.join(outcomes)} | {score} | "
            f"`{case.candidate_trace_id or ''}` |"
        )
    lines.extend(["", "## Evaluator results", ""])
    for case in run.case_runs:
        lines.append(f"### {case.case_id}")
        for result in case.results:
            outcome = (
                "PASS"
                if result.passed is True
                else "FAIL"
                if result.passed is False
                else result.status.value.upper()
            )
            detail = (
                f"- `{result.evaluator_name}:{result.evaluator_version}` "
                f"{outcome}; result `{result.id}`; "
                f"judge trace `{result.judge_trace_id or ''}`"
            )
            if result.score is not None:
                detail += f"; numeric score `{result.score}`"
            lines.append(detail)
            if result.reason:
                lines.append(f"  - Reason: {result.reason}")
            if result.evidence:
                lines.append(
                    "  - Evidence: "
                    + json.dumps(result.evidence, ensure_ascii=False, default=str)
                )
        if not case.results:
            lines.append("- No evaluator results.")
        lines.append("")
    return "\n".join(lines) + "\n"


def export_csv(run: EvalRun) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "run_id",
            "dataset_id",
            "dataset_version_id",
            "case_run_id",
            "case_id",
            "status",
            "candidate_trace_id",
            "candidate_output",
            "evaluator_name",
            "evaluation_result_id",
            "evaluator_version",
            "evaluator_status",
            "outcome",
            "evaluator_type",
            "required",
            "score",
            "passed",
            "reason",
            "evidence",
            "evaluator_error",
            "judge_trace_id",
            "duration_ms",
            "cost_usd",
            "input_tokens",
            "output_tokens",
        ],
    )
    writer.writeheader()
    for case in run.case_runs:
        results = case.results or [None]
        for result in results:
            writer.writerow(
                {
                    "run_id": run.id,
                    "dataset_id": run.dataset_id,
                    "dataset_version_id": run.dataset_version_id,
                    "case_run_id": case.id,
                    "case_id": case.case_id,
                    "status": case.status.value,
                    "candidate_trace_id": case.candidate_trace_id or "",
                    "candidate_output": json.dumps(
                        case.candidate_output, ensure_ascii=False
                    ),
                    "evaluator_name": result.evaluator_name if result else "",
                    "evaluation_result_id": result.id if result else "",
                    "evaluator_version": result.evaluator_version if result else "",
                    "evaluator_status": result.status.value if result else "",
                    "outcome": (
                        "PASS"
                        if result and result.passed is True
                        else "FAIL"
                        if result and result.passed is False
                        else result.status.value.upper()
                        if result
                        else ""
                    ),
                    "evaluator_type": (
                        result.evaluator_type.value
                        if result and result.evaluator_type
                        else ""
                    ),
                    "required": result.required if result else "",
                    "score": result.score
                    if result
                    and result.evaluator_type is not EvaluatorType.LLM_JUDGE
                    and result.score is not None
                    else "",
                    "passed": result.passed
                    if result and result.passed is not None
                    else "",
                    "reason": result.reason if result else "",
                    "evidence": (
                        json.dumps(result.evidence, ensure_ascii=False)
                        if result
                        else ""
                    ),
                    "evaluator_error": (
                        json.dumps(result.evaluator_error, ensure_ascii=False)
                        if result and result.evaluator_error
                        else ""
                    ),
                    "judge_trace_id": result.judge_trace_id if result else "",
                    "duration_ms": result.duration_ms if result else "",
                    "cost_usd": result.cost_usd if result else "",
                    "input_tokens": result.input_tokens if result else "",
                    "output_tokens": result.output_tokens if result else "",
                }
            )
    return output.getvalue()


def export_junit(run: EvalRun) -> str:
    suite = ElementTree.Element(
        "testsuite",
        name=f"evalon:{run.id}",
        tests=str(len(run.case_runs)),
    )
    suite_properties = ElementTree.SubElement(suite, "properties")
    for name, value in (
        ("evalon.run_id", run.id),
        ("evalon.dataset_id", run.dataset_id),
        ("evalon.dataset_version_id", run.dataset_version_id),
        ("evalon.suite_id", run.suite_id),
    ):
        ElementTree.SubElement(
            suite_properties,
            "property",
            name=name,
            value=str(value),
        )
    failures = errors = 0
    for case in run.case_runs:
        test = ElementTree.SubElement(suite, "testcase", name=case.case_id)
        properties = ElementTree.SubElement(test, "properties")
        ElementTree.SubElement(
            properties,
            "property",
            name="evalon.case_run_id",
            value=case.id,
        )
        ElementTree.SubElement(
            properties,
            "property",
            name="evalon.candidate_trace_id",
            value=case.candidate_trace_id or "",
        )
        for index, result in enumerate(case.results):
            ElementTree.SubElement(
                properties,
                "property",
                name=f"evalon.result.{index}.id",
                value=result.id,
            )
            ElementTree.SubElement(
                properties,
                "property",
                name=f"evalon.result.{index}.judge_trace_id",
                value=result.judge_trace_id or "",
            )
            ElementTree.SubElement(
                properties,
                "property",
                name=f"evalon.result.{index}.outcome",
                value=(
                    "PASS"
                    if result.passed is True
                    else "FAIL"
                    if result.passed is False
                    else result.status.value.upper()
                ),
            )
        if case.status is EvaluationStatus.EXECUTION_ERROR:
            errors += 1
            ElementTree.SubElement(
                test, "error", message="candidate execution error"
            ).text = json.dumps(case.candidate_error)
        elif case.status is EvaluationStatus.EVALUATOR_ERROR:
            errors += 1
            errors_for_case = [
                result
                for result in case.results
                if result.status is EvaluationStatus.EVALUATOR_ERROR
            ]
            message = (
                errors_for_case[0].reason
                if errors_for_case and errors_for_case[0].reason
                else "evaluator error"
            )
            ElementTree.SubElement(test, "error", message=message)
        elif case.status is EvaluationStatus.FAILED:
            failures += 1
            failures_for_case = [
                result
                for result in case.results
                if result.status is EvaluationStatus.FAILED and result.required
            ]
            message = (
                failures_for_case[0].reason
                if failures_for_case and failures_for_case[0].reason
                else "evaluation failed"
            )
            ElementTree.SubElement(test, "failure", message=message)
        elif case.status is EvaluationStatus.SKIPPED:
            ElementTree.SubElement(test, "skipped")
    suite.set("failures", str(failures))
    suite.set("errors", str(errors))
    return ElementTree.tostring(suite, encoding="unicode") + "\n"
