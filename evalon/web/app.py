"""Local HTTP API for Evalon's browser UI.

Trace access stays read-only. Evaluation datasets, judges, suites, and runs use
the existing ``EvalStore`` write boundary.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from evalon.common.errors import EvalonStorageError
from evalon.common.json import sanitize
from evalon.common.paths import default_db_path
from evalon.evals import (
    Dataset,
    DatasetCase,
    DatasetVersion,
    EvalStore,
    EvalSuite,
    EvaluatorRole,
    EvaluatorType,
    JudgeDefinition,
    RunOptions,
    catalog_entry_to_dict,
    compare_runs,
    comparison_to_dict,
    get_entry,
    judge_definition_to_evaluator,
    judge_pack_to_dict,
    list_catalog,
    list_judge_packs,
    materialize,
    start_background_run,
)
from evalon.tui.store import ObservabilityStore
from evalon.web.trace_diff import build_trace_diff, missing_trace_diff


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1)
    project: str = Field(min_length=1)
    target_ref: str = Field(min_length=1)
    description: str | None = None
    cases: list[dict[str, Any]] = Field(min_length=1)


class JudgeCreate(BaseModel):
    name: str | None = None
    project: str = Field(min_length=1)
    provider: str
    model: str = Field(min_length=1)
    rubric: str | None = None
    catalog_id: str | None = None
    version: str = "1"


class EvaluationRunCreate(BaseModel):
    project: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    judge_ids: list[str] = Field(min_length=1)
    target_ref: str | None = None
    suite_name: str | None = None
    run_name: str | None = None
    concurrency: int = Field(default=1, ge=1, le=32)


class TraceClusterCreate(BaseModel):
    project: str = Field(min_length=1)
    status: str | None = "error"
    all_statuses: bool = False
    limit: int = Field(default=500, ge=1, le=5000)
    similarity_threshold: float = Field(default=0.78, ge=0, le=1)
    neighbors: int = Field(default=5, ge=1, le=100)
    min_cluster_size: int = Field(default=2, ge=2, le=500)


def _read_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def _tables(path: Path) -> set[str]:
    with _read_connection(path) as connection:
        return {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _decode(value: str | None, fallback: Any) -> Any:
    if value is None:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _iso(value: str | None) -> str:
    return value or "—"


def _project_metadata(value: Any) -> str | None:
    return str(value.get("project")) if isinstance(value, dict) and value.get("project") else None


def _case_from_record(record: dict[str, Any], index: int) -> DatasetCase:
    if "input" not in record:
        raise ValueError(f"Dataset row {index + 1} requires an 'input' field")
    raw_tags = record.get("tags", [])
    if isinstance(raw_tags, str):
        tags = [item.strip() for item in raw_tags.split(",") if item.strip()]
    elif isinstance(raw_tags, list):
        tags = [str(item) for item in raw_tags]
    else:
        raise TypeError(
            f"Dataset row {index + 1} tags must be a list or comma-separated string"
        )
    case_id = str(record.get("case_id") or record.get("id") or f"case_{index + 1:04d}")
    known = {"case_id", "id", "input", "expected_output", "reference_output", "tags", "notes", "metadata"}
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    metadata = {**metadata, **{key: value for key, value in record.items() if key not in known}}
    return DatasetCase(
        case_id=case_id,
        input=record["input"],
        expected_output=record.get("expected_output"),
        reference_output=record.get("reference_output"),
        tags=tags,
        notes=str(record["notes"]) if record.get("notes") is not None else None,
        metadata=metadata,
    )


def _trace_payload(store: ObservabilityStore, trace_id: str) -> dict[str, Any]:
    detail = store.trace_detail(trace_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    trace = detail.trace
    started = trace.get("started_at")
    spans = []
    for row in detail.spans:
        spans.append({
            "id": row["id"], "name": row["name"], "kind": row["kind"],
            "parent": row.get("parent_span_id"), "status": row["status"],
            "started_at": row.get("started_at"), "duration": float(row.get("latency_ms") or 0),
            "input": row.get("input"), "output": row.get("output"),
            "metadata": row.get("metadata") or {}, "error": row.get("error"),
        })
    return {
        "id": trace["id"], "project": trace["project"], "name": trace["name"],
        "session": trace.get("session_id") or "—", "started": _iso(started),
        "status": trace["status"], "duration": float(detail.metrics.get("latency_ms", 0)),
        "cost": float(detail.metrics.get("cost_usd", 0)), "input": trace.get("input"),
        "output": trace.get("output"), "metadata": trace.get("metadata") or {},
        "metrics": detail.metrics,
        "events": [{"type": event["type"], "timestamp": event["timestamp"], "payload": event.get("payload")} for event in detail.events],
        "spans": spans,
    }


def _trace_link(trace_id: str | None) -> dict[str, Any]:
    """Expose a browser route without claiming a referenced trace exists."""
    if not trace_id:
        return {"id": None, "href": None, "state": "missing"}
    return {
        "id": trace_id,
        "href": f"/api/traces/{trace_id}",
        "state": "linked",
    }


def _run_detail_payload(eval_store: EvalStore, run_id: str) -> dict[str, Any]:
    """Return a complete immutable run snapshot with browser trace links."""
    from evalon.evals.reporting import run_to_dict

    run = eval_store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    payload = run_to_dict(run)
    for case in payload.get("case_runs", []):
        case["candidate_trace"] = _trace_link(case.get("candidate_trace_id"))
        for result in case.get("results", []):
            result["status"] = _result_status(result)
            result["judge_trace"] = _trace_link(result.get("judge_trace_id"))
    suite = eval_store.get_suite(run.suite_id)
    dataset = eval_store.get_dataset(run.dataset_id)
    baseline = eval_store.get_baseline(run.suite_id)
    payload.update(
        {
            "suite": suite.to_dict() if suite is not None else None,
            "dataset": (
                {
                    "id": dataset.id,
                    "name": dataset.name,
                    "description": dataset.description,
                    "metadata": dataset.metadata,
                }
                if dataset is not None
                else None
            ),
            "suite_baseline": {
                "id": baseline.id if baseline is not None else None,
                "state": "configured" if baseline is not None else "not_configured",
            },
            "case_count": len(payload.get("case_runs", [])),
        }
    )
    return sanitize(payload)


def _result_status(result: dict[str, Any]) -> str:
    if result.get("skipped"):
        return "skipped"
    if result.get("evaluator_error") is not None:
        return "evaluator_error"
    if result.get("passed") is True:
        return "passed"
    if result.get("passed") is False:
        return "failed"
    return "pending"


def _comparison_warnings(baseline: Any, candidate: Any) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    if baseline.dataset_id != candidate.dataset_id:
        warnings.append({
            "code": "dataset_changed",
            "message": "Runs use different datasets; only matching case IDs are compared.",
        })
    elif baseline.dataset_version_id != candidate.dataset_version_id:
        warnings.append({
            "code": "dataset_version_changed",
            "message": "Runs use different immutable versions of the same dataset.",
        })
    if baseline.suite_id != candidate.suite_id:
        warnings.append({
            "code": "suite_changed",
            "message": "Runs come from different suite snapshots.",
        })
    if baseline.target_configuration != candidate.target_configuration:
        warnings.append({
            "code": "target_configuration_changed",
            "message": "The target configuration snapshot changed between runs.",
        })
    old_evaluators = [item.to_dict() for item in baseline.evaluator_snapshots]
    new_evaluators = [item.to_dict() for item in candidate.evaluator_snapshots]
    if old_evaluators != new_evaluators:
        warnings.append({
            "code": "evaluator_configuration_changed",
            "message": "Evaluator definitions or thresholds changed between runs.",
        })
    return warnings


def _comparison_payload(
    eval_store: EvalStore,
    candidate_run_id: str,
    baseline_id: str | None,
) -> dict[str, Any]:
    candidate = eval_store.get_run(candidate_run_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate evaluation run not found")
    source: str
    if baseline_id:
        baseline = eval_store.get_run(baseline_id)
        source = "requested"
        if baseline is None:
            raise HTTPException(status_code=404, detail="Baseline evaluation run not found")
    elif candidate.baseline_run_id:
        baseline = eval_store.get_run(candidate.baseline_run_id)
        source = "run_reference"
    else:
        baseline = eval_store.get_baseline(candidate.suite_id)
        source = "suite_baseline"
    if baseline is None:
        return {
            "state": "baseline_not_configured",
            "candidate_run_id": candidate.id,
            "baseline_run_id": None,
            "baseline_source": source,
            "warnings": [{
                "code": "baseline_not_configured",
                "message": "No explicit, run-linked, or suite baseline is available.",
            }],
            "cases": [],
        }
    try:
        payload = comparison_to_dict(compare_runs(baseline, candidate))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    for case in payload["cases"]:
        case["traces"] = {
            "baseline": _trace_link(case.get("baseline_trace_id")),
            "candidate": _trace_link(case.get("candidate_trace_id")),
        }
    payload.update({
        "state": "compared",
        "baseline_source": source,
        "warnings": _comparison_warnings(baseline, candidate),
    })
    return sanitize(payload)


def create_app(database: str | Path | None = None) -> FastAPI:
    """Create the local UI API with read-only traces and writable eval resources."""
    path = Path(database).expanduser().resolve() if database else default_db_path()
    try:
        store = ObservabilityStore(path)
    except (FileNotFoundError, ValueError) as exc:
        raise RuntimeError(str(exc)) from exc
    eval_store = EvalStore(path)

    app = FastAPI(title="Evalon local API", docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"database": str(path.resolve()), "mode": "local"}

    @app.get("/api/projects")
    def projects() -> list[dict[str, Any]]:
        return [{"id": item.name, "name": item.name, "traces": item.trace_count,
                 "errors": item.error_count, "latency": item.p50_latency_ms,
                 "cost": item.total_cost_usd, "status": "running" if item.running_count else "error" if item.error_count else "ok"}
                for item in store.projects().projects]

    @app.get("/api/traces")
    def traces(project: str | None = None, limit: int = Query(default=200, ge=1, le=500)) -> list[dict[str, Any]]:
        scoped = ObservabilityStore(path, project=project)
        return [{"id": item.id, "project": item.project, "name": item.name, "session": item.session_id or "—",
                 "started": _iso(item.started_at), "duration": item.latency_ms, "cost": item.cost_usd,
                 "status": item.status, "spans": item.span_count}
                for item in scoped.snapshot(limit).traces]

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str) -> dict[str, Any]:
        return _trace_payload(store, trace_id)

    @app.get("/api/trace-diff")
    def trace_diff(
        baseline_trace_id: str = Query(min_length=1),
        candidate_trace_id: str = Query(min_length=1),
    ) -> dict[str, Any]:
        """Compare two stored traces without fuzzy span matching."""
        baseline = store.trace_detail(baseline_trace_id)
        candidate = store.trace_detail(candidate_trace_id)
        if baseline is None or candidate is None:
            return missing_trace_diff(
                baseline_trace_id,
                candidate_trace_id,
                baseline_found=baseline is not None,
                candidate_found=candidate is not None,
            )
        return sanitize(build_trace_diff(
            _trace_payload(store, baseline_trace_id),
            _trace_payload(store, candidate_trace_id),
        ))

    @app.get("/api/trace-clusters")
    def trace_clusters(
        project: str = Query(min_length=1),
        status: str | None = "error",
        all_statuses: bool = False,
    ) -> dict[str, Any]:
        from evalon.clustering import TraceClusterStore

        selected_status = None if all_statuses else status
        result = TraceClusterStore(path).latest_result(project, selected_status)
        if result is None:
            return {
                "run_id": None,
                "project": project,
                "status": selected_status,
                "model": None,
                "similarity_threshold": None,
                "neighbors": None,
                "trace_count": 0,
                "cluster_count": 0,
                "noise_count": 0,
                "created_at": None,
                "clusters": [],
            }
        return result.to_dict()

    @app.post("/api/trace-clusters")
    def create_trace_clusters(request: TraceClusterCreate) -> dict[str, Any]:
        from evalon.clustering import TraceClusteringService

        selected_status = None if request.all_statuses else request.status
        try:
            result = TraceClusteringService(path).cluster(
                project=request.project,
                status=selected_status,
                limit=request.limit,
                similarity_threshold=request.similarity_threshold,
                neighbors=request.neighbors,
                min_cluster_size=request.min_cluster_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except EvalonStorageError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return result.to_dict()

    @app.get("/api/evaluations")
    def evaluations(project: str | None = None) -> dict[str, list[dict[str, Any]]]:
        if not {"datasets", "eval_runs", "evaluator_definitions"}.issubset(_tables(path)):
            return {"datasets": [], "runs": [], "evaluators": []}
        with _read_connection(path) as connection:
            datasets = [dict(row) for row in connection.execute("""SELECT d.id, d.name, d.description, d.updated_at, d.metadata_json,
                COUNT(c.id) AS cases FROM datasets d LEFT JOIN dataset_versions v ON v.id = (SELECT id FROM dataset_versions WHERE dataset_id=d.id ORDER BY version DESC LIMIT 1)
                LEFT JOIN dataset_cases c ON c.dataset_version_id=v.id WHERE d.archived_at IS NULL GROUP BY d.id ORDER BY d.updated_at DESC""")]
            run_where = "WHERE r.project = ?" if project else ""
            run_params = (project,) if project else ()
            runs = [dict(row) for row in connection.execute(f"""SELECT r.id, r.project, r.suite_id, r.baseline_run_id, sb.eval_run_id AS suite_baseline_id,
                CASE WHEN sb.eval_run_id = r.id THEN 1 ELSE 0 END AS is_baseline,
                r.status, r.aggregate_score, r.created_at, s.name AS suite, d.name AS dataset,
                s.target_ref AS target, SUM(CASE WHEN c.status='passed' THEN 1 ELSE 0 END) AS passed, COUNT(c.id) AS total
                FROM eval_runs r LEFT JOIN eval_suites s ON s.id=r.suite_id LEFT JOIN suite_baselines sb ON sb.suite_id=r.suite_id
                JOIN datasets d ON d.id=r.dataset_id LEFT JOIN eval_case_runs c ON c.eval_run_id=r.id
                {run_where} GROUP BY r.id ORDER BY r.created_at DESC LIMIT 200""", run_params)]
            judges = [dict(row) for row in connection.execute("SELECT id, name, version, provider, model, rubric, metadata_json, created_at FROM judge_definitions WHERE archived_at IS NULL ORDER BY created_at DESC")]
        for item in datasets:
            item["metadata"] = _decode(item.pop("metadata_json"), {})
        for item in judges:
            item["metadata"] = _decode(item.pop("metadata_json"), {})
        for item in runs:
            item["is_baseline"] = bool(item["is_baseline"])
            item["comparison_baseline_id"] = (
                item["baseline_run_id"] or item["suite_baseline_id"]
            )
            item["comparison_baseline_source"] = (
                "run_reference"
                if item["baseline_run_id"]
                else "suite_baseline"
                if item["suite_baseline_id"]
                else None
            )
        if project:
            datasets = [item for item in datasets if _project_metadata(item["metadata"]) == project]
            judges = [item for item in judges if _project_metadata(item["metadata"]) in {None, project}]
        return {"datasets": datasets, "runs": runs, "judges": judges}

    @app.get("/api/judge-catalog")
    def judge_catalog() -> dict[str, list[dict[str, Any]]]:
        entries = [
            catalog_entry_to_dict(entry)
            for entry in list_catalog(evaluator_type=EvaluatorType.LLM_JUDGE)
        ]
        return {
            "entries": entries,
            "packs": [judge_pack_to_dict(pack) for pack in list_judge_packs()],
        }

    @app.post("/api/datasets", status_code=201)
    def create_dataset(request: DatasetCreate) -> dict[str, Any]:
        try:
            cases = [
                _case_from_record(record, index)
                for index, record in enumerate(request.cases)
            ]
            dataset = eval_store.create_dataset(Dataset(
                name=request.name.strip(),
                description=request.description,
                metadata={"project": request.project, "target_ref": request.target_ref},
            ))
            version = eval_store.create_dataset_version(DatasetVersion(
                dataset_id=dataset.id,
                version=1,
                cases=cases,
                change_note="Created from browser dataset workbench",
            ))
        except (ValueError, TypeError, EvalonStorageError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"id": dataset.id, "name": dataset.name, "version": version.version, "cases": len(version.cases)}

    @app.post("/api/judges", status_code=201)
    def create_judge(request: JudgeCreate) -> dict[str, Any]:
        try:
            if request.catalog_id:
                entry = get_entry(request.catalog_id)
                if entry.evaluator_type is not EvaluatorType.LLM_JUDGE:
                    raise ValueError("Only LLM judge presets can create judges")
                values: dict[str, Any] = {
                    "provider": request.provider,
                    "model": request.model.strip(),
                }
                if request.rubric and request.rubric.strip() != entry.rubric:
                    values["rubric_override"] = request.rubric.strip()
                _, preset = materialize(
                    entry.id,
                    values,
                    name=(request.name or entry.name).strip(),
                )
                if preset is None:
                    raise ValueError("Catalog entry did not produce a judge")
                definition = replace(
                    preset,
                    version=request.version.strip(),
                    metadata={**preset.metadata, "project": request.project},
                )
            else:
                name = (request.name or "").strip()
                rubric = (request.rubric or "").strip()
                if not name or not rubric:
                    raise ValueError("Custom judges require a name and pass criteria")
                definition = JudgeDefinition(
                    name=name,
                    provider=request.provider,
                    model=request.model.strip(),
                    rubric=rubric,
                    version=request.version.strip(),
                    metadata={"project": request.project},
                )
            judge = eval_store.create_judge_definition(definition)
        except (ValueError, TypeError, EvalonStorageError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"id": judge.id, "name": judge.name, "version": judge.version}

    @app.delete("/api/judges/{judge_id}")
    def remove_judge(judge_id: str) -> dict[str, str]:
        try:
            judge = eval_store.archive_judge_definition(judge_id)
        except EvalonStorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"id": judge.id, "name": judge.name, "status": "archived"}

    @app.post("/api/eval-runs", status_code=202)
    def create_evaluation_run(request: EvaluationRunCreate) -> dict[str, Any]:
        dataset = eval_store.get_dataset(request.dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        if _project_metadata(dataset.metadata) != request.project:
            raise HTTPException(status_code=400, detail="Dataset does not belong to the selected project")
        judges = [eval_store.get_judge_definition(judge_id) for judge_id in request.judge_ids]
        if any(judge is None for judge in judges):
            raise HTTPException(status_code=404, detail="One or more judges were not found")
        target_ref = (
            request.target_ref or dataset.metadata.get("target_ref") or ""
        ).strip()
        if not target_ref or target_ref == "—":
            raise HTTPException(status_code=400, detail="A target callable is required")
        try:
            suite_name = (request.suite_name or f"{dataset.name} evaluation").strip()
            version = eval_store.next_suite_version(request.project, suite_name)
            resolved_judges = [judge for judge in judges if judge is not None]
            suite = eval_store.create_suite(EvalSuite(
                name=suite_name,
                project=request.project,
                dataset_id=dataset.id,
                target_ref=target_ref,
                version=version,
                evaluators=[judge_definition_to_evaluator(judge) for judge in resolved_judges],
            ))
            eval_store.set_suite_judge_bindings(
                suite.id, [(judge.id, EvaluatorRole.REQUIRED) for judge in resolved_judges]
            )
            background = start_background_run(
                path, suite.id,
                options=RunOptions(concurrency=request.concurrency, run_name=request.run_name),
            )
        except (ValueError, TypeError, EvalonStorageError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"run_id": background.run_id, "pid": background.pid, "suite_id": suite.id}

    @app.get("/api/eval-runs/{run_id}")
    def evaluation_run(run_id: str) -> dict[str, Any]:
        return _run_detail_payload(eval_store, run_id)

    @app.get("/api/eval-runs/{candidate_run_id}/comparison")
    def evaluation_run_comparison(
        candidate_run_id: str,
        baseline_id: str | None = Query(default=None, min_length=1),
    ) -> dict[str, Any]:
        return _comparison_payload(eval_store, candidate_run_id, baseline_id)

    @app.post("/api/eval-runs/{run_id}/baseline")
    def set_evaluation_baseline(run_id: str) -> dict[str, Any]:
        run = eval_store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        try:
            eval_store.set_baseline(run.suite_id, run.id)
        except EvalonStorageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "state": "configured",
            "run_id": run.id,
            "suite_id": run.suite_id,
            "baseline_run_id": run.id,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Evalon's local browser API")
    parser.add_argument("database", nargs="?", default=default_db_path())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(args.database), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
