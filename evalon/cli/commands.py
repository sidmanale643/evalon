"""Workflow command handlers for the Evalon CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from evalon.cli.util import (
    ExitCode,
    _apply_suite_threshold_defaults,
    _array,
    _finalize_run_exit,
    _judge_context_fields,
    _judge_evaluator_definition,
    _judge_result_payload,
    _judge_rubric,
    _judge_to_dict,
    _object,
    _print_json,
    _print_run_summary,
    _resolve_dataset,
    _resolve_judge,
    _resolve_suite,
    _value,
    _wait_for_run,
)


def _generation_command(args: argparse.Namespace) -> ExitCode:
    """Validate generation drafts without publishing a dataset or running a suite."""
    from evalon.evals import validate_generation_draft

    if args.generate_command != "validate":
        raise ValueError(f"Unsupported generation command: {args.generate_command}")
    summary = validate_generation_draft(args.path)
    if args.json:
        _print_json(summary)
    else:
        print(
            "Generation draft is valid: "
            f"status={summary['lifecycle_status']} "
            f"cases={summary['case_count']} "
            f"coverage={summary['coverage_count']} "
            f"target={summary['target']}"
        )
    return ExitCode.OK


def _dataset_command(args: argparse.Namespace) -> ExitCode:
    from evalon.evals import (
        Dataset,
        DatasetCase,
        DatasetService,
        DatasetVersion,
        EvalStore,
    )

    store = EvalStore(args.database)
    if args.dataset_command == "create":
        dataset = store.create_dataset(
            Dataset(args.name, args.description, _object(args.metadata))
        )
        _print_json(dataset.to_dict())
        return ExitCode.OK
    if args.dataset_command == "list":
        datasets = store.list_datasets(include_archived=args.all)
        if args.json:
            _print_json([item.to_dict() for item in datasets])
        else:
            for item in datasets:
                print(
                    f"{item.id}\t{item.name}\tupdated={item.updated_at}\tarchived={bool(item.archived_at)}"
                )
        return ExitCode.OK

    if args.dataset_command == "import":
        return _dataset_import_command(store, args)

    dataset = _resolve_dataset(store, args.dataset)
    service = DatasetService(store)
    if args.dataset_command == "set-checks":
        checks = _value(args.checks)
        if not isinstance(checks, list):
            raise TypeError("--checks must be a JSON list")
        saved = service.configure_static_checks(
            dataset.id,
            checks,
            change_note=args.change_note,
        )
        _print_json({"dataset_id": dataset.id, "version": saved.version})
        return ExitCode.OK
    if args.dataset_command == "set-row-checks":
        checks = _value(args.checks)
        if not isinstance(checks, dict):
            raise TypeError("--checks must be a JSON object")
        current = store.get_dataset_version(dataset.id)
        if current is None:
            raise ValueError(f"Dataset {dataset.name!r} has no versions")
        case = next(
            (item for item in current.cases if item.case_id == args.case_id),
            None,
        )
        if case is None:
            raise ValueError(f"Case {args.case_id!r} does not exist")
        metadata = dict(case.metadata)
        metadata["static_checks"] = checks
        saved = service.edit_case(dataset.id, args.case_id, metadata=metadata)
        _print_json(
            {
                "dataset_id": dataset.id,
                "version": saved.version,
                "case_id": args.case_id,
            }
        )
        return ExitCode.OK
    if args.dataset_command == "archive":
        archived = store.archive_dataset(dataset.id)
        _print_json(archived.to_dict())
        return ExitCode.OK
    if args.dataset_command == "archive-case":
        saved = service.archive_case(dataset.id, args.case_id)
        _print_json({"dataset_id": dataset.id, "version": saved.version})
        return ExitCode.OK
    if args.dataset_command == "edit":
        changes: dict[str, Any] = {}
        for argument, field, parser in (
            (args.input, "input", _value),
            (args.expected, "expected_output", _value),
            (args.reference, "reference_output", _value),
            (args.tags, "tags", _array),
            (args.metadata, "metadata", _object),
        ):
            if argument is not None:
                changes[field] = parser(argument)
        if args.notes is not None:
            changes["notes"] = args.notes
        if not changes:
            raise ValueError("At least one case field must be provided")
        saved = service.edit_case(dataset.id, args.case_id, **changes)
        _print_json({"dataset_id": dataset.id, "version": saved.version})
        return ExitCode.OK
    version = store.get_dataset_version(dataset.id, getattr(args, "version", None))
    if args.dataset_command == "show":
        if version is None:
            raise ValueError(f"Dataset {dataset.name!r} has no versions")
        payload = {"dataset": dataset.to_dict(), "version": version.to_dict()}
        if args.json:
            _print_json(payload)
        else:
            print(f"{dataset.name} v{version.version} ({len(version.cases)} cases)")
            for case in version.cases:
                print(
                    f"{case.case_id}\ttags={','.join(case.tags)}\ttrace={case.source_trace_id or ''}"
                )
        return ExitCode.OK
    if args.dataset_command == "validate":
        if version is None:
            raise ValueError(f"Dataset {dataset.name!r} has no versions")
        DatasetVersion.from_dict(version.to_dict())
        print(
            f"valid: {dataset.id} version={version.version} cases={len(version.cases)}"
        )
        return ExitCode.OK
    if args.dataset_command == "add":
        from evalon.storage import SqliteStorage

        service = DatasetService(
            store,
            trace_storage=SqliteStorage(args.database),
        )
        if args.from_trace:
            proposal = service.propose_from_trace(args.from_trace)
            case = proposal.to_case(
                args.case_id,
                expected_output=(
                    _value(args.expected) if args.expected is not None else None
                ),
                use_trace_output_as_expected=args.use_trace_output_as_expected,
                use_trace_output_as_reference=args.use_trace_output_as_reference,
                tags=_array(args.tags),
                notes=args.notes,
                metadata=_object(args.metadata),
            )
        else:
            if args.input is None:
                raise ValueError("--input is required unless --from-trace is used")
            if args.use_trace_output_as_expected or args.use_trace_output_as_reference:
                raise ValueError("Trace-output flags require --from-trace")
            case = DatasetCase(
                case_id=args.case_id,
                input=_value(args.input),
                expected_output=(
                    _value(args.expected) if args.expected is not None else None
                ),
                reference_output=(
                    _value(args.reference) if args.reference is not None else None
                ),
                tags=_array(args.tags),
                notes=args.notes,
                metadata=_object(args.metadata),
                source_project=args.source_project,
            )
        saved = service.add_case(
            dataset.id,
            case,
            change_note=args.change_note,
        )
        _print_json(
            {
                "dataset_id": dataset.id,
                "version": saved.version,
                "case_id": args.case_id,
            }
        )
        return ExitCode.OK
    if args.dataset_command == "export":
        if version is None:
            raise ValueError(f"Dataset {dataset.name!r} has no versions")
        service.export_file(dataset.id, args.path, version=args.version)
        print(f"exported {len(version.cases)} cases to {args.path}")
        return ExitCode.OK
    if args.dataset_command == "diff":
        _print_json(
            service.diff(
                dataset.id,
                args.from_version,
                args.to_version,
            ).to_dict()
        )
        return ExitCode.OK
    raise AssertionError(f"unsupported dataset command: {args.dataset_command}")


def _dataset_import_command(store: Any, args: argparse.Namespace) -> ExitCode:
    """Import cases from a file into a named dataset or create one from the file."""
    from evalon.evals import DatasetService

    service = DatasetService(store)
    first = args.dataset_or_path
    second: Path | None = args.path
    first_path = Path(first)
    if second is None:
        if not first_path.is_file():
            raise ValueError(
                "Provide a cases file path, or DATASET PATH when targeting "
                "an existing dataset"
            )
        saved = service.import_file(
            first_path,
            name=args.name,
            replace=True,
            change_note=args.change_note,
        )
    else:
        dataset = _resolve_dataset(store, first)
        saved = service.import_file(
            second,
            dataset_id=dataset.id,
            replace=True,
            change_note=args.change_note,
        )
    _print_json(
        {
            "dataset_id": saved.dataset_id,
            "version": saved.version,
            "cases": len(saved.cases),
        }
    )
    return ExitCode.OK


def _suite_command(args: argparse.Namespace) -> ExitCode:
    from evalon.evals import (
        EvalStore,
        EvalSuite,
        EvaluatorRole,
        apply_suite_file,
        export_suite_config,
        materialize,
        write_suite_file,
    )
    from evalon.storage.eval_store import _version_sort_key

    store = EvalStore(args.database)
    if args.suite_command == "apply":
        applied = apply_suite_file(
            store,
            args.path,
            dataset_id=args.dataset,
        )
        payload = applied.to_dict()
        if args.json:
            _print_json(payload)
        else:
            if applied.created and applied.version_bumped:
                action = "versioned"
            elif applied.created:
                action = "created"
            else:
                action = "unchanged"
            print(
                f"{action}\t{applied.suite.id}\t{applied.suite.project}/"
                f"{applied.suite.name}:{applied.suite.version}\t"
                f"dataset={applied.dataset_id}\t"
                f"evaluators={len(applied.suite.evaluators)}"
            )
        return ExitCode.OK
    if args.suite_command == "create":
        dataset = _resolve_dataset(store, args.dataset)
        evaluators = []
        for catalog_id in args.catalog:
            definition, judge = materialize(catalog_id, {})
            if judge is not None:
                judge = store.create_judge_definition(judge)
                definition.configuration["judge_definition_id"] = judge.id
            evaluators.append(definition)
        if not evaluators:
            raise ValueError(
                "Pass at least one --catalog evaluator, or use suite apply with YAML"
            )
        suite = store.create_suite(
            EvalSuite(
                name=args.name,
                project=args.project,
                dataset_id=dataset.id,
                target_ref=args.target,
                version=str(args.version),
                description=args.description,
                evaluators=evaluators,
            )
        )
        payload = {
            "suite_id": suite.id,
            "name": suite.name,
            "project": suite.project,
            "version": suite.version,
            "evaluators": len(suite.evaluators),
        }
        if args.json:
            _print_json(payload)
        else:
            print(
                f"created\t{suite.id}\t{suite.project}/{suite.name}:{suite.version}\t"
                f"evaluators={len(suite.evaluators)}"
            )
        return ExitCode.OK
    if args.suite_command == "add-evaluator":
        source = _resolve_suite(store, args.suite)
        params = _parse_catalog_params(args)
        definition, judge = materialize(
            args.catalog,
            params,
            role=EvaluatorRole(args.role),
            name=args.name,
        )
        if judge is not None:
            judge = store.create_judge_definition(judge)
            definition.configuration["judge_definition_id"] = judge.id
        evaluators = [store._clone_evaluator(item) for item in source.evaluators]
        # Replace same-name evaluator if present.
        evaluators = [item for item in evaluators if item.name != definition.name]
        evaluators.append(definition)
        suite = store.publish_suite_version(
            source.id,
            evaluators=evaluators,
        )
        payload = {
            "suite_id": suite.id,
            "previous_suite_id": source.id,
            "version": suite.version,
            "evaluators": [item.name for item in suite.evaluators],
        }
        if args.json:
            _print_json(payload)
        else:
            print(
                f"versioned\t{suite.id}\t{suite.project}/{suite.name}:{suite.version}\t"
                f"from={source.version}\tadded={definition.name}"
            )
        return ExitCode.OK
    if args.suite_command == "list":
        suites = store.list_suites(
            project=args.project,
            include_archived=args.all,
        )
        if args.latest:
            latest: dict[tuple[str, str], Any] = {}
            for item in suites:
                key = (item.project, item.name)
                current = latest.get(key)
                if current is None or _version_sort_key(
                    item.version
                ) > _version_sort_key(current.version):
                    latest[key] = item
            suites = list(latest.values())
        if args.json:
            _print_json([item.to_dict() for item in suites])
        else:
            for item in suites:
                print(
                    f"{item.id}\t{item.project}/{item.name}:{item.version}\t"
                    f"dataset={item.dataset_id}\t"
                    f"target={item.target_ref}\t"
                    f"evaluators={len(item.evaluators)}"
                )
        return ExitCode.OK
    if args.suite_command == "show":
        suite = _resolve_suite(store, args.suite)
        if args.json:
            _print_json(suite.to_dict())
        else:
            print(
                f"{suite.id}\t{suite.project}/{suite.name}:{suite.version}\n"
                f"dataset={suite.dataset_id}\n"
                f"target={suite.target_ref}\n"
                f"description={suite.description or ''}"
            )
            run_opts = (suite.metadata or {}).get("run") or {}
            if run_opts:
                print(f"run={json.dumps(run_opts, sort_keys=True)}")
            for evaluator in suite.evaluators:
                print(
                    f"  {evaluator.name}:{evaluator.version}\t"
                    f"{evaluator.evaluator_type.value}\t"
                    f"role={evaluator.role.value}"
                )
        return ExitCode.OK
    if args.suite_command == "export":
        suite = _resolve_suite(store, args.suite)
        config = export_suite_config(
            store,
            suite.id,
            dataset_as=args.dataset_as,
        )
        write_suite_file(args.path, config)
        print(f"exported suite {suite.id} to {args.path}")
        return ExitCode.OK
    raise AssertionError(f"unsupported suite command: {args.suite_command}")


def _parse_catalog_params(args: argparse.Namespace) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if args.param_json:
        loaded = json.loads(args.param_json)
        if not isinstance(loaded, dict):
            raise TypeError("--param-json must be a JSON object")
        params.update(loaded)
    for item in args.param or []:
        if "=" not in item:
            raise ValueError(f"--param must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --param {item!r}")
        # Best-effort JSON scalar parse, else raw string.
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    if getattr(args, "provider", None):
        params["provider"] = args.provider
    if getattr(args, "model", None):
        params["model"] = args.model
    return params


def _trace_command(args: argparse.Namespace) -> ExitCode:
    from evalon.evals import DatasetService, EvalStore
    from evalon.storage import SqliteStorage

    storage = SqliteStorage(args.database)
    if args.trace_command == "list":
        traces = storage.query(
            project=args.project,
            status=args.status,
            limit=args.limit,
        )
        if args.json:
            _print_json(
                [
                    {
                        "id": item.get("id"),
                        "project": item.get("project"),
                        "name": item.get("name"),
                        "status": item.get("status"),
                        "started_at": item.get("started_at"),
                        "ended_at": item.get("ended_at"),
                    }
                    for item in traces
                ]
            )
        else:
            for item in traces:
                print(
                    f"{item.get('id')}\t{item.get('project')}\t"
                    f"{item.get('name')}\t{item.get('status')}\t"
                    f"started={item.get('started_at') or ''}"
                )
        return ExitCode.OK
    if args.trace_command == "show":
        trace = storage.get_trace(args.trace_id)
        if trace is None:
            raise ValueError(f"Trace {args.trace_id!r} does not exist")
        if args.json:
            _print_json(trace)
        else:
            print(
                f"{trace.get('id')}\t{trace.get('project')}/{trace.get('name')}\t"
                f"status={trace.get('status')}"
            )
            print(f"input={json.dumps(trace.get('input'), ensure_ascii=False)}")
            print(f"output={json.dumps(trace.get('output'), ensure_ascii=False)}")
            spans = trace.get("spans") or []
            print(f"spans={len(spans)}")
            for span in spans[:20]:
                print(
                    f"  {span.get('kind')}\t{span.get('name')}\t"
                    f"status={span.get('status')}"
                )
        return ExitCode.OK
    if args.trace_command == "cluster":
        from evalon.clustering import FastEmbedder, TraceClusteringService

        status = None if args.all_statuses else args.status
        result = TraceClusteringService(
            args.database,
            embedder=FastEmbedder(args.model),
        ).cluster(
            project=args.project,
            status=status,
            limit=args.limit,
            similarity_threshold=args.similarity,
            neighbors=args.neighbors,
            min_cluster_size=args.min_cluster_size,
        )
        payload = result.to_dict()
        if args.json:
            _print_json(payload)
        else:
            print(
                f"{result.project}\ttraces={result.trace_count}\t"
                f"clusters={len(result.clusters)}\tnoise={result.noise_count}\t"
                f"model={result.model}"
            )
            for cluster in result.clusters:
                print(
                    f"{cluster.id}\tsize={len(cluster.members)}\t"
                    f"representative={cluster.representative_trace_id}\t"
                    f"{cluster.label}"
                )
                for member in cluster.members:
                    marker = "*" if member.representative else " "
                    print(
                        f"  {marker} {member.trace_id}\t"
                        f"similarity={member.similarity:.3f}\t{member.trace_name}"
                    )
        return ExitCode.OK
    if args.trace_command == "capture":
        store = EvalStore(args.database)
        dataset = _resolve_dataset(store, args.dataset)
        service = DatasetService(store, trace_storage=storage)
        proposal = service.propose_from_trace(args.trace_id)
        case = proposal.to_case(
            args.case_id,
            expected_output=(
                _value(args.expected) if args.expected is not None else None
            ),
            use_trace_output_as_expected=args.use_trace_output_as_expected,
            use_trace_output_as_reference=args.use_trace_output_as_reference,
            tags=_array(args.tags),
            notes=args.notes,
            metadata=_object(args.metadata),
        )
        saved = service.add_case(
            dataset.id,
            case,
            change_note=args.change_note or f"Capture {args.trace_id}",
        )
        _print_json(
            {
                "dataset_id": dataset.id,
                "version": saved.version,
                "case_id": args.case_id,
                "source_trace_id": args.trace_id,
            }
        )
        return ExitCode.OK
    raise AssertionError(f"unsupported trace command: {args.trace_command}")


def _run_suite_command(args: argparse.Namespace) -> ExitCode:
    """Apply a suite file when needed, then execute like `eval run`."""
    from evalon.evals import EvalStore, apply_suite_file

    store = EvalStore(args.database)
    suite_ref = args.suite
    path = Path(suite_ref)
    if path.suffix.lower() in {".yaml", ".yml", ".json"} and path.is_file():
        applied = apply_suite_file(
            store,
            path,
            dataset_id=args.dataset,
        )
        suite_id = applied.suite.id
        if args.apply_only:
            _print_json(applied.to_dict())
            return ExitCode.OK
    else:
        if args.apply_only:
            raise ValueError("--apply-only requires a suite YAML/JSON file")
        suite_id = _resolve_suite(store, suite_ref).id

    # Reuse eval-run machinery with a synthetic namespace.
    args.suite = suite_id
    args.eval_command = "run"
    return _evaluation_command(args)


def _judge_command(args: argparse.Namespace) -> ExitCode:
    from evalon.evals import (
        DynamicEvaluationService,
        EvalStore,
        EvaluatorRole,
        JudgeConfig,
        catalog_entry_to_dict,
        list_catalog,
        test_judge,
    )

    store = EvalStore(args.database)
    if args.judge_command == "catalog":
        entries = list_catalog(evaluator_type=args.catalog_type)
        if args.json:
            _print_json([catalog_entry_to_dict(item) for item in entries])
        else:
            for item in entries:
                print(
                    f"{item.id}\t{item.evaluator_type.value}\t{item.name}\t"
                    f"{item.description}"
                )
                for spec in item.parameters:
                    required = "required" if spec.required else "optional"
                    print(
                        f"  - {spec.name} ({spec.kind}, {required})"
                        + (f": {spec.description}" if spec.description else "")
                    )
        return ExitCode.OK
    if args.judge_command == "create":
        from evalon.evals import JudgeDefinition

        context_fields = _judge_context_fields(args)
        definition = store.create_judge_definition(
            JudgeDefinition(
                name=args.name,
                provider=args.provider,
                model=args.model,
                rubric=_judge_rubric(args) or "",
                **(
                    {"included_context_fields": context_fields}
                    if context_fields is not None
                    else {}
                ),
                temperature=args.temperature,
                timeout_seconds=args.timeout_seconds,
                base_url=args.base_url,
                max_retries=args.max_retries,
                retry_delay_seconds=args.retry_delay_seconds,
            )
        )
        _print_json(
            {
                "judge_id": definition.id,
                "name": definition.name,
                "version": definition.version,
                "next": f"evalon --database {args.database} judge test {definition.id}",
            }
        )
        return ExitCode.OK

    if args.judge_command == "list":
        judges = store.list_judge_definitions()
        if args.json:
            _print_json([_judge_to_dict(item) for item in judges])
        else:
            for item in judges:
                print(
                    f"{item.id}\t{item.name}:{item.version}\t"
                    f"{item.provider}/{item.model}"
                )
        return ExitCode.OK

    definition = _resolve_judge(store, args.judge)
    if args.judge_command == "update":
        changes = {
            name: value
            for name, value in (
                ("name", args.name),
                ("provider", args.provider),
                ("model", args.model),
                ("rubric", _judge_rubric(args)),
                ("base_url", getattr(args, "base_url", None)),
                ("temperature", getattr(args, "temperature", None)),
                ("timeout_seconds", getattr(args, "timeout_seconds", None)),
                ("max_retries", getattr(args, "max_retries", None)),
                (
                    "retry_delay_seconds",
                    getattr(args, "retry_delay_seconds", None),
                ),
                ("included_context_fields", _judge_context_fields(args)),
            )
            if value is not None
        }
        updated = store.create_judge_version(definition.id, **changes)
        _print_json(
            {
                "judge_id": updated.id,
                "name": updated.name,
                "version": updated.version,
                "previous_version": definition.version,
            }
        )
        return ExitCode.OK
    if args.judge_command == "attach":
        suite = _resolve_suite(store, args.suite)
        store.bind_judge_to_suite(
            suite.id,
            definition.id,
            role=EvaluatorRole(args.role),
        )
        _print_json(
            {
                "judge_id": definition.id,
                "suite_id": suite.id,
                "role": args.role,
            }
        )
        return ExitCode.OK
    if args.judge_command == "detach":
        suite = _resolve_suite(store, args.suite)
        store.unbind_judge_from_suite(suite.id, definition.id)
        _print_json({"judge_id": definition.id, "suite_id": suite.id})
        return ExitCode.OK

    evaluator = _judge_evaluator_definition(definition)
    if args.judge_command == "show":
        _print_json(_judge_to_dict(definition))
        return ExitCode.OK
    if args.judge_command == "validate":
        JudgeConfig.from_definition(evaluator)
        print(f"valid: {definition.id} {definition.name}:{definition.version}")
        return ExitCode.OK
    if args.judge_command == "test":
        from evalon.observe.client import EvalonClient
        from evalon.storage import SqliteStorage

        client = EvalonClient(
            project="evalon-judge-test",
            output=args.database,
            storage=SqliteStorage(args.database),
            metadata={"evaluation_role": "judge_test"},
        )
        result = asyncio.run(
            test_judge(
                evaluator,
                case_input=_value(args.input),
                candidate_output=_value(args.output),
                expected_output=(
                    _value(args.expected) if args.expected is not None else None
                ),
                evalon_client=client,
            )
        )
        _print_json(_judge_result_payload(result))
        return (
            ExitCode.EVALUATION
            if result.evaluator_error or result.passed is False
            else ExitCode.OK
        )
    if args.judge_command == "run":
        outcome = asyncio.run(
            DynamicEvaluationService(store).evaluate_trace(
                args.trace,
                [evaluator],
                force=args.force,
            )
        )
        _print_json(
            {
                "run_id": outcome.run_id,
                "source_trace_id": outcome.source_trace_id,
                "result_ids": outcome.result_ids,
                "next": f"evalon --database {args.database} eval show {outcome.run_id}",
            }
        )
        return ExitCode.OK
    raise AssertionError(f"unsupported judge command: {args.judge_command}")


def _evaluation_command(args: argparse.Namespace) -> ExitCode:
    from evalon.evals import (
        DynamicEvaluationService,
        EvalStore,
        EvaluationRunner,
        EvaluationStatus,
        EvaluatorType,
        RunOptions,
        start_background_run,
    )

    store = EvalStore(args.database)
    if args.eval_command == "run":
        suite = _resolve_suite(store, args.suite)
        _apply_suite_threshold_defaults(args, suite)
        for name, value in (
            ("--min-pass-rate", args.min_pass_rate),
            ("--max-regression", args.max_regression),
        ):
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name, value in (
            ("--max-cost", args.max_cost),
            ("--max-latency-ms", args.max_latency_ms),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")
        if args.max_regression is not None and not args.baseline:
            raise ValueError("--max-regression requires --baseline RUN_ID")
        timeout = getattr(args, "candidate_timeout_seconds", None)
        if timeout is not None and timeout <= 0:
            raise ValueError("--timeout-seconds must be positive")
        options = RunOptions(
            concurrency=args.concurrency,
            case_ids=set(args.case),
            tags=set(args.tag),
            evaluator_types={EvaluatorType(value) for value in args.evaluator_type},
            static_only=args.static_only,
            run_name=args.name,
            baseline_run_id=args.baseline,
            candidate_timeout_seconds=timeout,
        )
        if args.background:
            background = start_background_run(
                args.database,
                suite.id,
                options=options,
            )
            next_cmd = (
                f"evalon --database {args.database} "
                f"eval show {background.run_id} --wait"
            )
            thresholds = []
            if args.min_pass_rate is not None:
                thresholds.append(f"--min-pass-rate {args.min_pass_rate}")
            if args.max_regression is not None:
                thresholds.append(f"--max-regression {args.max_regression}")
                if args.baseline:
                    thresholds.append(f"--baseline {args.baseline}")
            if args.max_cost is not None:
                thresholds.append(f"--max-cost {args.max_cost}")
            if args.max_latency_ms is not None:
                thresholds.append(f"--max-latency-ms {args.max_latency_ms}")
            if thresholds:
                next_cmd = f"{next_cmd} {' '.join(thresholds)}"
            _print_json(
                {
                    "run_id": background.run_id,
                    "worker_pid": background.pid,
                    "next": next_cmd,
                    "note": (
                        "Background runs return before thresholds are checked; "
                        "use eval show --wait with the same threshold flags"
                    ),
                }
            )
            return ExitCode.OK

        def progress(run: Any, case: Any) -> None:
            if case is not None:
                print(
                    f"{run.id} {case.case_id} {case.status.value}",
                    file=sys.stderr,
                )

        run = asyncio.run(
            EvaluationRunner(store, progress=progress).run(
                suite.id,
                options=options,
            )
        )
        if args.json:
            _print_json(run.to_dict())
        else:
            _print_run_summary(run)
        return _finalize_run_exit(run, args)
    if args.eval_command == "list":
        runs = store.list_runs(
            project=args.project,
            suite_id=args.suite,
            dataset_id=args.dataset,
            status=args.status,
            limit=args.limit,
        )
        if args.json:
            _print_json([run.to_dict() for run in runs])
        else:
            for run in runs:
                print(
                    f"{run.id}\t{run.status.value}\t{run.project}\t"
                    f"score={run.aggregate_score}\tcases={len(run.case_runs)}"
                )
        return ExitCode.OK
    if args.eval_command == "show":
        run = store.get_run(args.run_id)
        if run is None:
            raise ValueError(f"Eval run {args.run_id!r} does not exist")
        if args.wait:
            run = _wait_for_run(
                store,
                args.run_id,
                interval=args.wait_interval,
                timeout=args.wait_timeout,
            )
        if args.json:
            _print_json(run.to_dict())
        else:
            _print_run_summary(run)
        # Only enforce thresholds when at least one is provided.
        if any(
            getattr(args, name, None) is not None
            for name in (
                "min_pass_rate",
                "max_regression",
                "max_cost",
                "max_latency_ms",
            )
        ):
            if args.max_regression is not None and not args.baseline:
                # Allow baseline from the run itself when present.
                if run.baseline_run_id:
                    args.baseline = run.baseline_run_id
                else:
                    raise ValueError(
                        "--max-regression requires --baseline RUN_ID "
                        "(or a run that already has baseline_run_id)"
                    )
            return _finalize_run_exit(run, args)
        return ExitCode.OK
    if args.eval_command == "rerun":
        run = asyncio.run(
            EvaluationRunner(store).rerun(
                args.run_id,
                concurrency=args.concurrency,
            )
        )
        if args.json:
            _print_json(run.to_dict())
        else:
            _print_run_summary(run)
        return (
            ExitCode.OK
            if run.status is EvaluationStatus.PASSED
            else ExitCode.EVALUATION
        )
    if args.eval_command == "watch":
        suite = _resolve_suite(store, args.suite)
        service = DynamicEvaluationService(store)
        if args.once:
            outcomes = asyncio.run(
                service.watch_once(
                    args.project,
                    suite.evaluators,
                    sample_percent=args.sample_percent,
                )
            )
            _print_json(
                [
                    {
                        "run_id": item.run_id,
                        "source_trace_id": item.source_trace_id,
                    }
                    for item in outcomes
                ]
            )
            return ExitCode.OK
        try:
            asyncio.run(
                service.watch(
                    args.project,
                    suite.evaluators,
                    sample_percent=args.sample_percent,
                    interval_seconds=args.interval,
                )
            )
        except KeyboardInterrupt:
            return ExitCode.OK
        return ExitCode.OK
    if args.eval_command == "baseline":
        run = store.get_run(args.run_id)
        if run is None:
            raise ValueError(f"Eval run {args.run_id!r} does not exist")
        store.set_baseline(run.suite_id, run.id)
        _print_json({"suite_id": run.suite_id, "baseline_run_id": run.id})
        return ExitCode.OK
    if args.eval_command == "validate":
        issues = store.validate_storage()
        _print_json({"valid": not issues, "issues": issues})
        return ExitCode.OK if not issues else ExitCode.STORAGE
    raise AssertionError(f"unsupported eval command: {args.eval_command}")


def _compare_command(args: argparse.Namespace) -> ExitCode:
    from evalon.evals import EvalStore
    from evalon.evals.comparison import compare_runs, comparison_to_dict

    store = EvalStore(args.database)
    baseline, candidate = (
        store.get_run(args.baseline_run_id),
        store.get_run(args.candidate_run_id),
    )
    if baseline is None or candidate is None:
        raise ValueError("Both run IDs must exist")
    payload = comparison_to_dict(compare_runs(baseline, candidate))
    if args.regressions_only:
        payload["cases"] = [
            item
            for item in payload["cases"]
            if item["change"] in {"regressed", "newly_failing"}
        ]
    if args.json:
        _print_json(payload)
    else:
        print(f"pass-rate delta: {payload['pass_rate_delta']:+.2%}")
        for item in payload["cases"]:
            print(f"{item['change']}\t{item['case_id']}")
    return ExitCode.OK


def _export_run_command(args: argparse.Namespace) -> ExitCode:
    from evalon.evals import EvalStore
    from evalon.evals.reporting import export_run

    run = EvalStore(args.database).get_run(args.run_id)
    if run is None:
        raise ValueError(f"Eval run {args.run_id!r} does not exist")
    rendered = export_run(run, args.format)
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
        print(f"exported run {run.id} to {args.output}")
    else:
        print(rendered, end="")
    return ExitCode.OK
