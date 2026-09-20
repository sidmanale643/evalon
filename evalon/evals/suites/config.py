"""Load and apply declarative suite configuration from YAML or JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalon.common.errors import EvalonStorageError
from evalon.evals.catalog import materialize
from evalon.evals.datasets.service import DatasetService, normalize_case_dict
from evalon.evals.evaluators import validate_evaluator_definition
from evalon.evals.models import (
    Dataset,
    EvalSuite,
    EvaluatorDefinition,
    EvaluatorRole,
    EvaluatorType,
    JudgeDefinition,
)
from evalon.storage.eval_store import EvalStore


@dataclass(slots=True)
class AppliedSuite:
    """Result of loading a suite file into the evaluation store."""

    suite: EvalSuite
    dataset_id: str
    created: bool
    version_bumped: bool = False
    previous_suite_id: str | None = None
    judge_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite.id,
            "name": self.suite.name,
            "project": self.suite.project,
            "version": self.suite.version,
            "dataset_id": self.dataset_id,
            "target_ref": self.suite.target_ref,
            "evaluators": len(self.suite.evaluators),
            "judge_ids": list(self.judge_ids),
            "created": self.created,
            "version_bumped": self.version_bumped,
            "previous_suite_id": self.previous_suite_id,
        }


# Keys stored under suite.metadata["run"] (and top-level aliases).
_RUN_OPTION_KEYS = (
    "candidate_timeout_seconds",
    "concurrency",
    "pythonpath",
    "working_directory",
    "min_pass_rate",
    "max_cost",
    "max_latency_ms",
    "max_regression",
)


def load_suite_file(path: str | Path) -> dict[str, Any]:
    """Read a suite configuration file (.yaml, .yml, or .json)."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Suite file not found: {source}")
    suffix = source.suffix.lower()
    text = source.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("YAML support requires PyYAML") from exc
        loaded = yaml.safe_load(text)
    elif suffix == ".json":
        loaded = json.loads(text)
    else:
        raise ValueError("Suite files must use .yaml, .yml, or .json")
    if not isinstance(loaded, dict):
        raise TypeError("Suite configuration must be a mapping/object")
    return loaded


def apply_suite_file(
    store: EvalStore,
    path: str | Path,
    *,
    dataset_id: str | None = None,
) -> AppliedSuite:
    """Materialize a suite file into the store (create or update by identity)."""
    source = Path(path).resolve()
    config = load_suite_file(source)
    return apply_suite_config(
        store,
        config,
        base_dir=source.parent,
        dataset_id=dataset_id,
    )


def apply_suite_config(
    store: EvalStore,
    config: dict[str, Any],
    *,
    base_dir: Path | None = None,
    dataset_id: str | None = None,
) -> AppliedSuite:
    """Create an immutable suite version from a declarative configuration.

    If ``project``/``name``/``version`` already exists with identical content,
    the existing suite is returned. If it exists with different content, a new
    version is published (version auto-bumped) so historical runs stay valid.
    """
    base = (base_dir or Path.cwd()).resolve()
    name = _require_text(config.get("name"), "name")
    project = _require_text(config.get("project"), "project")
    target_ref = _require_text(
        config.get("target") or config.get("target_ref"),
        "target",
    )
    requested_version = str(config.get("version") or "1")
    description = config.get("description")
    if description is not None and not isinstance(description, str):
        raise TypeError("description must be a string when provided")
    metadata = _build_suite_metadata(config, base_dir=base)

    resolved_dataset_id = _resolve_dataset(
        store,
        config,
        base_dir=base,
        dataset_id=dataset_id,
    )
    evaluators, judges, bindings = _materialize_evaluators(config)

    judge_ids: list[str] = []
    id_remap: dict[str, str] = {}
    for judge in judges:
        persisted = _persist_judge(store, judge)
        judge_ids.append(persisted.id)
        if persisted.id != judge.id:
            id_remap[judge.id] = persisted.id
    if id_remap:
        evaluators = [_remap_judge_ids(item, id_remap) for item in evaluators]

    desired = EvalSuite(
        name=name,
        project=project,
        dataset_id=resolved_dataset_id,
        target_ref=target_ref,
        version=requested_version,
        description=description,
        metadata=metadata,
        evaluators=evaluators,
    )

    existing = store.find_suite(project=project, name=name, version=requested_version)
    if existing is not None and suites_content_equal(existing, desired):
        # Ensure bindings match desired set when content already equal.
        if bindings:
            # Bindings only for external judge ids not embedded in evaluators.
            store.set_suite_judge_bindings(existing.id, bindings)
            refreshed = store.get_suite(existing.id) or existing
        else:
            refreshed = existing
        return AppliedSuite(
            suite=refreshed,
            dataset_id=resolved_dataset_id,
            created=False,
            version_bumped=False,
            previous_suite_id=None,
            judge_ids=judge_ids,
        )

    version_bumped = False
    previous_id: str | None = None
    publish_version = requested_version
    if existing is not None:
        # Requested version is taken with different content → immutable bump.
        previous_id = existing.id
        publish_version = store.next_suite_version(project, name)
        version_bumped = True
    else:
        # If requested version is free but another version has same content,
        # reuse that version instead of creating a duplicate definition.
        latest = store.find_suite(project=project, name=name)
        if latest is not None and suites_content_equal(latest, desired):
            return AppliedSuite(
                suite=latest,
                dataset_id=resolved_dataset_id,
                created=False,
                version_bumped=False,
                previous_suite_id=None,
                judge_ids=judge_ids,
            )
        # Collision only if requested version already exists (handled above).
        # If free, create at requested version.

    desired.version = publish_version
    # Fresh evaluator IDs for the new row.
    desired.evaluators = [store._clone_evaluator(item) for item in desired.evaluators]
    suite = store.create_suite(desired)
    if bindings:
        store.set_suite_judge_bindings(suite.id, bindings)
    suite = store.get_suite(suite.id)
    if suite is None:
        raise EvalonStorageError("Suite disappeared after apply")
    return AppliedSuite(
        suite=suite,
        dataset_id=resolved_dataset_id,
        created=True,
        version_bumped=version_bumped,
        previous_suite_id=previous_id,
        judge_ids=judge_ids,
    )


def suites_content_equal(left: EvalSuite, right: EvalSuite) -> bool:
    """Compare suite definitions ignoring identity and timestamps."""
    return suite_content_fingerprint(left) == suite_content_fingerprint(right)


def suite_content_fingerprint(suite: EvalSuite) -> dict[str, Any]:
    """Stable content document for immutable suite equality checks."""
    evaluators = [
        {
            "name": item.name,
            "version": item.version,
            "evaluator_type": (
                item.evaluator_type.value
                if hasattr(item.evaluator_type, "value")
                else str(item.evaluator_type)
            ),
            "role": (
                item.role.value if hasattr(item.role, "value") else str(item.role)
            ),
            "score_min": item.score_min,
            "score_max": item.score_max,
            "pass_threshold": item.pass_threshold,
            "configuration": _strip_ephemeral_config(item.configuration),
        }
        for item in suite.evaluators
    ]
    evaluators.sort(key=lambda item: (item["name"], item["version"]))
    return {
        "project": suite.project,
        "name": suite.name,
        "dataset_id": suite.dataset_id,
        "target_ref": suite.target_ref,
        "description": suite.description,
        "metadata": suite.metadata or {},
        "evaluators": evaluators,
    }


def extract_run_options(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Read suite-level default run options from suite metadata."""
    if not metadata:
        return {}
    run = dict(metadata.get("run") or {})
    # Legacy top-level timeout key.
    if (
        "candidate_timeout_seconds" in metadata
        and "candidate_timeout_seconds" not in run
    ):
        run["candidate_timeout_seconds"] = metadata["candidate_timeout_seconds"]
    return {
        key: run[key] for key in _RUN_OPTION_KEYS if key in run and run[key] is not None
    }


def _build_suite_metadata(config: dict[str, Any], *, base_dir: Path) -> dict[str, Any]:
    metadata = dict(config.get("metadata") or {})
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a mapping when provided")
    run: dict[str, Any] = {}
    if isinstance(metadata.get("run"), dict):
        run.update(metadata["run"])
    if isinstance(config.get("run"), dict):
        run.update(config["run"])
    for key in _RUN_OPTION_KEYS:
        if key in config and config[key] is not None:
            run[key] = config[key]
    if run:
        # Normalize pythonpath relative to suite file directory.
        if "pythonpath" in run:
            paths = run["pythonpath"]
            if isinstance(paths, str):
                paths = [paths]
            if not isinstance(paths, list):
                raise TypeError("run.pythonpath must be a string or list of strings")
            resolved: list[str] = []
            for item in paths:
                path = Path(str(item))
                if not path.is_absolute():
                    path = (base_dir / path).resolve()
                resolved.append(str(path))
            run["pythonpath"] = resolved
        if "working_directory" in run and run["working_directory"] is not None:
            wd = Path(str(run["working_directory"]))
            if not wd.is_absolute():
                wd = (base_dir / wd).resolve()
            run["working_directory"] = str(wd)
        for numeric in (
            "candidate_timeout_seconds",
            "concurrency",
            "min_pass_rate",
            "max_cost",
            "max_latency_ms",
            "max_regression",
        ):
            if numeric in run and run[numeric] is not None:
                run[numeric] = (
                    float(run[numeric])
                    if numeric != "concurrency"
                    else int(run[numeric])
                )
        metadata["run"] = run
        # Keep top-level timeout for backward compatibility with older runners.
        if "candidate_timeout_seconds" in run:
            metadata["candidate_timeout_seconds"] = run["candidate_timeout_seconds"]
    return metadata


def _strip_ephemeral_config(configuration: dict[str, Any]) -> dict[str, Any]:
    payload = dict(configuration or {})
    payload.pop("judge_definition_id", None)
    return payload


def _resolve_dataset(
    store: EvalStore,
    config: dict[str, Any],
    *,
    base_dir: Path,
    dataset_id: str | None,
) -> str:
    if dataset_id:
        dataset = store.get_dataset(dataset_id)
        if dataset is None:
            for item in store.list_datasets(include_archived=True):
                if item.name == dataset_id:
                    return item.id
            raise ValueError(f"Dataset {dataset_id!r} does not exist")
        return dataset.id

    if config.get("dataset_file"):
        path = Path(str(config["dataset_file"]))
        if not path.is_absolute():
            path = base_dir / path
        service = DatasetService(store)
        # Prefer explicit suite dataset name, else the file's dataset.name, else stem.
        explicit_name = config.get("dataset")
        version = service.import_file(
            path,
            name=str(explicit_name) if isinstance(explicit_name, str) else None,
            replace=True,
        )
        return version.dataset_id

    if config.get("dataset"):
        ref = config["dataset"]
        if isinstance(ref, dict):
            return _import_inline_dataset(store, ref, base_dir=base_dir)
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("dataset must be a name, id, or mapping")
        dataset = store.get_dataset(ref)
        if dataset is not None:
            return dataset.id
        for item in store.list_datasets(include_archived=True):
            if item.name == ref:
                return item.id
        # Treat as path relative to the suite file when it looks like a file.
        candidate = Path(ref)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        if candidate.is_file():
            service = DatasetService(store)
            version = service.import_file(
                candidate,
                name=None,
                replace=True,
            )
            return version.dataset_id
        raise ValueError(
            f"Dataset {ref!r} does not exist; create it or set dataset_file"
        )

    if "cases" in config:
        return _import_inline_dataset(
            store,
            {
                "name": str(config.get("name") or "suite-dataset"),
                "cases": config["cases"],
                "static_checks": config.get("static_checks"),
            },
            base_dir=base_dir,
        )

    raise ValueError(
        "Suite configuration requires dataset, dataset_file, or inline cases"
    )


def _import_inline_dataset(
    store: EvalStore,
    payload: dict[str, Any],
    *,
    base_dir: Path,
) -> str:
    name = str(payload.get("name") or "suite-dataset")
    if payload.get("file"):
        path = Path(str(payload["file"]))
        if not path.is_absolute():
            path = base_dir / path
        version = DatasetService(store).import_file(path, name=name, replace=True)
        return version.dataset_id
    cases_raw = payload.get("cases")
    if not isinstance(cases_raw, list):
        raise TypeError("inline dataset requires a cases list or file")
    cases = [normalize_case_dict(item) for item in cases_raw]
    existing = None
    for item in store.list_datasets(include_archived=False):
        if item.name == name:
            existing = item
            break
    if existing is None:
        existing = store.create_dataset(
            Dataset(
                name=name,
                description=payload.get("description"),
                metadata=payload.get("metadata") or {},
            )
        )
    current = store.get_dataset_version(existing.id)
    version_metadata = None
    if payload.get("static_checks") is not None:
        version_metadata = dict(current.metadata if current is not None else {})
        version_metadata["static_checks"] = payload["static_checks"]
    version = DatasetService(store).replace_cases(
        existing.id,
        cases,
        change_note="Suite inline dataset",
        version_metadata=version_metadata,
    )
    return version.dataset_id


def _materialize_evaluators(
    config: dict[str, Any],
) -> tuple[
    list[EvaluatorDefinition], list[JudgeDefinition], list[tuple[str, EvaluatorRole]]
]:
    evaluators: list[EvaluatorDefinition] = []
    judges: list[JudgeDefinition] = []
    bindings: list[tuple[str, EvaluatorRole]] = []

    raw_evaluators = config.get("evaluators") or []
    if not isinstance(raw_evaluators, list):
        raise TypeError("evaluators must be a list")
    for index, item in enumerate(raw_evaluators):
        if not isinstance(item, dict):
            raise TypeError(f"evaluators[{index}] must be a mapping")
        role = _role(item.get("role", "required"))
        name = item.get("name")
        if "catalog" in item:
            catalog_id = str(item["catalog"])
            params = item.get("params") or item.get("parameters") or {}
            if not isinstance(params, dict):
                raise TypeError(f"evaluators[{index}].params must be a mapping")
            definition, judge = materialize(
                catalog_id,
                params,
                role=role,
                name=str(name) if name else None,
            )
            evaluators.append(definition)
            if judge is not None:
                judges.append(judge)
            continue
        evaluator_type = item.get("type") or item.get("evaluator_type")
        if not evaluator_type:
            raise ValueError(f"evaluators[{index}] requires catalog or type")
        kind = EvaluatorType(str(evaluator_type))
        configuration = dict(item.get("configuration") or item.get("config") or {})
        if kind is EvaluatorType.STATIC and "type" not in configuration:
            static_type = item.get("static_type")
            if static_type:
                configuration["type"] = static_type
        definition = EvaluatorDefinition(
            name=str(name or f"evaluator-{index + 1}"),
            version=str(item.get("version") or "1"),
            evaluator_type=kind,
            role=role,
            configuration=configuration,
            pass_threshold=float(item.get("pass_threshold", 1.0)),
            score_min=float(item.get("score_min", 0.0)),
            score_max=float(item.get("score_max", 1.0)),
        )
        if kind is EvaluatorType.STATIC:
            validate_evaluator_definition(definition)
        elif kind is EvaluatorType.PYTHON:
            callable_ref = definition.configuration.get("callable")
            if not isinstance(callable_ref, str) or ":" not in callable_ref:
                raise ValueError(
                    f"evaluators[{index}] python type requires "
                    "configuration.callable as module:attribute"
                )
        elif kind is EvaluatorType.LLM_JUDGE:
            for key in ("provider", "model", "rubric"):
                if key not in definition.configuration:
                    raise ValueError(
                        f"evaluators[{index}] llm_judge requires configuration.{key}"
                    )
        evaluators.append(definition)

    raw_judges = config.get("judges") or []
    if not isinstance(raw_judges, list):
        raise TypeError("judges must be a list")
    for index, item in enumerate(raw_judges):
        if not isinstance(item, dict):
            raise TypeError(f"judges[{index}] must be a mapping")
        role = _role(item.get("role", "required"))
        if "catalog" in item:
            params = item.get("params") or item.get("parameters") or {}
            if not isinstance(params, dict):
                raise TypeError(f"judges[{index}].params must be a mapping")
            definition, judge = materialize(
                str(item["catalog"]),
                params,
                role=role,
                name=str(item["name"]) if item.get("name") else None,
            )
            if judge is None:
                raise ValueError(
                    f"judges[{index}] catalog {item['catalog']!r} is not an LLM judge"
                )
            judges.append(judge)
            evaluators.append(definition)
            continue
        if item.get("id"):
            # Bind an already-persisted judge by id after suite create.
            bindings.append((str(item["id"]), role))
            continue
        rubric = item.get("rubric")
        if item.get("rubric_file"):
            rubric = Path(str(item["rubric_file"])).read_text(encoding="utf-8")
        judge = JudgeDefinition(
            name=_require_text(item.get("name"), f"judges[{index}].name"),
            provider=_require_text(item.get("provider"), f"judges[{index}].provider"),
            model=_require_text(item.get("model"), f"judges[{index}].model"),
            rubric=_require_text(rubric, f"judges[{index}].rubric"),
            version=str(item.get("version") or "1"),
            temperature=float(item.get("temperature", 0.0)),
            timeout_seconds=(
                float(item["timeout_seconds"])
                if item.get("timeout_seconds") is not None
                else None
            ),
            base_url=item.get("base_url"),
            max_retries=int(item.get("max_retries", 2)),
            retry_delay_seconds=float(item.get("retry_delay_seconds", 0.25)),
            included_context_fields=list(
                item.get("included_context_fields")
                or ["case_input", "candidate_output", "expected_output"]
            ),
            metadata=item.get("metadata") or {},
        )
        from evalon.evals.catalog import judge_definition_to_evaluator

        judges.append(judge)
        evaluators.append(judge_definition_to_evaluator(judge, role=role))

    if not evaluators and not bindings:
        raise ValueError("Suite configuration requires at least one evaluator or judge")
    return evaluators, judges, bindings


def _persist_judge(store: EvalStore, judge: JudgeDefinition) -> JudgeDefinition:
    """Insert a judge, or reuse/version an existing name+version row."""
    matches = [
        item
        for item in store.list_judge_definitions(include_archived=True)
        if item.name == judge.name
    ]
    exact = next((item for item in matches if item.version == judge.version), None)
    if exact is not None:
        if _judge_equivalent(exact, judge):
            return exact
        return store.create_judge_version(
            exact.id,
            provider=judge.provider,
            model=judge.model,
            rubric=judge.rubric,
            temperature=judge.temperature,
            timeout_seconds=judge.timeout_seconds,
            base_url=judge.base_url,
            max_retries=judge.max_retries,
            retry_delay_seconds=judge.retry_delay_seconds,
            included_context_fields=list(judge.included_context_fields),
            metadata=judge.metadata,
        )
    try:
        return store.create_judge_definition(judge)
    except EvalonStorageError:
        # Race or version collision: fall back to latest name match.
        if not matches:
            raise
        latest = matches[0]
        return store.create_judge_version(
            latest.id,
            provider=judge.provider,
            model=judge.model,
            rubric=judge.rubric,
            temperature=judge.temperature,
            timeout_seconds=judge.timeout_seconds,
            base_url=judge.base_url,
            max_retries=judge.max_retries,
            retry_delay_seconds=judge.retry_delay_seconds,
            included_context_fields=list(judge.included_context_fields),
            metadata=judge.metadata,
        )


def _judge_equivalent(left: JudgeDefinition, right: JudgeDefinition) -> bool:
    return (
        left.provider == right.provider
        and left.model == right.model
        and left.rubric == right.rubric
        and left.temperature == right.temperature
        and left.timeout_seconds == right.timeout_seconds
        and left.base_url == right.base_url
        and left.max_retries == right.max_retries
        and left.retry_delay_seconds == right.retry_delay_seconds
        and list(left.included_context_fields) == list(right.included_context_fields)
    )


def _remap_judge_ids(
    evaluator: EvaluatorDefinition,
    id_remap: dict[str, str],
) -> EvaluatorDefinition:
    config = dict(evaluator.configuration)
    judge_id = config.get("judge_definition_id")
    if isinstance(judge_id, str) and judge_id in id_remap:
        config["judge_definition_id"] = id_remap[judge_id]
    return EvaluatorDefinition(
        id=evaluator.id,
        name=evaluator.name,
        version=evaluator.version,
        evaluator_type=evaluator.evaluator_type,
        role=evaluator.role,
        score_min=evaluator.score_min,
        score_max=evaluator.score_max,
        pass_threshold=evaluator.pass_threshold,
        configuration=config,
        created_at=evaluator.created_at,
    )


def export_suite_config(
    store: EvalStore,
    suite_id: str,
    *,
    dataset_as: str = "name",
) -> dict[str, Any]:
    """Build a declarative suite document suitable for YAML/JSON export."""
    suite = store.get_suite(suite_id)
    if suite is None:
        raise EvalonStorageError(f"Eval suite {suite_id!r} does not exist")
    dataset = store.get_dataset(suite.dataset_id)
    if dataset is None:
        raise EvalonStorageError(f"Dataset {suite.dataset_id!r} does not exist")
    dataset_ref = dataset.name if dataset_as == "name" else dataset.id
    payload: dict[str, Any] = {
        "name": suite.name,
        "project": suite.project,
        "version": suite.version,
        "target": suite.target_ref,
        "dataset": dataset_ref,
    }
    if suite.description:
        payload["description"] = suite.description
    metadata = dict(suite.metadata or {})
    run = extract_run_options(metadata)
    if run:
        payload["run"] = run
    # Drop run/timeout keys from free-form metadata export.
    metadata.pop("run", None)
    metadata.pop("candidate_timeout_seconds", None)
    if metadata:
        payload["metadata"] = metadata
    payload["evaluators"] = [_evaluator_to_config(item) for item in suite.evaluators]
    return payload


def write_suite_file(path: str | Path, config: dict[str, Any]) -> Path:
    """Write a suite configuration document to YAML or JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("YAML support requires PyYAML") from exc
        destination.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    elif suffix == ".json":
        destination.write_text(
            json.dumps(config, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    else:
        raise ValueError("Suite export path must end in .yaml, .yml, or .json")
    return destination


def _evaluator_to_config(evaluator: EvaluatorDefinition) -> dict[str, Any]:
    """Serialize one evaluator definition into suite-file shape."""
    config = dict(evaluator.configuration or {})
    role = (
        evaluator.role.value
        if hasattr(evaluator.role, "value")
        else str(evaluator.role)
    )
    base: dict[str, Any] = {
        "name": evaluator.name,
        "version": evaluator.version,
        "role": role,
    }
    if evaluator.evaluator_type is EvaluatorType.STATIC:
        catalog_id = f"static.{config.get('type')}" if config.get("type") else None
        from evalon.evals.catalog import get_entry

        if catalog_id:
            try:
                get_entry(catalog_id)
                params = {k: v for k, v in config.items() if k != "type"}
                entry: dict[str, Any] = {"catalog": catalog_id, **base}
                if params:
                    entry["params"] = params
                return entry
            except ValueError:
                pass
        return {
            **base,
            "type": "static",
            "configuration": config,
        }
    if evaluator.evaluator_type is EvaluatorType.PYTHON:
        return {
            **base,
            "type": "python",
            "configuration": config,
        }
    # LLM judge: prefer catalog preset when recorded.
    preset = None
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        preset = metadata.get("catalog_preset")
    if isinstance(preset, str) and preset.startswith("llm."):
        params = {
            key: config[key]
            for key in (
                "provider",
                "model",
                "temperature",
                "timeout_seconds",
                "base_url",
            )
            if key in config and config[key] is not None
        }
        entry = {"catalog": preset, **base}
        if params:
            entry["params"] = params
        return entry
    return {
        **base,
        "type": "llm_judge",
        "configuration": {
            key: config[key]
            for key in (
                "provider",
                "model",
                "rubric",
                "temperature",
                "timeout_seconds",
                "base_url",
                "max_retries",
                "retry_delay_seconds",
                "included_context_fields",
            )
            if key in config
        },
    }


def _role(value: Any) -> EvaluatorRole:
    if isinstance(value, EvaluatorRole):
        return value
    return EvaluatorRole(str(value))


def _require_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()
