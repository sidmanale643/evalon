"""Versioned dataset workflows shared by the Python API, CLI, and TUI."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalon.common.errors import EvalonStorageError
from evalon.common.json import sanitize
from evalon.evals.models import Dataset, DatasetCase, DatasetVersion
from evalon.evals.static_checks import (
    validate_case_static_checks,
    validate_dataset_static_checks,
)
from evalon.storage import SqliteStorage
from evalon.storage.eval_store import EvalStore


@dataclass(slots=True)
class TraceCaseProposal:
    """A redacted, editable proposal that cannot silently promote trace output."""

    trace_id: str
    project: str
    captured_at: str | None
    case_input: Any
    trace_output: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_results: list[dict[str, Any]] = field(default_factory=list)

    def to_case(
        self,
        case_id: str,
        *,
        expected_output: Any = None,
        use_trace_output_as_expected: bool = False,
        use_trace_output_as_reference: bool = False,
        tags: list[str] | None = None,
        notes: str | None = None,
        metadata: dict[str, Any] | None = None,
        include_tool_results: bool = False,
    ) -> DatasetCase:
        if use_trace_output_as_expected and expected_output is not None:
            raise ValueError(
                "Pass expected_output or confirm trace output, but not both"
            )
        case_metadata = dict(self.metadata)
        case_metadata.update(metadata or {})
        if include_tool_results:
            case_metadata["selected_tool_results"] = self.tool_results
        return DatasetCase(
            case_id=case_id,
            input=sanitize(self.case_input),
            expected_output=sanitize(
                self.trace_output if use_trace_output_as_expected else expected_output
            ),
            reference_output=sanitize(
                self.trace_output if use_trace_output_as_reference else None
            ),
            tags=list(tags or []),
            notes=notes,
            metadata=sanitize(case_metadata),
            source_trace_id=self.trace_id,
            source_project=self.project,
            source_captured_at=self.captured_at,
        )


@dataclass(frozen=True, slots=True)
class DatasetDiff:
    dataset_id: str
    from_version: int
    to_version: int
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: dict[str, tuple[dict[str, Any], dict[str, Any]]]

    def to_dict(self) -> dict[str, Any]:
        return sanitize(
            {
                "dataset_id": self.dataset_id,
                "from_version": self.from_version,
                "to_version": self.to_version,
                "added": list(self.added),
                "removed": list(self.removed),
                "changed": self.changed,
            }
        )


class DatasetService:
    """Create immutable dataset versions and capture immutable observed traces."""

    def __init__(
        self,
        store: EvalStore,
        *,
        trace_storage: SqliteStorage | None = None,
    ) -> None:
        self.store = store
        self.trace_storage = trace_storage

    def create(
        self,
        name: str,
        *,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Dataset:
        return self.store.create_dataset(
            Dataset(
                name=name,
                description=description,
                metadata=sanitize(metadata or {}),
            )
        )

    def add_case(
        self,
        dataset_id: str,
        case: DatasetCase,
        *,
        change_note: str | None = None,
    ) -> DatasetVersion:
        current = self.store.get_dataset_version(dataset_id)
        cases = self._clone_cases(current.cases if current else [])
        if any(item.case_id == case.case_id for item in cases):
            raise EvalonStorageError(f"Case ID {case.case_id!r} already exists")
        if current is not None:
            duplicate = self.store.find_duplicate_case(
                current.id,
                input=case.input,
                source_trace_id=case.source_trace_id,
            )
            if duplicate is not None:
                reason = (
                    f"source trace {case.source_trace_id!r}"
                    if duplicate.source_trace_id == case.source_trace_id
                    else "normalized input"
                )
                raise EvalonStorageError(
                    f"Dataset already contains {reason} as {duplicate.case_id!r}"
                )
        cases.append(self._clone_case(case))
        return self._publish(
            dataset_id,
            cases,
            change_note=change_note or f"Add case {case.case_id}",
        )

    def edit_case(
        self,
        dataset_id: str,
        case_id: str,
        **changes: Any,
    ) -> DatasetVersion:
        current = self._require_current(dataset_id)
        allowed = {
            "input",
            "expected_output",
            "reference_output",
            "tags",
            "notes",
            "metadata",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"Unsupported case fields: {', '.join(sorted(unknown))}")
        cases = self._clone_cases(current.cases)
        for index, item in enumerate(cases):
            if item.case_id != case_id:
                continue
            payload = item.to_dict()
            payload.update({key: sanitize(value) for key, value in changes.items()})
            payload["id"] = DatasetCase(case_id=case_id, input=None).id
            payload["dataset_version_id"] = None
            cases[index] = DatasetCase.from_dict(payload)
            return self._publish(
                dataset_id,
                cases,
                change_note=f"Edit case {case_id}",
            )
        raise EvalonStorageError(f"Case {case_id!r} does not exist")

    def archive_case(self, dataset_id: str, case_id: str) -> DatasetVersion:
        current = self._require_current(dataset_id)
        cases = [
            case for case in self._clone_cases(current.cases) if case.case_id != case_id
        ]
        if len(cases) == len(current.cases):
            raise EvalonStorageError(f"Case {case_id!r} does not exist")
        return self._publish(
            dataset_id,
            cases,
            change_note=f"Archive case {case_id}",
        )

    def propose_from_trace(
        self,
        trace_id: str,
        *,
        selected_tool_names: set[str] | None = None,
    ) -> TraceCaseProposal:
        if self.trace_storage is None:
            raise EvalonStorageError("Trace storage is required for trace capture")
        trace = self.trace_storage.get_trace(trace_id)
        if trace is None:
            raise EvalonStorageError(f"Trace {trace_id!r} does not exist")
        selected = selected_tool_names or set()
        tool_results = [
            sanitize(
                {
                    "span_id": span.get("id"),
                    "tool": span.get("name"),
                    "arguments": span.get("input"),
                    "output": span.get("output"),
                    "status": span.get("status"),
                }
            )
            for span in trace.get("spans", [])
            if span.get("kind") == "tool"
            and (not selected or str(span.get("name")) in selected)
        ]
        return TraceCaseProposal(
            trace_id=str(trace["id"]),
            project=str(trace.get("project") or ""),
            captured_at=trace.get("started_at"),
            case_input=sanitize(trace.get("input")),
            trace_output=sanitize(trace.get("output")),
            metadata=sanitize(
                {
                    "trace_name": trace.get("name"),
                    "environment": trace.get("environment"),
                    "trace_metadata": trace.get("metadata") or {},
                }
            ),
            tool_results=tool_results,
        )

    def import_file(
        self,
        path: str | Path,
        *,
        dataset_id: str | None = None,
        name: str | None = None,
        replace: bool = True,
        change_note: str | None = None,
    ) -> DatasetVersion:
        """Import cases from YAML/JSONL as a new immutable dataset version.

        Accepts either a document object ``{dataset, cases}`` or a bare list of
        cases. ``expected`` is accepted as an alias for ``expected_output``.

        When ``replace`` is true (default), an existing dataset receives a new
        version containing exactly the imported cases. When false, import into a
        non-empty dataset is rejected.
        """
        source = Path(path)
        payload = read_dataset_file(source)
        dataset_data = payload.get("dataset") or {}
        if not isinstance(dataset_data, dict):
            raise TypeError("dataset header must be a mapping when provided")
        if dataset_id is None:
            dataset_name = name or str(dataset_data.get("name") or source.stem)
            existing = None
            for item in self.store.list_datasets(include_archived=True):
                if item.name == dataset_name:
                    existing = item
                    break
            if existing is None:
                dataset = self.create(
                    dataset_name,
                    description=dataset_data.get("description"),
                    metadata=dataset_data.get("metadata") or {},
                )
                dataset_id = dataset.id
            else:
                dataset_id = existing.id
        cases = [normalize_case_dict(item) for item in payload.get("cases", [])]
        version_metadata = dict(payload.get("version_metadata") or {})
        if payload.get("static_checks") is not None:
            version_metadata["static_checks"] = payload["static_checks"]
        dataset_checks = validate_dataset_static_checks(
            version_metadata.get("static_checks")
        )
        if dataset_checks:
            version_metadata["static_checks"] = dataset_checks
        for case in cases:
            validate_case_static_checks(
                case.metadata.get("static_checks")
                if isinstance(case.metadata, dict)
                else None,
                case_id=case.case_id,
                dataset_checks=dataset_checks,
            )
        current = self.store.get_dataset_version(dataset_id)
        if current is not None and not replace:
            raise EvalonStorageError(
                "Import into an existing non-empty dataset is ambiguous; "
                "pass replace=True to publish a new version, or add cases explicitly"
            )
        return self.replace_cases(
            dataset_id,
            cases,
            change_note=change_note or f"Import {source.name}",
            version_metadata=version_metadata,
        )

    def replace_cases(
        self,
        dataset_id: str,
        cases: list[DatasetCase],
        *,
        change_note: str | None = None,
        version_metadata: dict[str, Any] | None = None,
    ) -> DatasetVersion:
        """Publish a new version whose case list is exactly ``cases``.

        If the current version already has the same case content, return it
        without publishing a no-op version.
        """
        current = self.store.get_dataset_version(dataset_id)
        effective_metadata = (
            copy.deepcopy(current.metadata)
            if version_metadata is None and current is not None
            else sanitize(version_metadata or {})
        )
        validate_dataset_static_checks(effective_metadata.get("static_checks"))
        if (
            current is not None
            and _cases_equivalent(current.cases, cases)
            and current.metadata == effective_metadata
        ):
            return current
        return self._publish(
            dataset_id,
            cases,
            change_note=change_note or "Replace cases",
            version_metadata=effective_metadata,
        )

    def configure_static_checks(
        self,
        dataset_id: str,
        checks: list[dict[str, Any]],
        *,
        change_note: str | None = None,
    ) -> DatasetVersion:
        """Publish dataset-level check defaults as a new immutable version."""
        current = self._require_current(dataset_id)
        normalized = validate_dataset_static_checks(checks)
        for case in current.cases:
            validate_case_static_checks(
                case.metadata.get("static_checks")
                if isinstance(case.metadata, dict)
                else None,
                case_id=case.case_id,
                dataset_checks=normalized,
            )
        metadata = copy.deepcopy(current.metadata)
        metadata["static_checks"] = normalized
        return self._publish(
            dataset_id,
            self._clone_cases(current.cases),
            change_note=change_note or "Configure dataset static checks",
            version_metadata=metadata,
        )

    def export_file(
        self,
        dataset_id: str,
        path: str | Path,
        *,
        version: int | None = None,
    ) -> Path:
        dataset = self.store.get_dataset(dataset_id)
        snapshot = self.store.get_dataset_version(dataset_id, version)
        if dataset is None or snapshot is None:
            raise EvalonStorageError(
                f"Dataset version {dataset_id}:{version or 'current'} not found"
            )
        destination = Path(path)
        version_metadata = copy.deepcopy(snapshot.metadata)
        static_checks = version_metadata.pop("static_checks", None)
        payload = {
            "dataset": {
                "name": dataset.name,
                "description": dataset.description,
                "metadata": dataset.metadata,
            },
            "version": snapshot.version,
            "version_metadata": version_metadata,
            "cases": [_export_case(case) for case in snapshot.cases],
        }
        if static_checks is not None:
            payload["static_checks"] = static_checks
        write_dataset_file(destination, payload)
        return destination

    def diff(
        self,
        dataset_id: str,
        from_version: int,
        to_version: int,
    ) -> DatasetDiff:
        before = self.store.get_dataset_version(dataset_id, from_version)
        after = self.store.get_dataset_version(dataset_id, to_version)
        if before is None or after is None:
            raise EvalonStorageError("Both dataset versions must exist")
        before_by_id = {case.case_id: _case_content(case) for case in before.cases}
        after_by_id = {case.case_id: _case_content(case) for case in after.cases}
        before_ids = set(before_by_id)
        after_ids = set(after_by_id)
        changed = {
            case_id: (before_by_id[case_id], after_by_id[case_id])
            for case_id in sorted(before_ids & after_ids)
            if before_by_id[case_id] != after_by_id[case_id]
        }
        return DatasetDiff(
            dataset_id=dataset_id,
            from_version=from_version,
            to_version=to_version,
            added=tuple(sorted(after_ids - before_ids)),
            removed=tuple(sorted(before_ids - after_ids)),
            changed=changed,
        )

    def _publish(
        self,
        dataset_id: str,
        cases: list[DatasetCase],
        *,
        change_note: str,
        version_metadata: dict[str, Any] | None = None,
    ) -> DatasetVersion:
        current = self.store.get_dataset_version(dataset_id)
        metadata = (
            copy.deepcopy(current.metadata)
            if version_metadata is None and current is not None
            else sanitize(version_metadata or {})
        )
        dataset_checks = validate_dataset_static_checks(metadata.get("static_checks"))
        for case in cases:
            validate_case_static_checks(
                case.metadata.get("static_checks")
                if isinstance(case.metadata, dict)
                else None,
                case_id=case.case_id,
                dataset_checks=dataset_checks,
            )
        return self.store.create_dataset_version(
            DatasetVersion(
                dataset_id=dataset_id,
                version=(current.version + 1) if current else 1,
                cases=cases,
                metadata=metadata,
                change_note=change_note,
            )
        )

    def _require_current(self, dataset_id: str) -> DatasetVersion:
        current = self.store.get_dataset_version(dataset_id)
        if current is None:
            raise EvalonStorageError(f"Dataset {dataset_id!r} has no versions")
        return current

    @staticmethod
    def _clone_case(case: DatasetCase) -> DatasetCase:
        payload = copy.deepcopy(case.to_dict())
        payload["id"] = DatasetCase(case_id=case.case_id, input=None).id
        payload["dataset_version_id"] = None
        return DatasetCase.from_dict(payload)

    @classmethod
    def _clone_cases(cls, cases: list[DatasetCase]) -> list[DatasetCase]:
        return [cls._clone_case(case) for case in cases]


def _case_content(case: DatasetCase) -> dict[str, Any]:
    payload = case.to_dict()
    payload.pop("id", None)
    payload.pop("dataset_version_id", None)
    return payload


def _cases_equivalent(left: list[DatasetCase], right: list[DatasetCase]) -> bool:
    left_map = {case.case_id: _case_content(case) for case in left}
    right_map = {case.case_id: _case_content(case) for case in right}
    return left_map == right_map


_CASE_FIELDS = frozenset(
    {
        "case_id",
        "input",
        "expected_output",
        "reference_output",
        "tags",
        "notes",
        "metadata",
        "source_trace_id",
        "source_project",
        "source_captured_at",
    }
)


def normalize_case_dict(item: Any) -> DatasetCase:
    """Build a DatasetCase from a mapping, accepting common field aliases."""
    if isinstance(item, DatasetCase):
        return item
    if not isinstance(item, dict):
        raise TypeError("Dataset case must be a mapping/object")
    payload = dict(item)
    payload.pop("id", None)
    payload.pop("dataset_version_id", None)
    if "expected_output" not in payload and "expected" in payload:
        payload["expected_output"] = payload.pop("expected")
    elif "expected" in payload:
        payload.pop("expected")
    if "reference_output" not in payload and "reference" in payload:
        payload["reference_output"] = payload.pop("reference")
    elif "reference" in payload:
        payload.pop("reference")
    if "static_checks" in payload:
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise TypeError("Dataset case metadata must be a mapping/object")
        metadata = dict(metadata)
        metadata["static_checks"] = payload.pop("static_checks")
        payload["metadata"] = metadata
    filtered = {key: value for key, value in payload.items() if key in _CASE_FIELDS}
    if "case_id" not in filtered:
        raise ValueError("Dataset case requires case_id")
    if "input" not in filtered:
        raise ValueError(f"Dataset case {filtered['case_id']!r} requires input")
    return DatasetCase.from_dict(filtered)


def _export_case(case: DatasetCase) -> dict[str, Any]:
    """Stable case payload for YAML/JSONL export (no storage IDs)."""
    metadata = copy.deepcopy(case.metadata)
    static_checks = metadata.pop("static_checks", None)
    payload = {
        "case_id": case.case_id,
        "input": case.input,
        "expected_output": case.expected_output,
        "reference_output": case.reference_output,
        "tags": list(case.tags),
        "notes": case.notes,
        "metadata": metadata,
    }
    if static_checks is not None:
        payload["static_checks"] = static_checks
    if case.source_trace_id:
        payload["source_trace_id"] = case.source_trace_id
    if case.source_project:
        payload["source_project"] = case.source_project
    if case.source_captured_at:
        payload["source_captured_at"] = case.source_captured_at
    return sanitize(payload)


def read_dataset_file(path: Path) -> dict[str, Any]:
    """Read a dataset document from YAML or JSONL.

    Supported shapes:
    - object: ``{dataset?: {...}, cases: [...]}``
    - bare list: treated as ``cases``
    - JSONL: optional header row ``{_type: dataset, dataset: {...}}`` then cases
    """
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("YAML support requires PyYAML") from exc
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if value is None:
            return {"dataset": {}, "cases": []}
        if isinstance(value, list):
            return {"dataset": {}, "cases": value}
        if not isinstance(value, dict):
            raise ValueError(
                "Dataset YAML must be a list of cases or an object with cases"
            )
        if "cases" not in value and any(
            key in value for key in ("case_id", "input", "expected", "expected_output")
        ):
            # Single case document.
            return {"dataset": {}, "cases": [value]}
        cases = value.get("cases", [])
        if not isinstance(cases, list):
            raise ValueError("Dataset document 'cases' must be a list")
        version_metadata = value.get("version_metadata") or {}
        if not isinstance(version_metadata, dict):
            raise TypeError("Dataset document 'version_metadata' must be a mapping")
        return {
            "dataset": value.get("dataset") or {},
            "cases": cases,
            "version": value.get("version"),
            "version_metadata": version_metadata,
            "static_checks": value.get("static_checks"),
        }
    if suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        header = rows[0] if rows and rows[0].get("_type") == "dataset" else {}
        cases = rows[1:] if header else rows
        return {
            "dataset": header.get("dataset", {}),
            "cases": cases,
            "version_metadata": header.get("version_metadata") or {},
            "static_checks": header.get("static_checks"),
        }
    raise ValueError("Dataset files must use .yaml, .yml, or .jsonl")


def write_dataset_file(path: Path, payload: dict[str, Any]) -> None:
    """Write a dataset document to YAML or JSONL."""
    suffix = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("YAML support requires PyYAML") from exc
        path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return
    if suffix == ".jsonl":
        lines = [
            json.dumps(
                {
                    "_type": "dataset",
                    "dataset": payload.get("dataset") or {},
                    "version_metadata": payload.get("version_metadata") or {},
                    "static_checks": payload.get("static_checks"),
                },
                ensure_ascii=False,
            ),
            *[
                json.dumps(case, ensure_ascii=False)
                for case in payload.get("cases", [])
            ],
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    raise ValueError("Dataset files must use .yaml, .yml, or .jsonl")
