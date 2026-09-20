"""Dataset defaults and per-case customization for deterministic checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evalon.evals.evaluators import validate_evaluator_definition
from evalon.evals.models import (
    DatasetCase,
    EvaluatorDefinition,
    EvaluatorRole,
    EvaluatorType,
)

_BINDING_FIELDS = frozenset(
    {
        "id",
        "name",
        "type",
        "version",
        "role",
        "required",
        "config",
        "callable",
        "params",
    }
)
_ROW_FIELDS = frozenset({"disable", "overrides", "add"})


@dataclass(frozen=True, slots=True)
class ResolvedStaticCheck:
    """One fully materialized check that applies to exactly one dataset case."""

    binding_id: str
    case_id: str
    scope: str
    definition: EvaluatorDefinition

    def provenance(self) -> dict[str, str]:
        return {
            "binding_id": self.binding_id,
            "case_id": self.case_id,
            "scope": self.scope,
        }


def validate_dataset_static_checks(value: Any) -> list[dict[str, Any]]:
    """Validate and normalize the default checks stored on a dataset version."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError("Dataset static_checks must be a list")
    normalized = [
        _normalize_binding(item, location=f"static_checks[{index}]")
        for index, item in enumerate(value)
    ]
    ids = [item["id"] for item in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset static_checks IDs must be unique")
    return normalized


def validate_case_static_checks(
    value: Any,
    *,
    case_id: str,
    dataset_checks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate and normalize one row's disable, override, and add operations."""
    defaults = validate_dataset_static_checks(dataset_checks)
    default_ids = {item["id"] for item in defaults}
    if value is None:
        return {"disable": [], "overrides": {}, "add": []}
    if not isinstance(value, dict):
        raise TypeError(f"Case {case_id!r} static_checks must be a mapping")
    unknown = set(value) - _ROW_FIELDS
    if unknown:
        raise ValueError(
            f"Case {case_id!r} static_checks has unknown field(s): "
            f"{', '.join(sorted(unknown))}"
        )

    disabled = value.get("disable") or []
    if not isinstance(disabled, list) or any(
        not isinstance(item, str) or not item.strip() for item in disabled
    ):
        raise TypeError(
            f"Case {case_id!r} static_checks.disable must be a list of check IDs"
        )
    if len(disabled) != len(set(disabled)):
        raise ValueError(f"Case {case_id!r} static_checks.disable contains duplicates")
    missing_disabled = set(disabled) - default_ids
    if missing_disabled:
        raise ValueError(
            f"Case {case_id!r} disables unknown dataset check(s): "
            f"{', '.join(sorted(missing_disabled))}"
        )

    overrides = value.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise TypeError(f"Case {case_id!r} static_checks.overrides must be a mapping")
    missing_overrides = set(overrides) - default_ids
    if missing_overrides:
        raise ValueError(
            f"Case {case_id!r} overrides unknown dataset check(s): "
            f"{', '.join(sorted(missing_overrides))}"
        )
    overlap = set(disabled) & set(overrides)
    if overlap:
        raise ValueError(
            f"Case {case_id!r} cannot disable and override the same check(s): "
            f"{', '.join(sorted(overlap))}"
        )
    normalized_overrides: dict[str, dict[str, Any]] = {}
    for binding_id, item in overrides.items():
        if not isinstance(item, dict):
            raise TypeError(
                f"Case {case_id!r} override {binding_id!r} must be a mapping"
            )
        payload = dict(item)
        supplied_id = payload.get("id")
        if supplied_id is not None and supplied_id != binding_id:
            raise ValueError(
                f"Case {case_id!r} override key {binding_id!r} does not match "
                f"its id {supplied_id!r}"
            )
        payload["id"] = binding_id
        normalized_overrides[binding_id] = _normalize_binding(
            payload,
            location=f"Case {case_id!r} static_checks.overrides[{binding_id!r}]",
        )

    additions = value.get("add") or []
    if not isinstance(additions, list):
        raise TypeError(f"Case {case_id!r} static_checks.add must be a list")
    normalized_additions = [
        _normalize_binding(
            item,
            location=f"Case {case_id!r} static_checks.add[{index}]",
        )
        for index, item in enumerate(additions)
    ]
    addition_ids = [item["id"] for item in normalized_additions]
    if len(addition_ids) != len(set(addition_ids)):
        raise ValueError(f"Case {case_id!r} static_checks.add IDs must be unique")
    collisions = set(addition_ids) & default_ids
    if collisions:
        raise ValueError(
            f"Case {case_id!r} added check IDs collide with dataset checks: "
            f"{', '.join(sorted(collisions))}"
        )
    return {
        "disable": list(disabled),
        "overrides": normalized_overrides,
        "add": normalized_additions,
    }


def resolve_case_static_checks(
    dataset_checks: Any,
    case: DatasetCase,
) -> list[ResolvedStaticCheck]:
    """Resolve dataset defaults and row customization into executable definitions."""
    defaults = validate_dataset_static_checks(dataset_checks)
    row_value = (
        case.metadata.get("static_checks") if isinstance(case.metadata, dict) else None
    )
    row = validate_case_static_checks(
        row_value,
        case_id=case.case_id,
        dataset_checks=defaults,
    )
    disabled = set(row["disable"])
    overrides = row["overrides"]
    resolved: list[ResolvedStaticCheck] = []
    for binding in defaults:
        binding_id = binding["id"]
        if binding_id in disabled:
            continue
        effective = overrides.get(binding_id, binding)
        scope = "row_override" if binding_id in overrides else "dataset"
        resolved.append(_resolved(effective, case_id=case.case_id, scope=scope))
    resolved.extend(
        _resolved(binding, case_id=case.case_id, scope="row_addition")
        for binding in row["add"]
    )
    identities = [(item.definition.name, item.definition.version) for item in resolved]
    if len(identities) != len(set(identities)):
        raise ValueError(
            f"Case {case.case_id!r} resolves multiple checks with the same name and version"
        )
    return resolved


def resolve_dataset_static_checks(
    dataset_checks: Any,
    cases: list[DatasetCase],
) -> list[ResolvedStaticCheck]:
    """Resolve and validate checks for all selected rows before run persistence."""
    return [
        check
        for case in cases
        for check in resolve_case_static_checks(dataset_checks, case)
    ]


def _resolved(
    binding: dict[str, Any],
    *,
    case_id: str,
    scope: str,
) -> ResolvedStaticCheck:
    evaluator_type = (
        EvaluatorType.PYTHON if binding["type"] == "python" else EvaluatorType.STATIC
    )
    if evaluator_type is EvaluatorType.PYTHON:
        configuration = {"callable": binding["callable"]}
        if binding.get("params"):
            configuration["params"] = binding["params"]
    else:
        configuration = {"type": binding["type"], **binding["config"]}
    definition = EvaluatorDefinition(
        name=binding["name"],
        version=binding["version"],
        evaluator_type=evaluator_type,
        role=EvaluatorRole(binding["role"]),
        configuration=configuration,
    )
    if evaluator_type is EvaluatorType.STATIC:
        validate_evaluator_definition(definition)
    return ResolvedStaticCheck(
        binding_id=binding["id"],
        case_id=case_id,
        scope=scope,
        definition=definition,
    )


def _normalize_binding(value: Any, *, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be a mapping")
    unknown = set(value) - _BINDING_FIELDS
    if unknown:
        raise ValueError(
            f"{location} has unknown field(s): {', '.join(sorted(unknown))}"
        )
    binding_id = value.get("id")
    check_type = value.get("type")
    if not isinstance(binding_id, str) or not binding_id.strip():
        raise ValueError(f"{location}.id must be a non-empty string")
    if not isinstance(check_type, str) or not check_type.strip():
        raise ValueError(f"{location}.type must be a non-empty string")
    name = value.get("name", binding_id)
    version = str(value.get("version") or "1")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{location}.name must be a non-empty string")

    if "role" in value and "required" in value:
        raise ValueError(f"{location} cannot set both role and required")
    if "required" in value:
        required = value["required"]
        if not isinstance(required, bool):
            raise TypeError(f"{location}.required must be boolean")
        role = "required" if required else "advisory"
    else:
        role = value.get("role", "required")
    try:
        role = EvaluatorRole(role).value
    except ValueError as exc:
        raise ValueError(f"{location}.role must be required or advisory") from exc

    config = value.get("config") or {}
    if not isinstance(config, dict):
        raise TypeError(f"{location}.config must be a mapping")
    if check_type == "python":
        reference = value.get("callable") or config.get("callable")
        if (
            not isinstance(reference, str)
            or reference.count(":") != 1
            or any(not part for part in reference.split(":", 1))
        ):
            raise ValueError(
                f"{location}.callable must use an explicit module:callable reference"
            )
        params = value.get("params", config.get("params", {}))
        if not isinstance(params, dict):
            raise TypeError(f"{location}.params must be a mapping")
        return {
            "id": binding_id,
            "name": name,
            "type": check_type,
            "version": version,
            "role": role,
            "callable": reference,
            "params": params,
        }
    if "callable" in value or "params" in value:
        raise ValueError(
            f"{location}.callable and params are only valid for type python"
        )
    if "type" in config and config["type"] != check_type:
        raise ValueError(f"{location}.config.type must match {check_type!r}")
    config = {key: item for key, item in config.items() if key != "type"}
    normalized = {
        "id": binding_id,
        "name": name,
        "type": check_type,
        "version": version,
        "role": role,
        "config": config,
    }
    _resolved(normalized, case_id="validation", scope="validation")
    return normalized
