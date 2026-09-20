"""Validation and JSON-path helpers for per-case deterministic assertions."""

from __future__ import annotations

import math
import re
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

_ASSERTION_KEYS = frozenset(
    {"required_tools", "forbidden_tools", "max_tool_calls", "output_paths", "output_schema"}
)
_JSON_PATH = re.compile(
    r"\$(?:\.[A-Za-z_][A-Za-z0-9_]*|\[[0-9]+\])*"
)
_MISSING = object()


def validate_case_assertions(assertions: Any, *, case_id: str | None = None) -> None:
    """Validate ``metadata.assertions`` without changing it.

    Output paths address values within the candidate output. They are not file
    system paths and use the limited JSON-path form ``$.field[0]``.
    """
    prefix = f"Case {case_id!r} assertions" if case_id is not None else "Assertions"
    if not isinstance(assertions, dict):
        raise TypeError(f"{prefix} must be a mapping")
    if not assertions:
        raise ValueError(f"{prefix} must contain at least one assertion clause")
    unknown = set(assertions) - _ASSERTION_KEYS
    if unknown:
        raise ValueError(
            f"{prefix} has unknown clause(s): {', '.join(sorted(unknown))}"
        )

    for key in ("required_tools", "forbidden_tools"):
        if key not in assertions:
            continue
        value = assertions[key]
        if not isinstance(value, list):
            raise TypeError(f"{prefix}.{key} must be a list of tool-name strings")
        if not value:
            raise ValueError(f"{prefix}.{key} must be a non-empty list")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError(f"{prefix}.{key} must contain non-empty tool-name strings")
        if len(value) != len(set(value)):
            raise ValueError(f"{prefix}.{key} must not contain duplicate tool names")

    required = set(assertions.get("required_tools", []))
    forbidden = set(assertions.get("forbidden_tools", []))
    overlap = required & forbidden
    if overlap:
        raise ValueError(
            f"{prefix} lists tool(s) as both required and forbidden: "
            f"{', '.join(sorted(overlap))}"
        )

    if "max_tool_calls" in assertions:
        maximum = assertions["max_tool_calls"]
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0:
            raise ValueError(f"{prefix}.max_tool_calls must be a non-negative integer")
        required_count = len(assertions.get("required_tools", []))
        if required_count > maximum:
            raise ValueError(
                f"{prefix}.required_tools requires {required_count} tool calls, which "
                f"exceeds {prefix}.max_tool_calls of {maximum}"
            )

    if "output_paths" in assertions:
        paths = assertions["output_paths"]
        if not isinstance(paths, dict) or not paths:
            raise ValueError(f"{prefix}.output_paths must be a non-empty mapping")
        for path, expected in paths.items():
            if not isinstance(path, str) or not _JSON_PATH.fullmatch(path):
                raise ValueError(
                    f"{prefix}.output_paths keys must be supported candidate-output "
                    f"JSON paths such as '$.decision', not filesystem paths"
                )
            _require_json_value(expected, f"{prefix}.output_paths[{path!r}]")

    if "output_schema" in assertions:
        schema = assertions["output_schema"]
        if not isinstance(schema, dict):
            raise TypeError(f"{prefix}.output_schema must be a JSON Schema object")
        if not schema:
            raise ValueError(f"{prefix}.output_schema must not be an empty JSON Schema")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ValueError(
                f"{prefix}.output_schema is not a valid Draft 2020-12 JSON Schema: "
                f"{exc.message}"
            ) from exc
        _reject_external_schema_references(schema, f"{prefix}.output_schema")


def resolve_output_path(value: Any, path: str) -> Any:
    """Resolve a validated limited JSON path, returning a private missing marker."""
    if not isinstance(path, str) or not _JSON_PATH.fullmatch(path):
        raise ValueError(f"Unsupported candidate-output JSON path: {path!r}")
    current = value
    for name, index in re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)|\[([0-9]+)\]", path):
        if name:
            if not isinstance(current, dict) or name not in current:
                return _MISSING
            current = current[name]
        else:
            if not isinstance(current, list) or int(index) >= len(current):
                return _MISSING
            current = current[int(index)]
    return current


def output_path_missing(value: Any) -> bool:
    """Return whether ``resolve_output_path`` could not find its value."""
    return value is _MISSING


def _reject_external_schema_references(schema: Any, location: str) -> None:
    """Reject references that could require retrieving another schema resource."""
    if isinstance(schema, dict):
        for key, value in schema.items():
            key_location = f"{location}.{key}"
            if key in {"$ref", "$dynamicRef"} and (
                not isinstance(value, str) or not value.startswith("#")
            ):
                raise ValueError(
                    f"{key_location}: external JSON Schema references are unsupported"
                )
            _reject_external_schema_references(value, key_location)
    elif isinstance(schema, list):
        for index, value in enumerate(schema):
            _reject_external_schema_references(value, f"{location}[{index}]")


def _require_json_value(value: Any, location: str) -> None:
    if value is None or isinstance(value, bool | str):
        return
    if isinstance(value, int | float) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ValueError(f"{location} must not contain non-finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _require_json_value(item, f"{location}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{location} object keys must be strings")
            _require_json_value(item, f"{location}.{key}")
        return
    raise TypeError(f"{location} must contain only JSON-compatible values")
