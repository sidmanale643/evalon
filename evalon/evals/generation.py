"""Validation for editable, approval-gated Evalon generation drafts."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from evalon.evals.case_contract import validate_case_assertions
from evalon.evals.datasets.service import normalize_case_dict

_ARTIFACTS = (
    "agent-profile.yaml",
    "coverage.yaml",
    "cases.yaml",
    "suite.yaml",
)
_LIFECYCLE_STATUSES = frozenset({"draft", "validated", "approved", "published"})
_PYTHON_TARGET = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"


def validate_generation_draft(path: str | Path) -> dict[str, Any]:
    """Validate a generation draft directory without writing files or storage.

    The returned summary is JSON-compatible and intentionally does not publish
    a dataset or execute a candidate.
    """
    directory = Path(path)
    errors: list[str] = []
    if not directory.is_dir():
        raise ValueError(f"Generation draft directory not found: {directory}")

    documents: dict[str, Any] = {}
    for name in _ARTIFACTS:
        source = directory / name
        if not source.is_file():
            errors.append(f"{name}: required draft artifact is missing")
            continue
        try:
            documents[name] = _load_yaml(source)
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        raise ValueError(_format_errors(errors))

    profile = documents["agent-profile.yaml"]
    coverage = documents["coverage.yaml"]
    cases = documents["cases.yaml"]
    suite = documents["suite.yaml"]

    status, source_ids = _validate_profile(profile, errors)
    scenario_ids = _validate_coverage(coverage, source_ids, errors)
    case_count, assertion_counts = _validate_cases(
        cases,
        source_ids,
        scenario_ids,
        errors,
    )
    target = _validate_suite(suite, errors)
    if errors:
        raise ValueError(_format_errors(errors))
    return {
        "lifecycle_status": status,
        "case_count": case_count,
        "coverage_count": len(scenario_ids),
        "target": target,
        "assertion_counts": {
            "cases": case_count,
            "clauses": sum(assertion_counts.values()),
            "by_clause": dict(sorted(assertion_counts.items())),
        },
    }


def _load_yaml(path: Path) -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("YAML support requires PyYAML") from exc
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc


def _validate_profile(profile: Any, errors: list[str]) -> tuple[str, set[str]]:
    if not isinstance(profile, dict):
        errors.append("agent-profile.yaml: document must be a mapping")
        return "", set()
    generation = _mapping(profile.get("generation"), "agent-profile.yaml.generation", errors)
    status = generation.get("status") if generation else None
    if status not in _LIFECYCLE_STATUSES:
        errors.append(
            "agent-profile.yaml.generation.status: must be one of "
            "draft, validated, approved, published"
        )
    agent = _mapping(profile.get("agent"), "agent-profile.yaml.agent", errors)
    for field in ("name", "domain"):
        if not _non_empty_text(agent.get(field) if agent else None):
            errors.append(f"agent-profile.yaml.agent.{field}: must be a non-empty string")
    capabilities = agent.get("capabilities") if agent else None
    if not (
        _non_empty_text(capabilities)
        or (
            isinstance(capabilities, list)
            and capabilities
            and all(_non_empty_text(item) for item in capabilities)
        )
    ):
        errors.append(
            "agent-profile.yaml.agent.capabilities: must be a non-empty string or list of strings"
        )
    for field in ("tools", "policies"):
        if agent is not None and not isinstance(agent.get(field), list):
            errors.append(f"agent-profile.yaml.agent.{field}: must be a list")
    sources = profile.get("sources")
    source_ids = _id_list(sources, "agent-profile.yaml.sources", errors)
    return status if isinstance(status, str) else "", source_ids


def _validate_coverage(
    coverage: Any, source_ids: set[str], errors: list[str]
) -> set[str]:
    if not isinstance(coverage, dict):
        errors.append("coverage.yaml: document must be a mapping")
        return set()
    scenarios = coverage.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        errors.append("coverage.yaml.scenarios: must be a non-empty list")
        return set()
    seen: set[str] = set()
    for index, scenario in enumerate(scenarios):
        location = f"coverage.yaml.scenarios[{index}]"
        if not isinstance(scenario, dict):
            errors.append(f"{location}: must be a mapping")
            continue
        scenario_id = scenario.get("id")
        if not _non_empty_text(scenario_id):
            errors.append(f"{location}.id: must be a non-empty string")
        elif scenario_id in seen:
            errors.append(f"{location}.id: duplicate scenario id {scenario_id!r}")
        else:
            seen.add(scenario_id)
        for field in ("category", "description"):
            if not _non_empty_text(scenario.get(field)):
                errors.append(f"{location}.{field}: must be a non-empty string")
        refs = scenario.get("source_refs")
        _validate_references(refs, source_ids, f"{location}.source_refs", errors)
    return seen


def _validate_cases(
    document: Any,
    source_ids: set[str],
    scenario_ids: set[str],
    errors: list[str],
) -> tuple[int, Counter[str]]:
    counts: Counter[str] = Counter()
    if not isinstance(document, dict):
        errors.append("cases.yaml: existing dataset document must be a mapping")
        return 0, counts
    if not isinstance(document.get("dataset"), dict):
        errors.append("cases.yaml.dataset: must be a mapping")
    cases = document.get("cases")
    if not isinstance(cases, list):
        errors.append("cases.yaml.cases: must be a list")
        return 0, counts
    seen: set[str] = set()
    for index, case in enumerate(cases):
        location = f"cases.yaml.cases[{index}]"
        try:
            normalize_case_dict(case)
        except (TypeError, ValueError) as exc:
            errors.append(f"{location}: {exc}")
        if not isinstance(case, dict):
            continue
        case_id = case.get("case_id")
        if not _non_empty_text(case_id):
            errors.append(f"{location}.case_id: must be a non-empty string")
        elif case_id in seen:
            errors.append(f"{location}.case_id: duplicate case id {case_id!r}")
        else:
            seen.add(case_id)
        metadata = _mapping(case.get("metadata"), f"{location}.metadata", errors)
        if metadata is None:
            continue
        assertions = metadata.get("assertions")
        try:
            validate_case_assertions(assertions, case_id=case_id if isinstance(case_id, str) else None)
        except (TypeError, ValueError) as exc:
            errors.append(f"{location}.metadata.assertions: {exc}")
        else:
            counts.update(assertions.keys())
        generation = _mapping(metadata.get("generation"), f"{location}.metadata.generation", errors)
        confidence = generation.get("confidence") if generation else None
        if confidence not in {"verified", "inferred"}:
            errors.append(
                f"{location}.metadata.generation.confidence: must be verified or inferred"
            )
        source_refs = metadata.get("source_refs")
        if confidence == "verified" or source_refs is not None:
            _validate_references(
                source_refs,
                source_ids,
                f"{location}.metadata.source_refs",
                errors,
            )
        if confidence == "inferred" and generation.get("approval_required") is not True:
            errors.append(
                f"{location}.metadata.generation.approval_required: must be true for inferred cases"
            )
        if generation is not None and "scenario_refs" in generation:
            _validate_references(
                generation["scenario_refs"],
                scenario_ids,
                f"{location}.metadata.generation.scenario_refs",
                errors,
            )
    return len(cases), counts


def _validate_suite(suite: Any, errors: list[str]) -> str:
    if not isinstance(suite, dict):
        errors.append("suite.yaml: document must be a mapping")
        return ""
    for field in ("name", "project"):
        if not _non_empty_text(suite.get(field)):
            errors.append(f"suite.yaml.{field}: must be a non-empty string")
    target = suite.get("target")
    if not isinstance(target, str) or not re.fullmatch(
        rf"{_PYTHON_TARGET}:{_PYTHON_TARGET}", target
    ):
        errors.append("suite.yaml.target: must be a Python module:callable string")
    if suite.get("dataset_file") != "cases.yaml":
        errors.append("suite.yaml.dataset_file: must reference cases.yaml")
    evaluators = suite.get("evaluators")
    if not isinstance(evaluators, list):
        errors.append("suite.yaml.evaluators: must be a list")
    elif not any(isinstance(item, dict) and item.get("catalog") == "static.case_contract" for item in evaluators):
        errors.append("suite.yaml.evaluators: must include catalog static.case_contract")
    return target if isinstance(target, str) else ""


def _mapping(value: Any, location: str, errors: list[str]) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        errors.append(f"{location}: must be a mapping")
        return None
    return value


def _id_list(value: Any, location: str, errors: list[str]) -> set[str]:
    if not isinstance(value, list) or not value:
        errors.append(f"{location}: must be a non-empty list of source mappings with ids")
        return set()
    ids: set[str] = set()
    for index, item in enumerate(value):
        item_location = f"{location}[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{item_location}: must be a mapping")
            continue
        if not _non_empty_text(item.get("id")):
            errors.append(f"{item_location}.id: must be a non-empty string")
            continue
        source_id = item["id"]
        if source_id in ids:
            errors.append(f"{item_location}.id: duplicate source id {source_id!r}")
        ids.add(source_id)
        if not _non_empty_text(item.get("location")):
            errors.append(f"{item_location}.location: must be a non-empty string")
    return ids


def _validate_references(
    value: Any, known: set[str], location: str, errors: list[str]
) -> None:
    if not isinstance(value, list) or not value or any(
        not _non_empty_text(item) for item in value
    ):
        errors.append(f"{location}: must be a non-empty list of reference ids")
        return
    unknown = sorted(set(value) - known)
    if unknown:
        errors.append(f"{location}: unknown reference id(s): {', '.join(unknown)}")


def _non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _format_errors(errors: list[str]) -> str:
    return "Generation draft validation failed:\n" + "\n".join(
        f"- {error}" for error in errors
    )
