"""Deterministic, parent-aware trace comparison payloads for the browser API."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

# These fields are useful to display, but are not evidence of a behavioural
# change.  IDs are deliberately retained in the returned raw span records.
_EPHEMERAL_KEYS = frozenset(
    {
        "id",
        "trace_id",
        "span_id",
        "parent_span_id",
        "session_id",
        "started_at",
        "ended_at",
        "created_at",
        "updated_at",
        "timestamp",
        "timestamps",
        "duration",
        "duration_ms",
        "latency",
        "latency_ms",
    }
)


def build_trace_diff(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    """Return an ordered span alignment without fuzzy name matching.

    Spans only match beneath already matched parents.  For a given parent,
    sibling groups are matched by ``kind + normalized name`` and then by their
    ordered occurrence inside that group.  This means a duplicate tool call is
    deterministic while a move to another parent appears as remove plus add.
    """
    baseline_spans = list(baseline.get("spans") or [])
    candidate_spans = list(candidate.get("spans") or [])
    baseline_index = _index_spans(baseline_spans)
    candidate_index = _index_spans(candidate_spans)
    baseline_children = _children_by_parent(baseline_spans, baseline_index)
    candidate_children = _children_by_parent(candidate_spans, candidate_index)

    rows: list[dict[str, Any]] = []
    seen_baseline: set[str] = set()
    seen_candidate: set[str] = set()

    def emit(
        old: dict[str, Any] | None,
        new: dict[str, Any] | None,
        depth: int,
        occurrence: int | None = None,
    ) -> None:
        old_id = _span_id(old)
        new_id = _span_id(new)
        if old_id:
            seen_baseline.add(old_id)
        if new_id:
            seen_candidate.add(new_id)
        rows.append(_span_row(old, new, depth, occurrence))
        old_children = (
            [item for item in baseline_children.get(old_id, []) if _span_id(item) not in seen_baseline]
            if old_id
            else []
        )
        new_children = (
            [item for item in candidate_children.get(new_id, []) if _span_id(item) not in seen_candidate]
            if new_id
            else []
        )
        for child_old, child_new, child_occurrence in _align_siblings(
            old_children, new_children
        ):
            emit(child_old, child_new, depth + 1, child_occurrence)

    for old, new, occurrence in _align_siblings(
        baseline_children[None], candidate_children[None]
    ):
        emit(old, new, 0, occurrence)

    # Broken parent references and cycles should not make a diff silently lose
    # spans.  They are displayed as root-level unmatched rows after valid roots.
    for span in baseline_spans:
        if _span_id(span) not in seen_baseline:
            emit(span, None, 0)
    for span in candidate_spans:
        if _span_id(span) not in seen_candidate:
            emit(None, span, 0)

    root = _root_diff(baseline, candidate)
    return {
        "state": "compared",
        "baseline_trace_id": baseline.get("id"),
        "candidate_trace_id": candidate.get("id"),
        "root": root,
        "timing": _metric_delta(baseline, candidate, "duration"),
        "cost": _metric_delta(baseline, candidate, "cost"),
        "tokens": {
            "input": _metric_delta(baseline, candidate, "input_tokens"),
            "output": _metric_delta(baseline, candidate, "output_tokens"),
        },
        "span_summary": {
            "baseline_count": len(baseline_spans),
            "candidate_count": len(candidate_spans),
            "matched": sum(row["state"] == "matched" for row in rows),
            "changed": sum(row["functional_change"] == "changed" for row in rows),
            "added": sum(row["state"] == "added" for row in rows),
            "removed": sum(row["state"] == "removed" for row in rows),
        },
        "spans": rows,
    }


def missing_trace_diff(
    baseline_trace_id: str, candidate_trace_id: str, *, baseline_found: bool, candidate_found: bool
) -> dict[str, Any]:
    """Describe unavailable trace sides without treating an eval link as data."""
    if not baseline_found and not candidate_found:
        state = "both_traces_missing"
    elif not baseline_found:
        state = "baseline_trace_missing"
    else:
        state = "candidate_trace_missing"
    return {
        "state": state,
        "baseline_trace_id": baseline_trace_id,
        "candidate_trace_id": candidate_trace_id,
        "baseline": {"id": baseline_trace_id, "state": "available" if baseline_found else "missing"},
        "candidate": {"id": candidate_trace_id, "state": "available" if candidate_found else "missing"},
        "root": {"state": "unavailable"},
        "timing": _empty_delta(),
        "cost": _empty_delta(),
        "tokens": {"input": _empty_delta(), "output": _empty_delta()},
        "span_summary": {"baseline_count": 0, "candidate_count": 0, "matched": 0, "changed": 0, "added": 0, "removed": 0},
        "spans": [],
    }


def _index_spans(spans: list[dict[str, Any]]) -> set[str]:
    return {span_id for item in spans if (span_id := _span_id(item)) is not None}


def _children_by_parent(
    spans: list[dict[str, Any]], known_ids: set[str]
) -> dict[str | None, list[dict[str, Any]]]:
    children: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        parent_id = span.get("parent") or span.get("parent_span_id")
        parent = str(parent_id) if parent_id is not None and str(parent_id) in known_ids else None
        # A self-parent is corrupt topology, so make the span visible at root.
        if parent == _span_id(span):
            parent = None
        children[parent].append(span)
    return children


def _align_siblings(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> list[tuple[dict[str, Any] | None, dict[str, Any] | None, int | None]]:
    """Align each sibling signature by ordered occurrence, then preserve order."""
    baseline_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    candidate_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for span in baseline:
        baseline_groups[_signature(span)].append(span)
    for span in candidate:
        candidate_groups[_signature(span)].append(span)

    matches: dict[str, tuple[dict[str, Any], int]] = {}
    used_candidate: set[str] = set()
    for signature, old_group in baseline_groups.items():
        new_group = candidate_groups.get(signature, [])
        for occurrence, (old, new) in enumerate(zip(old_group, new_group), start=1):
            old_id = _span_id(old)
            new_id = _span_id(new)
            if old_id and new_id:
                matches[old_id] = (new, occurrence)
                used_candidate.add(new_id)

    rows: list[tuple[dict[str, Any] | None, dict[str, Any] | None, int | None]] = []
    occurrences: dict[tuple[str, str], int] = defaultdict(int)
    for old in baseline:
        signature = _signature(old)
        occurrences[signature] += 1
        found = matches.get(_span_id(old) or "")
        rows.append((old, found[0] if found else None, found[1] if found else occurrences[signature]))
    candidate_occurrences: dict[tuple[str, str], int] = defaultdict(int)
    for new in candidate:
        signature = _signature(new)
        candidate_occurrences[signature] += 1
        if _span_id(new) not in used_candidate:
            rows.append((None, new, candidate_occurrences[signature]))
    return rows


def _span_row(
    baseline: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
    depth: int,
    occurrence: int | None,
) -> dict[str, Any]:
    if baseline is None:
        state = functional_change = "added"
        fields = ["span"]
    elif candidate is None:
        state = functional_change = "removed"
        fields = ["span"]
    else:
        state = "matched"
        fields = _changed_fields(baseline, candidate)
        functional_change = "changed" if fields else "unchanged"
    signature_source = candidate or baseline or {}
    return {
        "state": state,
        "functional_change": functional_change,
        "depth": depth,
        "alignment": {
            "kind": str(signature_source.get("kind") or "custom"),
            "normalized_name": _normalized_name(signature_source.get("name")),
            "occurrence": occurrence,
        },
        "change_fields": fields,
        "baseline": baseline,
        "candidate": candidate,
        "timing": _span_timing(baseline, candidate),
    }


def _root_diff(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    fields = _changed_fields(baseline, candidate, root=True)
    return {
        "baseline": _trace_root(baseline),
        "candidate": _trace_root(candidate),
        "functional_change": "changed" if fields else "unchanged",
        "change_fields": fields,
        "io": {
            "baseline_input": baseline.get("input"),
            "candidate_input": candidate.get("input"),
            "baseline_output": baseline.get("output"),
            "candidate_output": candidate.get("output"),
        },
    }


def _trace_root(trace: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": trace.get("id"),
        "project": trace.get("project"),
        "name": trace.get("name"),
        "status": trace.get("status"),
        "started": trace.get("started"),
        "duration": _number(trace.get("duration")),
        "cost": _number(trace.get("cost")),
        "metrics": trace.get("metrics") or {},
        "metadata": trace.get("metadata") or {},
    }


def _changed_fields(
    baseline: dict[str, Any], candidate: dict[str, Any], *, root: bool = False
) -> list[str]:
    fields = ("name", "status", "input", "output", "metadata", "error")
    if root:
        fields = ("name", "status", "input", "output", "metadata")
    return [
        field
        for field in fields
        if _field_value(field, baseline.get(field))
        != _field_value(field, candidate.get(field))
    ]


def _field_value(field: str, value: Any) -> Any:
    return _normalized_name(value) if field == "name" else _functional_value(value)


def _functional_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _functional_value(item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
            if not _is_ephemeral_key(str(key))
        }
    if isinstance(value, list):
        return [_functional_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_functional_value(item) for item in value)
    return value


def _is_ephemeral_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_")
    compact = normalized.replace("_", "")
    return (
        normalized in _EPHEMERAL_KEYS
        or normalized.endswith("_id")
        or compact
        in {
            "id",
            "traceid",
            "spanid",
            "parentspanid",
            "sessionid",
            "requestid",
            "runid",
            "caseid",
            "evaluationresultid",
        }
    )


def _metric_delta(
    baseline: dict[str, Any], candidate: dict[str, Any], metric: str
) -> dict[str, float | None]:
    old = _trace_metric(baseline, metric)
    new = _trace_metric(candidate, metric)
    return {"baseline": old, "candidate": new, "delta": _delta(old, new)}


def _span_timing(
    baseline: dict[str, Any] | None, candidate: dict[str, Any] | None
) -> dict[str, float | None]:
    old = _number((baseline or {}).get("duration"))
    new = _number((candidate or {}).get("duration"))
    return {"baseline_ms": old, "candidate_ms": new, "delta_ms": _delta(old, new)}


def _trace_metric(trace: dict[str, Any], metric: str) -> float | None:
    if metric in {"duration", "cost"}:
        return _number(trace.get(metric))
    metrics = trace.get("metrics") or {}
    return _number(metrics.get(metric))


def _empty_delta() -> dict[str, None]:
    return {"baseline": None, "candidate": None, "delta": None}


def _delta(old: float | None, new: float | None) -> float | None:
    return new - old if old is not None and new is not None else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return None


def _signature(span: dict[str, Any]) -> tuple[str, str]:
    return (str(span.get("kind") or "custom").casefold(), _normalized_name(span.get("name")))


def _normalized_name(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _span_id(span: dict[str, Any] | None) -> str | None:
    if not span or span.get("id") is None:
        return None
    return str(span["id"])
