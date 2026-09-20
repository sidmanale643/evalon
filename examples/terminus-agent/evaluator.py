"""Offline structural evaluator for the Terminus trace bridge."""

from __future__ import annotations

from typing import Any

from evalon.evals.models import EvaluationContext


def trace_bridge_complete(context: EvaluationContext) -> dict[str, Any]:
    events = [item.get("type") for item in context.events if isinstance(item, dict)]
    output = (
        context.candidate_output if isinstance(context.candidate_output, dict) else {}
    )
    has_lifecycle = {"terminus.agent.started", "terminus.agent.finished"}.issubset(
        events
    )
    has_response = isinstance(output.get("final_response"), str)
    return {
        "passed": has_lifecycle and has_response,
        "label": "pass" if has_lifecycle and has_response else "fail",
        "reason": "Terminus lifecycle and final response were captured"
        if has_lifecycle and has_response
        else "Terminus trace bridge omitted lifecycle or final response",
        "evidence": [{"events": events, "has_final_response": has_response}],
    }
