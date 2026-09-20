"""Minimal support agent used as an Evalon suite target.

The suite ``target`` is ``agent:run_case``. Evalon loads that callable and
passes each dataset case's ``input`` value.
"""

from __future__ import annotations

from typing import Any


def run_case(case_input: dict[str, Any]) -> dict[str, str]:
    """Return a deterministic answer for regression-style cases."""
    question = str(case_input.get("question", "")).casefold()
    if "refund" in question:
        return {"answer": "Refunds are available within 30 days."}
    if "order" in question:
        return {"answer": "Your order has been delivered."}
    return {"answer": "I can help with refunds and order status."}
