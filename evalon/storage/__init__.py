"""Durable local storage for traces and evaluation data."""

from __future__ import annotations

from typing import Any

from evalon.storage.jsonl import JsonlStorage
from evalon.storage.sqlite import SqliteStorage

__all__ = ["EvalStore", "JsonlStorage", "SqliteStorage"]


def __getattr__(name: str) -> Any:
    if name == "EvalStore":
        from evalon.storage.eval_store import EvalStore

        return EvalStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
