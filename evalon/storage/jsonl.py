"""JSONL trace storage backend."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from evalon.common.errors import EvalonStorageError
from evalon.common.json import sanitize


class JsonlStorage:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._lock = threading.Lock()

    def write(self, trace: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(
                sanitize(trace), ensure_ascii=False, separators=(",", ":")
            )
            with self._lock, self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as exc:
            raise EvalonStorageError(
                f"Failed to write Evalon trace to {self.path}"
            ) from exc

    def write_session(self, session: dict[str, Any]) -> None:
        raise EvalonStorageError(
            "JsonlStorage does not support session queries. Use SqliteStorage."
        )

    def query(self, **kwargs: Any) -> list[dict[str, Any]]:
        raise EvalonStorageError(
            "JsonlStorage does not support queries. Use SqliteStorage."
        )

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        raise EvalonStorageError(
            "JsonlStorage does not support trace lookups. Use SqliteStorage."
        )

    def count(self, **kwargs: Any) -> int:
        raise EvalonStorageError(
            "JsonlStorage does not support count. Use SqliteStorage."
        )

    def delete_trace(self, trace_id: str) -> bool:
        raise EvalonStorageError(
            "JsonlStorage does not support delete. Use SqliteStorage."
        )

    def query_sessions(self, **kwargs: Any) -> list[dict[str, Any]]:
        raise EvalonStorageError(
            "JsonlStorage does not support session queries. Use SqliteStorage."
        )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        raise EvalonStorageError(
            "JsonlStorage does not support session lookups. Use SqliteStorage."
        )

    def query_metrics(self, **kwargs: Any) -> list[dict[str, Any]]:
        raise EvalonStorageError(
            "JsonlStorage does not support metric queries. Use SqliteStorage."
        )

    # Incremental flush no-ops (live observability requires SQLite)
    def upsert_session(self, session: dict[str, Any]) -> None:
        return None

    def upsert_trace_header(self, trace: dict[str, Any]) -> None:
        return None

    def upsert_span(self, span: dict[str, Any]) -> None:
        return None

    def append_event(self, trace_id: str, event: dict[str, Any]) -> None:
        return None

    def upsert_metrics(self, trace_id: str, metrics: dict[str, Any]) -> None:
        return None

    def finalize_trace(self, trace: dict[str, Any]) -> None:
        self.write(trace)

    def finalize_session(self, session: dict[str, Any]) -> None:
        return None
