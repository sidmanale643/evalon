"""Local semantic clustering for observed traces.

Trace rows remain immutable. Embeddings and cluster assignments are derived data
that can be discarded and rebuilt at any time.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import struct
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from evalon.common.errors import EvalonStorageError
from evalon.storage import SqliteStorage

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_SIMILARITY = 0.78
DEFAULT_NEIGHBORS = 5
DEFAULT_LIMIT = 500


class Embedder(Protocol):
    """Small interface that keeps clustering independent from one model runtime."""

    model_name: str

    def embed(self, documents: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class TraceDocument:
    trace_id: str
    project: str
    name: str
    status: str
    text: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class ClusterMember:
    trace_id: str
    trace_name: str
    trace_status: str
    similarity: float
    representative: bool


@dataclass(frozen=True, slots=True)
class TraceCluster:
    id: str
    label: str
    representative_trace_id: str
    members: tuple[ClusterMember, ...]


@dataclass(frozen=True, slots=True)
class ClusterResult:
    run_id: str
    project: str
    status: str | None
    model: str
    similarity_threshold: float
    neighbors: int
    trace_count: int
    noise_count: int
    created_at: str
    clusters: tuple[TraceCluster, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "project": self.project,
            "status": self.status,
            "model": self.model,
            "similarity_threshold": self.similarity_threshold,
            "neighbors": self.neighbors,
            "trace_count": self.trace_count,
            "cluster_count": len(self.clusters),
            "noise_count": self.noise_count,
            "created_at": self.created_at,
            "clusters": [
                {
                    "id": cluster.id,
                    "label": cluster.label,
                    "representative_trace_id": cluster.representative_trace_id,
                    "size": len(cluster.members),
                    "members": [
                        {
                            "trace_id": member.trace_id,
                            "trace_name": member.trace_name,
                            "trace_status": member.trace_status,
                            "similarity": member.similarity,
                            "representative": member.representative,
                        }
                        for member in cluster.members
                    ],
                }
                for cluster in self.clusters
            ],
        }


class FastEmbedder:
    """Lazy local ONNX embedding model powered by the optional fastembed extra."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None

    def embed(self, documents: Sequence[str]) -> list[list[float]]:
        if not documents:
            return []
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise ValueError(
                    "Semantic clustering requires the optional clustering extra. "
                    "Install it with `uv sync --extra clustering`."
                ) from exc
            self._model = TextEmbedding(model_name=self.model_name)
        return [_normalized(vector.tolist()) for vector in self._model.embed(documents)]


class TraceClusterStore:
    """Persistence for rebuildable embeddings and cluster assignments."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()

    def initialize(self) -> None:
        try:
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS trace_embeddings (
                        trace_id TEXT NOT NULL,
                        model TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        dimensions INTEGER NOT NULL,
                        embedding BLOB NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (trace_id, model),
                        FOREIGN KEY (trace_id) REFERENCES traces(id) ON DELETE CASCADE
                    );
                    CREATE TABLE IF NOT EXISTS trace_cluster_runs (
                        id TEXT PRIMARY KEY,
                        project TEXT NOT NULL,
                        status_filter TEXT,
                        model TEXT NOT NULL,
                        similarity_threshold REAL NOT NULL,
                        neighbors INTEGER NOT NULL,
                        trace_count INTEGER NOT NULL,
                        noise_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS trace_cluster_assignments (
                        run_id TEXT NOT NULL,
                        cluster_id TEXT NOT NULL,
                        label TEXT NOT NULL,
                        trace_id TEXT NOT NULL,
                        trace_name TEXT NOT NULL,
                        trace_status TEXT NOT NULL,
                        similarity REAL NOT NULL,
                        representative INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (run_id, trace_id),
                        FOREIGN KEY (run_id) REFERENCES trace_cluster_runs(id)
                            ON DELETE CASCADE,
                        FOREIGN KEY (trace_id) REFERENCES traces(id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_trace_cluster_runs_scope
                        ON trace_cluster_runs(project, status_filter, created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_trace_cluster_assignments_cluster
                        ON trace_cluster_assignments(run_id, cluster_id);
                    """
                )
        except sqlite3.Error as exc:
            raise EvalonStorageError(
                f"Failed to initialize semantic clustering in {self.path}"
            ) from exc

    def cached_embeddings(
        self, documents: Sequence[TraceDocument], model: str
    ) -> dict[str, list[float]]:
        if not documents:
            return {}
        hashes = {document.trace_id: document.content_hash for document in documents}
        placeholders = ",".join("?" for _ in documents)
        params = [model, *(document.trace_id for document in documents)]
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    f"""
                    SELECT trace_id, content_hash, dimensions, embedding
                    FROM trace_embeddings
                    WHERE model = ? AND trace_id IN ({placeholders})
                    """,
                    params,
                ).fetchall()
        except sqlite3.Error as exc:
            raise EvalonStorageError(
                f"Failed to read cached trace embeddings from {self.path}"
            ) from exc
        return {
            str(row["trace_id"]): _unpack_embedding(
                row["embedding"], int(row["dimensions"])
            )
            for row in rows
            if str(row["content_hash"]) == hashes.get(str(row["trace_id"]))
        }

    def save_embeddings(
        self,
        documents: Sequence[TraceDocument],
        model: str,
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Embedding count does not match trace document count")
        now = _now()
        rows = []
        for document, embedding in zip(documents, embeddings, strict=True):
            vector = _normalized(embedding)
            rows.append(
                (
                    document.trace_id,
                    model,
                    document.content_hash,
                    len(vector),
                    _pack_embedding(vector),
                    now,
                )
            )
        try:
            with self._connect() as connection:
                connection.executemany(
                    """
                    INSERT INTO trace_embeddings
                        (trace_id, model, content_hash, dimensions, embedding, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(trace_id, model) DO UPDATE SET
                        content_hash=excluded.content_hash,
                        dimensions=excluded.dimensions,
                        embedding=excluded.embedding,
                        updated_at=excluded.updated_at
                    """,
                    rows,
                )
        except sqlite3.Error as exc:
            raise EvalonStorageError(
                f"Failed to cache trace embeddings in {self.path}"
            ) from exc

    def save_result(self, result: ClusterResult) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO trace_cluster_runs
                        (id, project, status_filter, model, similarity_threshold,
                         neighbors, trace_count, noise_count, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.run_id,
                        result.project,
                        result.status,
                        result.model,
                        result.similarity_threshold,
                        result.neighbors,
                        result.trace_count,
                        result.noise_count,
                        result.created_at,
                    ),
                )
                rows = []
                for cluster in result.clusters:
                    for member in cluster.members:
                        rows.append(
                            (
                                result.run_id,
                                cluster.id,
                                cluster.label,
                                member.trace_id,
                                member.trace_name,
                                member.trace_status,
                                member.similarity,
                                int(member.representative),
                            )
                        )
                connection.executemany(
                    """
                    INSERT INTO trace_cluster_assignments
                        (run_id, cluster_id, label, trace_id, trace_name,
                         trace_status, similarity, representative)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                self._prune_runs(connection, result.project, result.status)
        except sqlite3.Error as exc:
            raise EvalonStorageError(
                f"Failed to save semantic trace clusters in {self.path}"
            ) from exc

    def latest_result(
        self, project: str, status: str | None = "error"
    ) -> ClusterResult | None:
        if not self.path.is_file():
            return None
        uri = f"file:{self.path.resolve()}?mode=ro"
        try:
            with sqlite3.connect(uri, uri=True) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA query_only = ON")
                tables = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                if "trace_cluster_runs" not in tables:
                    return None
                if status is None:
                    status_condition = "status_filter IS NULL"
                    params: list[Any] = [project]
                else:
                    status_condition = "status_filter = ?"
                    params = [project, status]
                row = connection.execute(
                    f"""
                    SELECT * FROM trace_cluster_runs
                    WHERE project = ? AND {status_condition}
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    params,
                ).fetchone()
                if row is None:
                    return None
                assignments = connection.execute(
                    """
                    SELECT * FROM trace_cluster_assignments
                    WHERE run_id = ?
                    ORDER BY cluster_id, representative DESC, similarity DESC,
                             trace_id
                    """,
                    (row["id"],),
                ).fetchall()
        except sqlite3.Error as exc:
            raise EvalonStorageError(
                f"Failed to read semantic trace clusters from {self.path}"
            ) from exc
        return _result_from_rows(row, assignments)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path))
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    @staticmethod
    def _prune_runs(
        connection: sqlite3.Connection, project: str, status: str | None
    ) -> None:
        if status is None:
            status_condition = "status_filter IS NULL"
            params: list[Any] = [project]
        else:
            status_condition = "status_filter = ?"
            params = [project, status]
        old_rows = connection.execute(
            f"""
            SELECT id FROM trace_cluster_runs
            WHERE project = ? AND {status_condition}
            ORDER BY created_at DESC LIMIT -1 OFFSET 5
            """,
            params,
        ).fetchall()
        connection.executemany(
            "DELETE FROM trace_cluster_runs WHERE id = ?",
            [(row["id"],) for row in old_rows],
        )


class TraceClusteringService:
    def __init__(
        self,
        database: str | Path,
        *,
        embedder: Embedder | None = None,
    ) -> None:
        self.database = Path(database).expanduser()
        self.trace_storage = SqliteStorage(self.database)
        self.cluster_store = TraceClusterStore(self.database)
        self.embedder = embedder or FastEmbedder()

    def cluster(
        self,
        *,
        project: str,
        status: str | None = "error",
        limit: int = DEFAULT_LIMIT,
        similarity_threshold: float = DEFAULT_SIMILARITY,
        neighbors: int = DEFAULT_NEIGHBORS,
        min_cluster_size: int = 2,
    ) -> ClusterResult:
        project = project.strip()
        if not project:
            raise ValueError("Project is required for semantic trace clustering")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("Similarity threshold must be between 0 and 1")
        if neighbors < 1:
            raise ValueError("Neighbors must be at least 1")
        if min_cluster_size < 2:
            raise ValueError("Minimum cluster size must be at least 2")
        if limit < 1:
            raise ValueError("Trace limit must be at least 1")

        traces = self.trace_storage.query(
            project=project,
            status=status,
            limit=limit,
        )
        documents = [build_trace_document(trace) for trace in traces]
        self.cluster_store.initialize()

        cached = self.cluster_store.cached_embeddings(
            documents, self.embedder.model_name
        )
        missing = [
            document for document in documents if document.trace_id not in cached
        ]
        if missing:
            generated = self.embedder.embed([document.text for document in missing])
            self.cluster_store.save_embeddings(
                missing, self.embedder.model_name, generated
            )
            cached.update(
                {
                    document.trace_id: _normalized(vector)
                    for document, vector in zip(missing, generated, strict=True)
                }
            )

        vectors = [cached[document.trace_id] for document in documents]
        groups = _mutual_neighbor_groups(
            vectors,
            similarity_threshold=similarity_threshold,
            neighbors=neighbors,
        )
        result = _build_result(
            documents,
            vectors,
            groups,
            project=project,
            status=status,
            model=self.embedder.model_name,
            similarity_threshold=similarity_threshold,
            neighbors=neighbors,
            min_cluster_size=min_cluster_size,
        )
        self.cluster_store.save_result(result)
        return result


def build_trace_document(trace: dict[str, Any]) -> TraceDocument:
    """Build stable, low-noise text from the semantic parts of a trace."""
    spans = trace.get("spans") or []
    tools = [
        str(span.get("name"))
        for span in spans
        if span.get("kind") == "tool" and span.get("name")
    ]
    errors = [
        _compact(span.get("error"), 1_500)
        for span in spans
        if span.get("error") is not None
    ]
    sections = [
        f"TRACE NAME\n{trace.get('name') or 'unnamed'}",
        f"INPUT\n{_compact(trace.get('input'), 4_000)}",
        f"OUTPUT\n{_compact(trace.get('output'), 4_000)}",
    ]
    if tools:
        sections.append(f"TOOLS IN ORDER\n{' -> '.join(tools[:100])}")
    if errors:
        rendered_errors = "\n".join(errors[:20])
        sections.append(f"ERRORS\n{rendered_errors}")
    text = "\n\n".join(sections)
    return TraceDocument(
        trace_id=str(trace["id"]),
        project=str(trace.get("project") or ""),
        name=str(trace.get("name") or "unnamed"),
        status=str(trace.get("status") or "unknown"),
        text=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def _compact(value: Any, limit: int) -> str:
    if value is None:
        return "none"
    if isinstance(value, str):
        rendered = value
    else:
        try:
            rendered = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            rendered = str(value)
    rendered = " ".join(rendered.split())
    if len(rendered) <= limit:
        return rendered
    return f"{rendered[: limit - 1]}…"


def _mutual_neighbor_groups(
    vectors: Sequence[Sequence[float]],
    *,
    similarity_threshold: float,
    neighbors: int,
) -> list[list[int]]:
    count = len(vectors)
    if count == 0:
        return []
    scores = [[0.0] * count for _ in range(count)]
    nearest: list[set[int]] = []
    for left in range(count):
        ranked: list[tuple[float, int]] = []
        for right in range(count):
            if left == right:
                scores[left][right] = 1.0
                continue
            score = _dot(vectors[left], vectors[right])
            scores[left][right] = score
            ranked.append((score, right))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        nearest.append({index for _, index in ranked[:neighbors]})

    parents = list(range(count))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    for left in range(count):
        for right in nearest[left]:
            if left in nearest[right] and scores[left][right] >= similarity_threshold:
                union(left, right)

    grouped: dict[int, list[int]] = {}
    for index in range(count):
        grouped.setdefault(find(index), []).append(index)
    return list(grouped.values())


def _build_result(
    documents: Sequence[TraceDocument],
    vectors: Sequence[Sequence[float]],
    groups: Iterable[list[int]],
    *,
    project: str,
    status: str | None,
    model: str,
    similarity_threshold: float,
    neighbors: int,
    min_cluster_size: int,
) -> ClusterResult:
    kept = [group for group in groups if len(group) >= min_cluster_size]
    kept.sort(
        key=lambda group: (
            -len(group),
            min(documents[index].trace_id for index in group),
        )
    )
    clusters: list[TraceCluster] = []
    for number, group in enumerate(kept, start=1):
        representative_index = _medoid(group, vectors)
        representative = documents[representative_index]
        common_name = Counter(documents[index].name for index in group).most_common(1)[
            0
        ][0]
        members = sorted(
            (
                ClusterMember(
                    trace_id=documents[index].trace_id,
                    trace_name=documents[index].name,
                    trace_status=documents[index].status,
                    similarity=_dot(vectors[index], vectors[representative_index]),
                    representative=index == representative_index,
                )
                for index in group
            ),
            key=lambda member: (
                not member.representative,
                -member.similarity,
                member.trace_id,
            ),
        )
        clusters.append(
            TraceCluster(
                id=f"cluster_{number:03d}",
                label=common_name,
                representative_trace_id=representative.trace_id,
                members=tuple(members),
            )
        )
    clustered_count = sum(len(cluster.members) for cluster in clusters)
    return ClusterResult(
        run_id=f"cluster_run_{uuid.uuid4().hex}",
        project=project,
        status=status,
        model=model,
        similarity_threshold=similarity_threshold,
        neighbors=neighbors,
        trace_count=len(documents),
        noise_count=len(documents) - clustered_count,
        created_at=_now(),
        clusters=tuple(clusters),
    )


def _medoid(group: Sequence[int], vectors: Sequence[Sequence[float]]) -> int:
    return max(
        group,
        key=lambda candidate: (
            sum(_dot(vectors[candidate], vectors[other]) for other in group),
            -candidate,
        ),
    )


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left, right, strict=True))))


def _normalized(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        raise ValueError("Embedding model returned a zero vector")
    return [value / norm for value in values]


def _pack_embedding(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack_embedding(value: bytes, dimensions: int) -> list[float]:
    if len(value) != dimensions * 4:
        raise EvalonStorageError("Cached trace embedding has an invalid size")
    return _normalized(struct.unpack(f"<{dimensions}f", value))


def _result_from_rows(
    run: sqlite3.Row, assignments: Sequence[sqlite3.Row]
) -> ClusterResult:
    grouped: dict[str, list[sqlite3.Row]] = {}
    for assignment in assignments:
        grouped.setdefault(str(assignment["cluster_id"]), []).append(assignment)
    clusters = []
    for cluster_id, rows in grouped.items():
        representative = next(row for row in rows if row["representative"])
        clusters.append(
            TraceCluster(
                id=cluster_id,
                label=str(rows[0]["label"]),
                representative_trace_id=str(representative["trace_id"]),
                members=tuple(
                    ClusterMember(
                        trace_id=str(row["trace_id"]),
                        trace_name=str(row["trace_name"]),
                        trace_status=str(row["trace_status"]),
                        similarity=float(row["similarity"]),
                        representative=bool(row["representative"]),
                    )
                    for row in rows
                ),
            )
        )
    return ClusterResult(
        run_id=str(run["id"]),
        project=str(run["project"]),
        status=run["status_filter"],
        model=str(run["model"]),
        similarity_threshold=float(run["similarity_threshold"]),
        neighbors=int(run["neighbors"]),
        trace_count=int(run["trace_count"]),
        noise_count=int(run["noise_count"]),
        created_at=str(run["created_at"]),
        clusters=tuple(clusters),
    )


def _now() -> str:
    return datetime.now(UTC).isoformat()
