"""Default local paths used by Evalon.

Evalon stores all durable data in one system-level directory:

    ~/.evalon/evalon-runs.sqlite

Traces, datasets, suites, judges, and evaluation runs share that single SQLite
file. Isolate workloads with the ``project`` field on suites/traces — not with
separate database files per repo or harness.

Override only when you intentionally need isolation (tests, one-off experiments):

- ``EVALON_HOME`` — data directory (default ``~/.evalon``)
- ``EVALON_DB`` — full path to the SQLite file
- CLI ``--database PATH`` / SDK ``output=...``
"""

from __future__ import annotations

import os
from pathlib import Path

EVALON_HOME = Path.home() / ".evalon"
DEFAULT_DB_NAME = "evalon-runs.sqlite"
DEFAULT_DB_PATH = EVALON_HOME / DEFAULT_DB_NAME
ENV_HOME = "EVALON_HOME"
ENV_DB = "EVALON_DB"


def evalon_home() -> Path:
    """Return (and create) the system-level Evalon data directory."""
    path = Path(os.getenv(ENV_HOME, EVALON_HOME)).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_db_path() -> Path:
    """Return the single shared local SQLite database path.

    Resolution order:
    1. ``EVALON_DB`` if set (expanded and resolved)
    2. ``$EVALON_HOME/evalon-runs.sqlite`` (or ``~/.evalon/evalon-runs.sqlite``)
    """
    override = os.getenv(ENV_DB)
    if override:
        return Path(override).expanduser().resolve()
    return (evalon_home() / DEFAULT_DB_NAME).resolve()
