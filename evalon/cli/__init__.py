"""Evalon command-line interface."""

from evalon.cli.main import main
from evalon.cli.util import (
    COMMANDS,
    ExitCode,
    _finalize_run_exit,
    _threshold_failure,
    _wait_for_run,
)

__all__ = [
    "COMMANDS",
    "ExitCode",
    "_finalize_run_exit",
    "_threshold_failure",
    "_wait_for_run",
    "main",
]
