"""Launch Evalon's local API and browser development server together."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from evalon.common.paths import default_db_path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local API and Vite server until either process exits."""
    parser = argparse.ArgumentParser(
        prog="evalon --web",
        description="Start Evalon's local API and browser UI.",
    )
    parser.add_argument(
        "--database",
        default=str(default_db_path()),
        metavar="PATH",
        help="SQLite database path (defaults to EVALON_DB or ~/.evalon/evalon-runs.sqlite).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="API host")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    parser.add_argument("--frontend-host", default="127.0.0.1", help="Vite host")
    parser.add_argument("--frontend-port", type=int, default=5173, help="Vite port")
    args = parser.parse_args(argv)

    frontend = Path(__file__).resolve().parents[2] / "frontend"
    if not frontend.is_dir():
        parser.error(f"browser UI was not found at {frontend}")
    if not (frontend / "node_modules").is_dir():
        parser.error(f"browser UI dependencies are missing; run `npm install` in {frontend}")
    npm = shutil.which("npm")
    if npm is None:
        parser.error("npm is required to run the browser UI")

    api = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "evalon.web",
            str(Path(args.database).expanduser()),
            "--host",
            args.host,
            "--port",
            str(args.port),
        ],
        start_new_session=True,
    )
    frontend_process = subprocess.Popen(
        [
            npm,
            "run",
            "dev",
            "--",
            "--host",
            args.frontend_host,
            "--port",
            str(args.frontend_port),
        ],
        cwd=frontend,
        start_new_session=True,
    )
    print(f"Evalon web UI: http://{args.frontend_host}:{args.frontend_port}")
    print("Press Ctrl-C to stop the API and browser UI.")

    try:
        while True:
            api_status = api.poll()
            frontend_status = frontend_process.poll()
            if api_status is not None:
                return api_status
            if frontend_status is not None:
                return frontend_status
            time.sleep(0.1)
    except KeyboardInterrupt:
        return 0
    finally:
        for process in (frontend_process, api):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in (frontend_process, api):
            try:
                process.wait(timeout=5)
            except KeyboardInterrupt:
                continue
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
