"""Timestamped progress lines and stall watchdog for long GPU jobs."""

from __future__ import annotations

import faulthandler
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any


class ProgressLog:
    def __init__(self, log_path: Path | None, *, stall_seconds: float = 900.0) -> None:
        self._path = log_path
        self._stall_seconds = float(stall_seconds)
        self._last = time.monotonic()
        self._lock = threading.Lock()
        self._watchdog: threading.Timer | None = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        faulthandler.enable()
        self._arm_watchdog()

    def _arm_watchdog(self) -> None:
        if self._stall_seconds <= 0:
            return
        self._watchdog = threading.Timer(self._stall_seconds, self._on_stall)
        self._watchdog.daemon = True
        self._watchdog.start()

    def _on_stall(self) -> None:
        with self._lock:
            idle = time.monotonic() - self._last
        if idle < self._stall_seconds * 0.95:
            self._arm_watchdog()
            return
        msg = f"WATCHDOG: no progress for {idle:.0f}s (limit {self._stall_seconds:.0f}s)\n"
        sys.stderr.write(msg)
        sys.stderr.flush()
        if self._path is not None:
            with self._path.open("a") as handle:
                handle.write(msg)
        stack_path = self._path.parent / "watchdog_stack.txt" if self._path else Path("watchdog_stack.txt")
        stack_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import subprocess

            with stack_path.open("w") as handle:
                subprocess.run(
                    ["py-spy", "dump", "--pid", str(os.getpid())],
                    stdout=handle,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
        except Exception:
            with stack_path.open("w") as handle:
                faulthandler.dump_traceback(file=handle, all_threads=True)
        os.kill(os.getpid(), signal.SIGTERM)

    def line(self, stage: str, **fields: Any) -> None:
        payload = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage, **fields}
        text = json.dumps(payload, default=str)
        with self._lock:
            self._last = time.monotonic()
            print(text, flush=True)
            if self._path is not None:
                with self._path.open("a") as handle:
                    handle.write(text + "\n")
        if self._watchdog is not None:
            self._watchdog.cancel()
        self._arm_watchdog()

    def close(self) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
