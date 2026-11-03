"""Proposer completions through the local OpenCode service (Go subscription).

Uses ``docker exec`` against a running OpenCode container. Auth stays inside
that container; this module never reads auth.json or service.json.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


class OpenCodeError(RuntimeError):
    pass


def _collect_text_from_ndjson(raw: str) -> str:
    chunks: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") != "text":
            continue
        part = row.get("part") or {}
        text = part.get("text")
        if text:
            chunks.append(str(text))
    return "\n".join(chunks).strip()


def complete_opencode(
    *,
    container: str,
    model: str,
    prompt: str,
    timeout: float = 300.0,
) -> str:
    """One proposer turn via ``opencode run --format json --auto``."""
    if not container or not model:
        raise OpenCodeError("opencode container and model are required")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as handle:
        handle.write(prompt)
        host_path = Path(handle.name)
    remote = "/tmp/tardigrad-proposer-prompt.txt"
    try:
        cp = subprocess.run(
            ["docker", "cp", str(host_path), f"{container}:{remote}"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if cp.returncode != 0:
            raise OpenCodeError(f"docker cp failed: {cp.stderr.strip() or cp.stdout.strip()}")
        cmd = [
            "docker",
            "exec",
            container,
            "opencode",
            "run",
            "-m",
            model,
            "-f",
            remote,
            "--format",
            "json",
            "--auto",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "")[:800]
            raise OpenCodeError(f"opencode run failed: {detail}")
        text = _collect_text_from_ndjson(proc.stdout)
        if not text:
            text = proc.stdout.strip()
        return text
    finally:
        host_path.unlink(missing_ok=True)
        subprocess.run(
            ["docker", "exec", container, "rm", "-f", remote],
            capture_output=True,
            timeout=30,
        )
