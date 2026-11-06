"""Load and unload the Qwen teacher through the llama.cpp router.

The router process stays up. This module never stops a container, never
edits a preset, and never loads or unloads the SmolLM2-135M-Instruct preset.
The default is load-on-demand: load only for a teacher window, then unload
in ``finally``. A run does not load the teacher again at the end.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Callable

QWEN_MODEL_ID = "Qwen 3.8 27B UD-Q3_K_XL"
PROTECTED_PRESET = "SmolLM2-135M-Instruct"


class RouterError(RuntimeError):
    pass


def router_root(base_url: str) -> str:
    """Drop a trailing ``/v1`` so router routes such as ``/models/unload`` resolve."""
    root = (base_url or "").rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    if not root:
        raise RouterError("teacher base_url is empty")
    return root


def assert_managed_model(model_id: str) -> str:
    name = str(model_id or "").strip()
    if not name:
        raise RouterError("teacher model id is empty")
    if name == PROTECTED_PRESET or PROTECTED_PRESET in name:
        raise RouterError(f"refusing to load or unload protected preset {PROTECTED_PRESET}")
    return name


def model_status(root: str, model_id: str, opener: Callable | None = None) -> str:
    """Return the router status value for ``model_id`` (``loaded``, ``unloaded``, or ``missing``)."""
    model_id = assert_managed_model(model_id)
    url = router_root(root) + "/v1/models"
    request = urllib.request.Request(url, method="GET")
    open_fn = opener or urllib.request.urlopen
    with open_fn(request, timeout=30) as response:
        payload = json.loads(response.read().decode())
    for row in payload.get("data") or []:
        if row.get("id") == model_id or model_id in (row.get("aliases") or []):
            return str((row.get("status") or {}).get("value") or "missing")
    return "missing"


def _post(root: str, path: str, model_id: str, opener: Callable | None = None) -> dict:
    model_id = assert_managed_model(model_id)
    url = router_root(root) + path
    body = json.dumps({"model": model_id}).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=180) as response:
            raw = response.read().decode()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:400]
        # Loading a model that is already up is not a failure.
        # Unloading a model that is already down is not a failure.
        if exc.code == 400 and "already running" in detail:
            return {"success": True, "already": True}
        if exc.code == 400 and path.endswith("/unload") and "not running" in detail:
            return {"success": True, "already": False}
        raise RouterError(f"POST {path} failed: HTTP {exc.code}: {detail}") from exc
    if not raw:
        return {"success": True}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"success": True, "body": raw[:200]}


def load_model(root: str, model_id: str, opener: Callable | None = None, timeout_s: float = 180.0) -> str:
    """Ask the router to load ``model_id`` and wait until it reports loaded."""
    _post(root, "/models/load", model_id, opener=opener)
    deadline = time.time() + timeout_s
    last = "missing"
    while time.time() < deadline:
        last = model_status(root, model_id, opener=opener)
        if last == "loaded":
            return last
        time.sleep(1.0)
    raise RouterError(f"model {model_id} did not load (status={last})")


def unload_model(root: str, model_id: str, opener: Callable | None = None, timeout_s: float = 120.0) -> str:
    """Unload ``model_id`` and wait until the router no longer reports it loaded."""
    _post(root, "/models/unload", model_id, opener=opener)
    deadline = time.time() + timeout_s
    last = "loaded"
    while time.time() < deadline:
        last = model_status(root, model_id, opener=opener)
        if last != "loaded":
            return last
        time.sleep(1.0)
    raise RouterError(f"model {model_id} stayed loaded after unload")


@contextmanager
def teacher_window(
    base_url: str,
    model_id: str,
    enabled: bool = True,
    opener: Callable | None = None,
    times: dict | None = None,
    timeout_s: float = 180.0,
):
    """Load the teacher if needed, then always unload it.

    ``enabled`` is the ``free_teacher_vram`` flag. When it is false the router
    is not called. When it is true the model is unloaded on the way out even
    if this process found it already loaded. ``times`` receives ``load_seconds``
    and ``unload_seconds`` when the caller wants them.
    """
    if not enabled:
        yield {"enabled": False, "loaded": False}
        return
    root = router_root(base_url)
    name = assert_managed_model(model_id)
    try:
        started = time.perf_counter()
        if model_status(root, name, opener=opener) != "loaded":
            load_model(root, name, opener=opener, timeout_s=timeout_s)
        if times is not None:
            times["load_seconds"] = time.perf_counter() - started
        yield {"enabled": True, "loaded": True, "model": name}
    finally:
        started = time.perf_counter()
        unload_model(root, name, opener=opener)
        if times is not None:
            times["unload_seconds"] = time.perf_counter() - started
