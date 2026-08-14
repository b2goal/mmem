"""Thin HTTP client for the mmem daemon (Phase 5A).

`ensure()` is the single entry point: it locates the running daemon (locator
file ``<data_dir>/daemon.json``), verifies ``/health`` returns
``service == "mmem-daemon"``, and otherwise spawns a detached daemon and polls
until ready. All write/read operations then go through the daemon so the
memory pipeline (warm INT4-GPU embedder + incremental index) lives in exactly
one process.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from mmem.config import data_dir

SERVICE = "mmem-daemon"
DEFAULT_PORT = 3122
_START_TIMEOUT_S = 30.0


class DaemonError(RuntimeError):
    """Raised when the daemon is unreachable or answers with a non-mmem signature."""


def daemon_port() -> int:
    try:
        return int(os.environ.get("MMEM_DAEMON_PORT", str(DEFAULT_PORT)))
    except ValueError:
        return DEFAULT_PORT


def locator_path() -> Path:
    return data_dir() / "daemon.json"


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("mmem")
    except Exception:
        return "0.0.0"


def _read_locator() -> dict | None:
    try:
        return json.loads(locator_path().read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_locator(port: int, token: str) -> None:
    data_dir().mkdir(parents=True, exist_ok=True)
    locator_path().write_text(
        json.dumps(
            {
                "service": SERVICE,
                "version": _version(),
                "port": port,
                "token": token,
                "pid": os.getpid(),
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _unlink_locator() -> None:
    try:
        locator_path().unlink(missing_ok=True)
    except OSError:
        pass


def _http(port: int, method: str, path: str, token: str | None = None,
          payload: dict | None = None, timeout: float = 20.0,
          caller: str = "mmem-client") -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    headers = {"User-Agent": caller}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise DaemonError(f"daemon HTTP {exc.code} on {path}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DaemonError(f"daemon unreachable on {path}: {exc}") from exc
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise DaemonError(f"daemon returned non-JSON on {path}") from exc


def health(port: int | None = None, timeout: float = 3.0) -> dict | None:
    """Return the daemon health payload, or None when unreachable / wrong service."""
    port = port or daemon_port()
    try:
        body = _http(port, "GET", "/health", timeout=timeout)
    except Exception:
        return None
    if body.get("service") != SERVICE:
        return None
    return body


def _kill_pid(pid: int) -> None:
    """Best-effort terminate of a stale daemon pid holding the port."""
    if not pid or pid == os.getpid():
        return
    try:
        import signal

        os.kill(pid, signal.SIGTERM)
    except (OSError, PermissionError):
        pass
    time.sleep(0.5)


def _pid_alive(pid: int) -> bool:
    """True when an OS process with this pid actually exists (Windows-safe).

    The locator's pid is the ground truth for "is the daemon process still
    alive". A missing pid means the daemon is really gone. On Windows
    `os.kill(pid, 0)` is not a liveness probe, so use OpenProcess with
    PROCESS_QUERY_LIMITED_INFORMATION instead.
    """
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _health_poll(port: int, attempts: int = 3, timeout: float = 3.0) -> dict | None:
    """Retry /health a few times before declaring the daemon dead.

    A single probe can miss while the daemon is warming up (bound but not yet
    serving / embedder loading). One miss must not be mistaken for a dead
    daemon, or `ensure()` would kill a healthy daemon and start a respawn loop.
    """
    for _ in range(attempts):
        h = health(port, timeout=timeout)
        if h:
            return h
        time.sleep(0.3)
    return None


def ensure(timeout: float = _START_TIMEOUT_S) -> tuple[int, str]:
    """Return (port, token) of a running daemon, starting one on demand.

    A daemon whose process is alive but not yet healthy (still warming) is
    *waited for*, never killed — killing it would make every concurrent client
    respawn it and re-enter the warm-up window (the hook bridge, MCP server and
    CLI all call `ensure()` independently).
    """
    loc = _read_locator()
    if loc and loc.get("service") == SERVICE:
        port = int(loc["port"])
        pid = int(loc.get("pid") or 0)
        if _pid_alive(pid):
            h = _health_poll(port)
            if h:
                return port, str(loc["token"])
            # Process alive but not healthy yet (warming): wait, don't kill.
            deadline = time.monotonic() + timeout
            delay = 0.5
            while time.monotonic() < deadline:
                time.sleep(delay)
                delay = min(delay * 2, 3.0)
                if not _pid_alive(pid):
                    break  # daemon actually died -> respawn below
                h = health(port)
                if h:
                    return port, str(loc["token"])
            if _pid_alive(pid):
                raise DaemonError(
                    f"mmem daemon (pid {pid}) alive but unhealthy within {timeout:.0f}s "
                    f"(log: {data_dir() / 'daemon.log'})"
                )
        # Process is really gone: kill the stale pid and respawn below.
        _kill_pid(pid)

    _unlink_locator()  # stale locator (dead daemon or foreign service on the port)
    spawn_daemon()
    deadline = time.monotonic() + timeout
    delay = 0.2
    while time.monotonic() < deadline:
        time.sleep(delay)
        delay = min(delay * 2, 1.5)
        loc = _read_locator()
        if loc and loc.get("service") == SERVICE:
            h = _health_poll(int(loc["port"]))
            if h:
                return int(loc["port"]), str(loc["token"])
    raise DaemonError(f"mmem daemon did not become ready within {timeout:.0f}s "
                      f"(log: {data_dir() / 'daemon.log'})")


def spawn_daemon() -> None:
    """Start a detached daemon process; the server writes the locator when bound.

    On Windows the daemon is launched with pythonw.exe (no console attached) plus
    CREATE_NO_WINDOW, so spawning it never pops an empty "python terminal" window.
    stdio is redirected to <data_dir>/daemon.log either way.
    """
    data_dir().mkdir(parents=True, exist_ok=True)
    log_path = data_dir() / "daemon.log"
    exe = sys.executable
    kwargs = {}
    if os.name == "nt":
        candidate = Path(sys.executable).with_name("pythonw.exe")
        if candidate.exists():
            exe = str(candidate)
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    with log_path.open("ab") as logf:
        subprocess.Popen(
            [exe, "-m", "mmem.server", "--detach"],
            cwd=os.getcwd(),
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=logf,
            **kwargs,
        )


def request(method: str, path: str, payload: dict | None = None,
            timeout: float = 120.0, caller: str = "mmem-client") -> dict:
    port, token = ensure()
    return _http(port, method, path, token=token, payload=payload,
                 timeout=timeout, caller=caller)


def observe(*, content: str, session_id: str = "", project: str,
            hook_type: str = "observation", source_type: str = "observation",
            metadata: dict | None = None, timeout: float = 20.0,
            caller: str = "mmem-client") -> dict:
    """Append a trace unit. `session_id` is optional: omit it when the caller
    has no real session identity (e.g. the hook bridge) — the daemon stores the
    unit without a session instead of receiving a fabricated value."""
    return request("POST", "/observe", {
        "content": content, "session_id": session_id, "project": project,
        "hook_type": hook_type, "source_type": source_type,
        "metadata": metadata or {},
    }, timeout=timeout, caller=caller)


def save(*, content: str, session_id: str = "manual", project: str = "",
         memory_type: str = "fact", concepts: str = "", files: str = "",
         supersedes: str = "", supersedes_reason: str = "",
         caller: str = "mmem-client") -> dict:
    return request("POST", "/save", {
        "content": content, "session_id": session_id, "project": project,
        "memory_type": memory_type, "concepts": concepts, "files": files,
        "supersedes": supersedes, "supersedes_reason": supersedes_reason,
    }, caller=caller)


def invalidate(*, observation_id: str, reason: str, superseded_by: str = "",
               session_id: str = "manual", caller: str = "mmem-client") -> dict:
    return request("POST", "/invalidate", {
        "observation_id": observation_id, "reason": reason,
        "superseded_by": superseded_by, "session_id": session_id,
    }, caller=caller)


def reactivate(*, observation_id: str, session_id: str = "manual",
               reason: str = "reactivated by agent",
               caller: str = "mmem-client") -> dict:
    return request("POST", "/reactivate", {
        "observation_id": observation_id, "session_id": session_id,
        "reason": reason,
    }, caller=caller)


def recall(query: str, *, limit: int = 10, project: str = "",
           token_budget: int = 0, format: str = "full",
           include_invalid: bool = False, include_meta: bool = False) -> dict:
    return request("GET", "/recall", {"query": query, "limit": limit,
                                      "project": project,
                                      "token_budget": token_budget,
                                      "format": format,
                                      "include_invalid": include_invalid,
                                      "include_meta": include_meta})


def smart_search(query: str, *, limit: int = 10, project: str = "",
                 expand_ids: str = "", token_budget: int = 0,
                 format: str = "full", include_invalid: bool = False,
                 include_meta: bool = False) -> dict:
    return request("GET", "/smart_search", {"query": query, "limit": limit,
                                            "project": project, "expand_ids": expand_ids,
                                            "token_budget": token_budget, "format": format,
                                            "include_invalid": include_invalid,
                                            "include_meta": include_meta})


def sessions(project: str = "") -> dict:
    return request("GET", "/sessions", {"project": project})


def explain(query: str = "", project: str = "") -> dict:
    return request("GET", "/explain", {"query": query, "project": project})


def stats() -> dict:
    return request("GET", "/stats")


def index_rebuild(project: str = "") -> dict:
    return request("POST", "/index/rebuild", {"project": project}, timeout=600)


def shutdown() -> dict:
    return request("POST", "/shutdown", timeout=10)


def is_running() -> bool:
    return health() is not None
