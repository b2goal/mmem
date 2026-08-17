"""Codex lifecycle hook bridge for mmem.

Codex launches this module with one JSON payload on stdin.  The command is
intentionally fail-open and talks to the already-running mmem daemon directly;
it never starts ``mmem.mcp`` and never writes to stdout (stdout is reserved for
Codex hook responses).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from mmem.hook_payload import build_observation


REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK_START_TIMEOUT_S = 3.0
HOOK_OBSERVE_TIMEOUT_S = 10.0


def _ensure_env() -> None:
    os.environ.setdefault("MMEM_DATA_DIR", str(REPO_ROOT / ".mmem-data"))
    os.environ.setdefault("MMEM_EMBED_BACKEND", "openvino")
    os.environ.setdefault("MMEM_OV_DEVICE", "GPU")
    os.environ.setdefault("MMEM_OV_INT4", "1")
    os.environ.setdefault("MMEM_OV_CACHE", str(REPO_ROOT / ".cache" / "ov"))


def _git_root(cwd: str) -> Path:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd or str(REPO_ROOT),
            capture_output=True,
            timeout=1,
            check=False,
        )
        if result.returncode == 0:
            return Path(result.stdout.decode(errors="replace").strip())
    except Exception:
        pass
    return Path(cwd or REPO_ROOT)


def _inspect(payload: dict) -> None:
    if os.environ.get("MMEM_HOOK_INSPECT", "").lower() not in {"1", "true", "yes"}:
        return
    try:
        path = REPO_ROOT / ".temp" / "codex-hook-inspect.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": time.time(), "raw": payload}, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _timing(record: dict) -> None:
    try:
        path = REPO_ROOT / ".temp" / "codex-hook-timing.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _queue(record: dict) -> bool:
    try:
        from mmem import hook_dlq

        return hook_dlq.append(REPO_ROOT, {**record, "queued_at": time.time()})
    except Exception:
        return False


def _drain() -> None:
    try:
        from mmem import hook_dlq
        from mmem.client import observe

        def replay(**record: dict) -> None:
            record.pop("queued_at", None)
            observe(
                **record,
                start_timeout=HOOK_START_TIMEOUT_S,
                timeout=HOOK_OBSERVE_TIMEOUT_S,
            )

        hook_dlq.drain(REPO_ROOT, replay)
    except Exception:
        pass


def main() -> int:
    started = time.perf_counter()
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except (json.JSONDecodeError, OSError):
        return 0
    if not isinstance(payload, dict):
        return 0

    _inspect(payload)
    cwd = str(payload.get("cwd") or os.getcwd())
    root = _git_root(cwd)
    _ensure_env()
    record = build_observation(
        payload,
        project=root.name or "default",
        session_id=payload.get("session_id"),
    )
    if record is None:
        return 0

    event = payload.get("hook_event_name") or payload.get("event") or "unknown"
    hook_type = record.get("hook_type", "observation")
    observed = False
    queued = False
    try:
        from mmem.client import observe

        observe(
            **record,
            caller="codex-hook",
            start_timeout=HOOK_START_TIMEOUT_S,
            timeout=HOOK_OBSERVE_TIMEOUT_S,
        )
        observed = True
        _drain()
    except Exception as exc:
        queued = _queue(record)
        if os.environ.get("MMEM_HOOK_DEBUG"):
            print(
                f"[mmem-codex] observe failed: {exc}"
                f"{' (queued)' if queued else ''}",
                file=sys.stderr,
            )
    finally:
        _timing(
            {
                "ts": time.time(),
                "event": event,
                "hook_type": hook_type,
                "project": record.get("project"),
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
                "ok": observed,
                "queued": queued,
            }
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
