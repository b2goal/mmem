#!/usr/bin/env python
"""Reasonix hook bridge -> mmem (Zero-Mem). Reads a Reasonix hook payload (JSON on
stdin) and appends a trace unit to the mmem store.

Convention:
  * session_id = latest Reasonix transcript filename (%APPDATA%\\reasonix\\sessions
    or ~\\.reasonix\\sessions), so mmem sessions map 1:1 to Reasonix sessions.
    Resolved ONCE per session (SessionStart/SessionEnd or TTL) and cached per
    project in .temp/hook-session-cache.json — at any time there is at most one
    active session per project, so the cache is safe. On resolution failure the
    field is omitted entirely (honest "no session", never a fabricated value).
  * project    = git-root basename of the payload cwd (also cached with the
    session, refreshed when the event cwd leaves the cached root).

Events ingested: UserPromptSubmit, PostToolUse, Stop, SubagentStop, Notification,
PreCompact, SessionStart/SessionEnd (markers). PreToolUse / PostLLMCall are
skipped (noise). Writes directly to the store (no MCP/tool call) so hooks never
re-trigger themselves. Exit 0 always (never gates the agent loop).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")  # Windows pipes default to cp1252

def _session_dirs() -> list[Path]:
    """Reasonix transcript dirs: legacy (CLI/ACP + Desktop) + project-scoped ones.

    Project-scoped sessions live under %APPDATA%\\reasonix\\projects\\<slug>\\sessions
    (each project dir has its own; subagent transcripts sit in a subagents/ subdir
    which we intentionally do not scan — session id must be the parent session's).
    """
    dirs = [
        Path(os.environ.get("APPDATA", "")) / "reasonix" / "sessions",
        Path.home() / ".reasonix" / "sessions",
    ]
    projects = Path(os.environ.get("APPDATA", "")) / "reasonix" / "projects"
    try:
        for p in projects.iterdir():
            s = p / "sessions"
            if s.is_dir():
                dirs.append(s)
    except OSError:
        pass
    return dirs


def latest_session_id() -> str | None:
    best, best_mtime = None, 0.0
    for d in _session_dirs():
        try:
            for e in d.iterdir():
                name = e.name
                if not e.is_file() or not name.endswith(".jsonl"):
                    continue
                if name.startswith("sa_") or any(s in name for s in (".bak", ".meta", ".events", ".display")):
                    continue
                mtime = e.stat().st_mtime
                if mtime > best_mtime:
                    best_mtime, best = mtime, e.stem
        except OSError:
            continue
    return best


def git_root(cwd: str) -> Path:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd or os.getcwd(),
            capture_output=True,
            timeout=1,
        )
        if out.returncode == 0:
            return Path(out.stdout.decode().strip())
    except Exception:
        pass
    return Path(cwd or os.getcwd())


def truncate(s, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n] + f"...<truncated {len(s)-n} chars>"


def inspect_log(payload: dict) -> None:
    """MMEM_HOOK_INSPECT=1: append the raw hook payload (plus a timestamp) to a
    gitignored log so we can see exactly what information each event carries.
    Never raises — inspection must not break the agent loop."""
    if os.environ.get("MMEM_HOOK_INSPECT") not in ("1", "true", "yes"):
        return
    try:
        line = json.dumps(
            {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "raw": payload},
            ensure_ascii=False,
        )
        with open(".temp/reasonix-hook-inspect.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def timing_log(record: dict) -> None:
    """Append a timing record to a gitignored JSONL.

    The hook process runs synchronously under Reasonix (the client waits for
    it), so `total_ms` == how long the agent loop was blocked by this hook.
    `observe_ms` isolates the mmem daemon call inside it. Never raises.
    """
    try:
        with open(".temp/reasonix-hook-timing.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _store_root() -> Path:
    """Central store root: the mmem repo this bridge ships from.

    Hooks are installed globally (all workspaces) but must write into ONE
    store — the same `D:/source/mmem/.mmem-data` the global MCP config points
    at — with the `project` field distinguishing workspaces. Deriving the root
    from this file's location (repo-relative) keeps it correct even when the
    hook fires from another workspace's cwd. `MMEM_DATA_DIR` env still wins.
    """
    return Path(__file__).resolve().parents[2]


def _ensure_env(root: Path) -> None:
    """Pin the same embedder config as the MCP server so hook-appended units are
    indexed with the exact same backend (OpenVINO INT4 on GPU) and cache.
    `setdefault` keeps explicit user overrides working. Data dir defaults to the
    central store (repo of this bridge), NOT the per-workspace git root, so a
    hook fired from any project lands in the shared store.
    """
    os.environ.setdefault("MMEM_DATA_DIR", str(_store_root() / ".mmem-data"))
    os.environ.setdefault("MMEM_EMBED_BACKEND", "openvino")
    os.environ.setdefault("MMEM_OV_DEVICE", "GPU")
    os.environ.setdefault("MMEM_OV_INT4", "1")
    os.environ.setdefault("MMEM_OV_CACHE", str(_store_root() / ".cache" / "ov"))


# ---------------------------------------------------------------------------
# Per-project session/root cache
#
# The hook runs as a FRESH process per event, so the "dict" lives in a small
# JSON file under the repo's gitignored .temp/. At any time there is at most
# ONE active Reasonix session per project, so a per-project cache is safe (no
# concurrent-session ambiguity). Session + git root are resolved ONCE per
# session — on SessionStart/SessionEnd or TTL expiry (~62ms scan + ~39ms git
# subprocess) — and every other event reads the cache (~0ms). When resolution
# fails, session_id is OMITTED from the request (honest absence, never a
# fabricated value).
# ---------------------------------------------------------------------------
SESSION_TTL_S = 4 * 3600


def _cache_path() -> Path:
    return _store_root() / ".temp" / "hook-session-cache.json"


def _load_cache() -> dict:
    try:
        return json.loads(_cache_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: dict) -> None:
    try:
        _cache_path().parent.mkdir(parents=True, exist_ok=True)
        _cache_path().write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass  # cache is an optimization — never let it break the agent loop


def _is_under(path: str, root: str) -> bool:
    p = os.path.normcase(os.path.abspath(path))
    r = os.path.normcase(os.path.abspath(root))
    return p == r or p.startswith(r + os.sep)


def _resolve_entry(cache: dict, cwd: str, event: str) -> tuple[Path, str | None, bool]:
    """Return (root, session_id_or_None, reused).

    Reuses the cached entry when the event's cwd is still inside the cached
    root and the entry is fresh (and the event is not a session boundary).
    Otherwise resolves git root + latest session once and updates the cache.
    """
    now = time.time()
    entry = next(
        (e for e in cache.values() if _is_under(cwd, e.get("root", ""))),
        None,
    )
    fresh = (
        entry is not None
        and event not in ("SessionStart", "SessionEnd")
        and now - (entry.get("ts") or 0) < SESSION_TTL_S
    )
    if fresh:
        return Path(entry["root"]), (entry.get("session_id") or None), True

    root = git_root(cwd)
    sid = latest_session_id()  # may be None (no transcript found)
    cache[root.name or "default"] = {
        "root": str(root),
        "session_id": sid or "",
        "ts": now,
    }
    _save_cache(cache)
    return root, sid, False


def _dlq_root() -> Path:
    return _store_root()


def _dlq_append(kwargs: dict) -> bool:
    """Queue a failed-observe record to the dead-letter file (best-effort).
    Returns True only when the record was actually queued."""
    try:
        from mmem import hook_dlq

        record = {**kwargs, "queued_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        return hook_dlq.append(_dlq_root(), record)
    except Exception:
        return False


def _dlq_drain() -> None:
    """Replay queued records now that the daemon is healthy (best-effort)."""
    try:
        from mmem import hook_dlq
        from mmem.client import observe as daemon_observe

        def replay(**record: dict) -> None:
            kwargs = {k: v for k, v in record.items() if k != "queued_at"}
            daemon_observe(
                **kwargs,
                start_timeout=HOOK_START_TIMEOUT_S,
                timeout=HOOK_OBSERVE_TIMEOUT_S,
            )

        n = hook_dlq.drain(_dlq_root(), replay)
        if n:
            print(f"[mmem-reasonix] replayed {n} queued DLQ record(s)", file=sys.stderr)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Dead-letter queue (DLQ)
#
# When the daemon is down (e.g. killed when Reasonix tears down a session's
# process tree on switch), a synchronous observe() would block the agent loop
# for the full ensure() wait. The hook instead: probes health fast (~0.5s),
# observes with a SHORT start timeout, and on failure appends the record to
# `.temp/reasonix-hook-dlq.jsonl` (gitignored) via `mmem.hook_dlq`; the next
# successful event drains the queue (daemon is healthy again). Never raises —
# the DLQ is best-effort bookkeeping, not a gate on the agent loop.
# ---------------------------------------------------------------------------
HOOK_START_TIMEOUT_S = 3.0   # bound ensure() so a dead daemon fails fast
HOOK_OBSERVE_TIMEOUT_S = 10.0


def main() -> int:
    t_start = time.perf_counter()
    raw = sys.stdin.read()
    if not raw.strip():
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return 0

    event = payload.get("event")
    inspect_log(payload)

    KNOWN = (
        "SessionStart", "SessionEnd", "UserPromptSubmit", "PostToolUse",
        "PostToolUseFailure", "PermissionRequest", "Stop", "StopFailure",
        "SubagentStop", "Notification", "PreCompact",
    )
    if event not in KNOWN:
        return 0  # PreToolUse / PostLLMCall / unknown -> inspect-only, no ingest

    cwd = payload.get("cwd") or os.getcwd()
    root, sid, reused = _resolve_entry(_load_cache(), cwd, event)
    _ensure_env(root)
    if os.environ.get("MMEM_HOOK_DEBUG"):
        print(
            f"[mmem-reasonix] event={event} cwd={cwd!r} root={root} "
            f"sid={sid[:24] if sid else '(none)'} cache={'hit' if reused else 'resolve'}",
            file=sys.stderr,
        )
    project = root.name or "default"
    meta = {"event": event, "cwd": cwd, "turn": payload.get("turn")}

    def emit(hook_type: str, content: str, extra: dict | None = None) -> None:
        t0 = time.perf_counter()
        ok = False
        queued = False
        kwargs: dict = {}
        try:
            from mmem.client import observe as daemon_observe

            kwargs = dict(
                content=content,
                project=project,
                hook_type=hook_type,
                metadata={"source": "reasonix-hook", **(extra or {})},
                caller="mmem-hook",
            )
            if sid:
                kwargs["session_id"] = sid  # absent -> honest "no session"
            # Always bound the startup wait: when the daemon is healthy ensure()
            # returns in ms, and if it dies between the probe and the call we
            # fail fast and queue instead of blocking the agent loop.
            daemon_observe(
                **kwargs,
                timeout=HOOK_OBSERVE_TIMEOUT_S,
                start_timeout=HOOK_START_TIMEOUT_S,
            )
            ok = True
        except Exception as exc:  # never break the agent loop over memory
            queued = _dlq_append(kwargs)
            print(
                f"[mmem-reasonix] observe via daemon failed: {exc}"
                f"{' (queued to DLQ)' if queued else ''}",
                file=sys.stderr,
            )
        else:
            if os.environ.get("MMEM_HOOK_DEBUG"):
                print(f"[mmem-reasonix] wrote {hook_type} sid={sid[:24]} project={project} root={root}", file=sys.stderr)
            _dlq_drain()  # daemon is healthy now -> replay queued records
        finally:
            timing_log({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "event": event,
                "hook_type": hook_type,
                "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
                "observe_ms": round((time.perf_counter() - t0) * 1000, 1),
                "ok": ok,
                "queued": queued,
                "project": project,
            })

    if event == "UserPromptSubmit":
        emit("user_prompt", truncate(payload.get("prompt", ""), 4000), meta)
    elif event == "PostToolUse":
        args = payload.get("toolArgs")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        args_json = truncate(json.dumps(args, ensure_ascii=False), 800)
        result = truncate(payload.get("toolResult", ""), 1500)
        tool = payload.get("toolName", "?")
        emit(
            "observation",
            f"[{tool}] args={args_json}",
            {**meta, "tool": tool, "args": args_json, "result": result},
        )
    elif event == "Stop":
        emit("assistant_response", truncate(payload.get("lastAssistantText", ""), 4000), meta)
    elif event == "StopFailure":
        emit("assistant_response", truncate(payload.get("lastAssistantText", ""), 4000),
             {**meta, "failed": True})
    elif event == "PostToolUseFailure":
        args = payload.get("toolArgs")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        args_json = truncate(json.dumps(args, ensure_ascii=False), 800)
        result = truncate(payload.get("toolResult", ""), 1500)
        tool = payload.get("toolName", "?")
        emit(
            "observation",
            f"[{tool}] FAILED args={args_json}",
            {**meta, "tool": tool, "args": args_json, "result": result, "failed": True},
        )
    elif event == "SubagentStop":
        emit("assistant_response", truncate(payload.get("lastAssistantText", ""), 4000),
             {**meta, "subagent": True})
    elif event in ("Notification", "PermissionRequest"):
        emit("observation", truncate(payload.get("message", ""), 1000), meta)
    elif event == "PreCompact":
        emit("observation", f"[precompact {payload.get('trigger', '')}]", meta)
    elif event == "SessionStart":
        emit("observation", "[reasonix session start]", meta)
    elif event == "SessionEnd":
        emit("observation", "[reasonix session end]", meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
