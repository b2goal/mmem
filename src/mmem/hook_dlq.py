"""Dead-letter queue for hook->daemon observe failures (Phase 5A / hook bridge).

When the mmem daemon is down (e.g. killed when Reasonix tears down a session's
process tree on switch), a synchronous `observe()` from the hook bridge would
block the agent loop for the full `ensure()` startup wait (6-30s) — the
"session not responsive" symptom. Instead the hook:

* calls `observe(..., start_timeout=HOOK_START_TIMEOUT_S)` (short, e.g. 3s);
* on failure, appends the full record to a JSONL dead-letter file here
  (`.temp/reasonix-hook-dlq.jsonl`, gitignored) and returns immediately;
* on the next successful event, drains the file: every queued record is
  re-observed (daemon is healthy now), only failures stay queued.

Concurrency: hook processes run as a fresh process per event and multiple
sessions may fire in parallel, so append/drain are guarded by an exclusive
lock file. The lock carries the owner PID and is only broken when that PID is
dead — a live holder is never stolen from. All file mutations are atomic
(temp file + os.replace) so a killed process cannot corrupt the queue, and
drain respects a total time budget so it can never stall the agent loop.

Never raises: the DLQ is best-effort memory bookkeeping, not a gate on the
agent loop.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

DLQ_NAME = "reasonix-hook-dlq.jsonl"
LOCK_NAME = "reasonix-hook-dlq.lock"
_LOCK_TIMEOUT_S = 2.0
_DEFAULT_DRAIN_TIMEOUT_S = 8.0
_EMPTY_LOCK_GRACE_S = 0.5      # grace before breaking an unreadable lock
_MAX_DLQ_ATTEMPTS = 5          # drop a record after this many failed replays


def _dir(root: Path) -> Path:
    return root / ".temp"


def dlq_path(root: Path) -> Path:
    return _dir(root) / DLQ_NAME


def _lock_path(root: Path) -> Path:
    return _dir(root) / LOCK_NAME


def _pid_alive(pid: int) -> bool:
    """Windows-safe liveness probe for the lock owner (same as client._pid_alive)."""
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


def _acquire_lock(root: Path, timeout: float = _LOCK_TIMEOUT_S) -> bool:
    """Exclusive lock via O_EXCL create, stamped with the owner PID.

    A lock whose owner is dead (crashed holder) is broken and retried; a lock
    with a live owner is never stolen. An empty/unreadable lock (holder between
    `create` and the PID write, or crashed inside that window) gets a grace
    period before being broken, so a live holder is never stolen from. Returns
    True while the caller holds it.
    """
    path = _lock_path(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    deadline = time.monotonic() + timeout
    empty_since: float | None = None
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, str(os.getpid()).encode())
            finally:
                os.close(fd)
            # Confirm ownership: a holder descheduled >grace between create and
            # write could have been stolen from; re-read and verify our pid.
            try:
                if path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    return True
            except OSError:
                pass
            try:
                path.unlink()  # stolen or unreadable -> retry the acquire
            except OSError:
                pass
            continue
        except FileExistsError:
            try:
                owner = int(path.read_text(encoding="utf-8").strip() or "0")
            except (OSError, ValueError):
                owner = None  # unreadable/empty: mid-create or crashed pre-write
            if owner:  # readable owner pid
                empty_since = None
                if _pid_alive(owner):
                    if time.monotonic() >= deadline:
                        return False
                    time.sleep(0.05)
                    continue
                # dead owner -> steal immediately
            else:
                now = time.monotonic()
                if empty_since is None:
                    empty_since = now
                if now - empty_since < _EMPTY_LOCK_GRACE_S:
                    if now >= deadline:
                        return False
                    time.sleep(0.05)
                    continue
                # empty for longer than the grace period -> crashed holder
            try:
                path.unlink()
            except OSError:
                pass
            continue


def _release_lock(root: Path) -> None:
    try:
        _lock_path(root).unlink()
    except OSError:
        pass


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temp file + os.replace so a mid-write kill cannot truncate
    the queue (a torn read would drop the corrupt tail lines permanently)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def append(root: Path, record: dict) -> bool:
    """Queue one failed-observe record (JSON line). True when actually queued;
    False when contended or IO failed (caller should not claim success)."""
    try:
        path = dlq_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not _acquire_lock(root):
            return False
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return True
        finally:
            _release_lock(root)
    except Exception:
        return False


def drain(root: Path, observe_fn, limit: int = 200,
          timeout: float = _DEFAULT_DRAIN_TIMEOUT_S) -> int:
    """Replay queued records via `observe_fn(**record)`; keep failures queued.

    Returns the number successfully replayed. `timeout` bounds the *whole*
    drain (lock acquire + all replays) so a daemon that dies mid-drain cannot
    stall the caller — after the first failing record the drain stops and
    keeps the rest for the next attempt. A corrupt line is dropped. Never
    raises.
    """
    path = dlq_path(root)
    try:
        if not path.exists() or path.stat().st_size == 0:
            return 0
    except OSError:
        return 0
    deadline = time.monotonic() + timeout
    # Lock acquisition must not block the (already-successful) caller: if
    # another process is draining right now, skip — it will handle the queue.
    try:
        acquired = _acquire_lock(root, timeout=0.0)
    except OSError:
        return 0  # e.g. .temp dir vanished — nothing we can do this round
    if not acquired:
        return 0
    try:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
    finally:
        _release_lock(root)

    # Replay WITHOUT holding the lock: observe_fn can take seconds (ensure
    # + HTTP) and a concurrent hook process failing an observe must still
    # be able to append (it would be dropped if we held the lock).
    kept: list[str] = []
    replayed = 0
    for i, line in enumerate(lines[:limit]):
        if not line.strip():
            continue
        if time.monotonic() >= deadline:
            kept.extend(lines[i:])
            break
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # corrupt line: drop
        try:
            attempts = int(record.get("_dlq_attempts", 0)) + 1
        except (TypeError, ValueError):
            attempts = 1  # malformed attempt counter: treat as first try
        if attempts > _MAX_DLQ_ATTEMPTS:
            continue  # permanent failure: drop, don't wedge the queue
        try:
            observe_fn(**{k: v for k, v in record.items() if k != "_dlq_attempts"})
            replayed += 1
        except Exception:
            # daemon likely died again — keep this + everything after,
            # stop draining so we never outlive the time budget.
            record["_dlq_attempts"] = attempts
            kept.append(json.dumps(record, ensure_ascii=False))
            kept.extend(lines[i + 1:])
            break
    else:
        kept.extend(lines[limit:])

    # Re-acquire only to rewrite the survivors; if we cannot (contended),
    # leave the queue untouched — next drain retries everything.
    try:
        reacquired = _acquire_lock(root, timeout=0.0)
    except OSError:
        return replayed
    if not reacquired:
        return replayed
    try:
        try:
            # Anything appended while we were replaying must survive.
            current = path.read_text(encoding="utf-8").splitlines()
            seen = set(lines[:limit])  # old snapshot (best effort)
            for extra in current:
                if extra not in seen:
                    kept.append(extra)
        except OSError:
            pass
        if kept:
            _atomic_write(path, "\n".join(kept) + ("\n" if kept else ""))
        else:
            path.unlink()
    except OSError:
        pass
    finally:
        _release_lock(root)
    return replayed
