"""mmem daemon server (Phase 5A) — singleton process holding the memory pipeline.

Owns the warm INT4-GPU embedder + MemoryService + ProjectIndexer. Every write
path (hooks / MCP / CLI) funnels through `POST /observe`, which appends the
trace durably (~ms) and enqueues an index job; a background worker drains the
queue in batches (debounce/count, deduped per project) and runs the incremental
`indexer.update()` — so clients never wait on the model and the index never
goes stale.

Locking: LOCK_APPEND (trace append + enqueue, observe path only) and LOCK_INDEX
(worker update + recall/explain reads). Single instance by TCP bind; the
locator file `<data_dir>/daemon.json` (port + token) is written only after a
successful bind. Idle shutdown drains the queue first.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import queue
import secrets
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mmem.client import SERVICE, _version, locator_path
from mmem.config import Config
from mmem.services import MemoryService

logger = logging.getLogger("mmem.server")

BATCH_SECONDS_DEFAULT = 5
BATCH_SIZE_DEFAULT = 20
QUEUE_MAX_DEFAULT = 10_000
LAG_WARN_DEPTH = 100


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() not in {"0", "false", "no"}


class Daemon:
    """Holds the service + queue worker + HTTP server; no module singleton."""

    def __init__(self, *, port: int, idle_minutes: int = 0) -> None:
        self.port = port
        self.idle_minutes = idle_minutes
        self.config = Config(auto_index=False)  # append-only in request path; worker indexes
        self.service = MemoryService(config=self.config)
        self.lock_append = threading.Lock()
        self.lock_index = threading.Lock()
        self.queue: queue.Queue[str] = queue.Queue(maxsize=_env_int("MMEM_INDEX_QUEUE_MAX", QUEUE_MAX_DEFAULT))
        self.stop = threading.Event()
        self.last_activity = time.monotonic()
        self.last_index_run: float | None = None
        self.pending_units = 0
        self._token = os.environ.get("MMEM_DAEMON_TOKEN") or secrets.token_urlsafe(32)
        self._batch_seconds = _env_int("MMEM_INDEX_BATCH_SECONDS", BATCH_SECONDS_DEFAULT)
        self._batch_size = _env_int("MMEM_INDEX_BATCH_SIZE", BATCH_SIZE_DEFAULT)
        # Turn-level dedup: map dedup_key -> (monotonic_ts, observation_id). Keyed
        # by (session, turn, hook_type, content-hash) ONLY when a turn is present,
        # so Stop+StopFailure (same turn, same text) collapse to one unit while
        # repeated tool calls (no turn) and identical prompts in later turns stay.
        self._seen: dict[str, tuple[float, str]] = {}
        self._dedup_window_s = 300.0
        self.worker = threading.Thread(target=self._worker_loop, name="mmem-index-worker", daemon=True)
        self.httpd: ThreadingHTTPServer | None = None

    # ---------------- locator ----------------
    def write_locator(self) -> None:
        from mmem.client import _write_locator

        _write_locator(self.port, self._token)

    # ---------------- write path ----------------
    def append_and_enqueue(self, *, content: str, session_id: str = "", project: str,
                           hook_type: str = "observation", source_type: str = "observation",
                           metadata: dict | None = None) -> str:
        """Durable append under LOCK_APPEND (~ms) + enqueue index job. Never blocks on the model.

        Turn-level dedup (idempotent observe): an identical (project, session, turn,
        hook_type, content-hash) within the dedup window returns the already-stored id
        instead of appending a second unit — collapses Stop+StopFailure firing twice
        for the same turn (Reasonix emits both). Turn-less events (e.g. PostToolUse)
        are never deduped, so legitimately repeated tool calls and repeated prompts in
        later turns are kept. `session_id` is optional: "" means "no session" (callers
        like the hook bridge that have no session identity omit it — never a fabricated
        value)."""
        import hashlib

        turn = (metadata or {}).get("turn")
        with self.lock_append:
            if turn is not None:
                key = hashlib.sha256(
                    f"{project}|{session_id}|{turn}|{hook_type}|{content}".encode()).hexdigest()
                now = time.monotonic()
                if len(self._seen) > 4096:  # prune stale entries
                    self._seen = {k: v for k, v in self._seen.items()
                                  if now - v[0] <= self._dedup_window_s}
                if key in self._seen and now - self._seen[key][0] <= self._dedup_window_s:
                    return self._seen[key][1]  # idempotent: same turn already recorded
                unit_id = self.service.observe_trace(
                    content=content, session_id=session_id, project=project,
                    hook_type=hook_type, source_type=source_type, metadata=metadata or {},
                )
                self._seen[key] = (now, unit_id)
            else:
                unit_id = self.service.observe_trace(
                    content=content, session_id=session_id, project=project,
                    hook_type=hook_type, source_type=source_type, metadata=metadata or {},
                )
            self._enqueue(project)
        self.last_activity = time.monotonic()
        return unit_id

    def save_and_enqueue(self, **kwargs) -> str:
        with self.lock_append:
            unit_id = self.service.save_memory(**kwargs)
            self._enqueue(kwargs.get("project") or "")
        self.last_activity = time.monotonic()
        return unit_id

    def invalidate(self, *, observation_id: str, reason: str,
                   superseded_by: str = "", session_id: str = "manual") -> None:
        """Phase 5B: mark a unit invalid/superseded (sidecar status)."""
        with self.lock_append:
            self.service.invalidate(
                observation_id=observation_id,
                reason=reason,
                superseded_by=superseded_by,
                session_id=session_id,
            )
        self.last_activity = time.monotonic()

    def reactivate(self, *, observation_id: str, session_id: str = "manual",
                   reason: str = "reactivated by agent") -> None:
        """Phase 5B: restore a unit to active."""
        with self.lock_append:
            self.service.reactivate(
                observation_id=observation_id,
                session_id=session_id,
                reason=reason,
            )
        self.last_activity = time.monotonic()

    def _enqueue(self, project: str) -> None:
        if self.queue.qsize() >= self.queue.maxsize:
            logger.warning("index queue full (%s) — trace appended, index lagging", self.queue.maxsize)
            return
        self.queue.put(project)

    # ---------------- index worker ----------------
    def _worker_loop(self) -> None:
        while not self.stop.is_set():
            try:
                first = self.queue.get(timeout=0.25)
            except queue.Empty:
                continue
            projects = {first}
            deadline = time.monotonic() + self._batch_seconds
            while time.monotonic() < deadline and len(projects) < self._batch_size:
                try:
                    projects.add(self.queue.get(timeout=0.05))
                except queue.Empty:
                    break
            for project in projects:
                self._index_project(project)
        # final drain after stop
        while True:
            try:
                self._index_project(self.queue.get_nowait())
            except queue.Empty:
                break

    def _index_project(self, project: str) -> None:
        if not project:
            return
        try:
            with self.lock_index:
                stats = self.service.indexer.update(project, keep_dense_backend=True)
                self.last_index_run = time.monotonic()
                self.pending_units = 0
                logger.info("index update %r: %s units, %s entities", project, stats.units, stats.graph.entities)
        except Exception as exc:  # index maintenance must never take the daemon down
            logger.warning("index update failed for %r: %s", project, exc)
            self.pending_units += 1

    def reconcile_startup(self) -> None:
        """Count-based reconcile: enqueue projects whose ACTIVE traces outnumber
        their ACTIVE dense vectors.

        Phase 5B: expected count = active units (sidecar status), and the dense
        count is reduced by the inactive ids it still holds (v1 keeps inactive
        vectors until a rebuild, so a naive stored-vs-indexed compare would
        either re-embed invalidated units or miss newly added active ones).
        """
        projects_dir = self.service.store.root / "projects"
        if not projects_dir.exists():
            return
        store = self.service.store
        for pdir in sorted(projects_dir.iterdir()):
            if not pdir.is_dir():
                continue
            project = pdir.name
            meta = pdir / "dense_meta.json"
            if not meta.exists():
                continue  # dense disabled (e.g. hash backend) — nothing persistent to reconcile
            traces_dir = pdir / "traces"
            stored = sum(1 for f in traces_dir.glob("*.jsonl") if f.is_file()
                         for _ in open(f, encoding="utf-8", errors="replace")) if traces_dir.exists() else 0
            inactive = store.inactive_ids(project)
            stored_active = max(0, stored - len(inactive))
            ids_path = pdir / "dense_unit_ids.json"
            dense_ids: set[str] = set()
            if ids_path.exists():
                try:
                    dense_ids = set(json.loads(ids_path.read_text(encoding="utf-8")))
                except Exception:
                    dense_ids = set()
            active_in_dense = len(dense_ids) - len(inactive & dense_ids)
            if stored_active > active_in_dense:
                logger.info(
                    "reconcile: %s stored_active=%s active_in_dense=%s (inactive=%s) → enqueue",
                    project, stored_active, active_in_dense, len(inactive),
                )
                self._enqueue(project)

    # ---------------- stats ----------------
    def stats(self) -> dict:
        projects_dir = self.service.store.root / "projects"
        units = 0
        projects = {}
        store = self.service.store
        total_status = {"active": 0, "superseded": 0, "invalid": 0}
        if projects_dir.exists():
            for pdir in projects_dir.iterdir():
                if not pdir.is_dir():
                    continue
                project = pdir.name
                n = sum(1 for f in (pdir / "traces").glob("*.jsonl") if f.is_file()
                        for _ in open(f, encoding="utf-8", errors="replace")) if (pdir / "traces").exists() else 0
                units += n
                counts = store.status_counts(project)
                inactive = counts["superseded"] + counts["invalid"]
                status = {
                    "active": max(0, n - inactive),
                    "superseded": counts["superseded"],
                    "invalid": counts["invalid"],
                }
                for key in total_status:
                    total_status[key] += status[key]
                projects[project] = {
                    "units": n,
                    "dense_indexed": _len_ids(pdir / "dense_unit_ids.json"),
                    "dense_backend": _read_meta(pdir / "dense_meta.json"),
                    "status": status,
                }
        inactive_total = total_status["superseded"] + total_status["invalid"]
        return {
            "service": SERVICE,
            "version": _version(),
            "status": "running",
            "projects": projects,
            "total_units": units,
            "status_counts": total_status,
            "invalid_ratio": round(inactive_total / units, 4) if units else 0.0,
            "queue_depth": self.queue.qsize(),
            "pending_units": self.pending_units,
            "last_index_run": self.last_index_run,
            "uptime_s": round(time.monotonic() - self._started),
            "port": self.port,
        }

    # ---------------- lifecycle ----------------
    def start(self) -> None:
        self._started = time.monotonic()
        handler = make_handler(self)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), handler)
        self.port = self.httpd.server_address[1]  # port 0 -> ephemeral (tests)
        self.httpd.daemon_threads = True
        self.worker.start()
        self.reconcile_startup()
        if self.idle_minutes > 0:
            threading.Thread(target=self._idle_loop, name="mmem-idle", daemon=True).start()
        self.write_locator()
        # Serve immediately: /health must answer while the embedder is warming
        # up, otherwise clients (hook bridge, MCP, CLI) see a bound-but-silent
        # port, time out, and kill-and-respawn the daemon -> warm-up loop.
        serve_thread = threading.Thread(target=self.httpd.serve_forever, name="mmem-http",
                                        daemon=True)
        serve_thread.start()
        # Warm the embedder in the background: index updates then run in
        # ~100-500ms instead of stalling the first recall behind a 10-20s cold
        # model load. Serving already started, so health stays responsive.
        def _warm() -> None:
            try:
                from mmem.embed import get_embedder

                logger.info("warming embedder (%s)...", get_embedder())
            except Exception as exc:
                logger.warning("embedder warm-up failed: %s", exc)
            logger.info("mmem daemon listening on 127.0.0.1:%s (pid=%s)", self.port, os.getpid())

        threading.Thread(target=_warm, name="mmem-warm", daemon=True).start()
        try:
            serve_thread.join()
        finally:
            self._drain_and_close()

    def _idle_loop(self) -> None:
        while not self.stop.is_set():
            time.sleep(20)
            if time.monotonic() - self.last_activity > self.idle_minutes * 60:
                logger.info("idle %s min — shutting down", self.idle_minutes)
                self.request_shutdown()
                return

    def request_shutdown(self) -> None:
        self.stop.set()
        if self.httpd:
            threading.Thread(target=self.httpd.shutdown, daemon=True).start()

    def _drain_and_close(self) -> None:
        self.stop.set()
        self.worker.join(timeout=60)
        if self.httpd:
            self.httpd.server_close()
        try:
            locator_path().unlink(missing_ok=True)
        except OSError:
            pass
        logger.info("mmem daemon stopped")


def _len_ids(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return len(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return 0


def _read_meta(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        return f"{meta.get('backend')}:{meta.get('model')}"
    except Exception:
        return None


def make_handler(daemon: Daemon):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"{SERVICE}/{_version()}"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # silence default stderr spam
            logger.debug(fmt, *args)

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0:
                return {}
            if length > 1_048_576:
                self._send(413, {"error": "payload too large"})
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send(400, {"error": "invalid JSON"})
                return {}

        def _authorized(self) -> bool:
            auth = self.headers.get("Authorization", "")
            expected = f"Bearer {daemon._token}"
            return hmac.compare_digest(auth, expected)

        def _log_write(self, path: str, body: dict, result: str) -> None:
            """One INFO line per write request so daemon.log shows exactly who
            wrote what and from where: endpoint, client address, caller (User-Agent),
            project, session ('' = honest "no session"), hook/memory type and a
            truncated content preview. Full content/metadata stay at DEBUG."""
            preview = (body.get("content") or "").replace("\n", " ")[:120]
            logger.info(
                "POST %s from %s:%s ua=%s project=%s session=%s type=%s -> %s content=%r",
                path,
                self.client_address[0],
                self.client_address[1],
                self.headers.get("User-Agent", "-"),
                body.get("project", ""),
                body.get("session_id", ""),
                body.get("hook_type", "") or body.get("memory_type", "") or "-",
                result,
                preview,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("POST %s full body: %s", path,
                             json.dumps(body, ensure_ascii=False)[:2000])

        def do_GET(self):  # noqa: N802
            daemon.last_activity = time.monotonic()
            if self.path.split("?")[0] in ("/health",):
                self._send(200, daemon.stats())
                return
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            path = self.path.split("?")[0]
            body = self._read_body()
            try:
                if path == "/recall":
                    with daemon.lock_index:
                        result = daemon.service.recall(
                            body.get("query", ""), limit=int(body.get("limit", 10)),
                            project=body.get("project", ""),
                            token_budget=int(body.get("token_budget", 0)),
                            format=body.get("format", "full"),
                            include_invalid=bool(body.get("include_invalid")),
                            include_meta=bool(body.get("include_meta")))
                    self._send(200, {"result": result})
                elif path == "/smart_search":
                    with daemon.lock_index:
                        result = daemon.service.smart_search(
                            body.get("query", ""), limit=int(body.get("limit", 10)),
                            project=body.get("project", ""), expand_ids=body.get("expand_ids", ""),
                            token_budget=int(body.get("token_budget", 0)),
                            format=body.get("format", "full"),
                            include_invalid=bool(body.get("include_invalid")),
                            include_meta=bool(body.get("include_meta")))
                    self._send(200, {"result": result})
                elif path == "/sessions":
                    self._send(200, {"result": daemon.service.list_sessions(project=body.get("project", ""))})
                elif path == "/explain":
                    with daemon.lock_index:
                        result = daemon.service.explain(query=body.get("query", ""), project=body.get("project", ""))
                    self._send(200, {"result": result})
                elif path == "/stats":
                    self._send(200, daemon.stats())
                else:
                    self._send(404, {"error": f"unknown path {path}"})
            except Exception as exc:
                logger.exception("GET %s failed", path)
                self._send(500, {"error": str(exc)[:300]})

        def do_POST(self):  # noqa: N802
            daemon.last_activity = time.monotonic()
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            path = self.path.split("?")[0]
            body = self._read_body()
            if not isinstance(body, dict):
                return
            try:
                if path == "/observe":
                    uid = daemon.append_and_enqueue(
                        content=body.get("content", ""), session_id=body.get("session_id", ""),
                        project=body.get("project", ""), hook_type=body.get("hook_type", "observation"),
                        source_type=body.get("source_type", "observation"), metadata=body.get("metadata"),
                    )
                    self._log_write(path, body, uid)
                    self._send(200, {"observation_id": uid})
                elif path == "/save":
                    uid = daemon.save_and_enqueue(
                        content=body.get("content", ""), session_id=body.get("session_id", "manual"),
                        project=body.get("project", ""), memory_type=body.get("memory_type", "fact"),
                        concepts=body.get("concepts", ""), files=body.get("files", ""),
                        supersedes=body.get("supersedes", ""),
                        supersedes_reason=body.get("supersedes_reason", ""))
                    self._log_write(path, body, uid)
                    self._send(200, {"observation_id": uid})
                elif path == "/invalidate":
                    daemon.invalidate(
                        observation_id=body.get("observation_id", ""),
                        reason=body.get("reason", ""),
                        superseded_by=body.get("superseded_by", ""),
                        session_id=body.get("session_id", "manual"))
                    self._log_write(path, body, body.get("observation_id", ""))
                    self._send(200, {"ok": True})
                elif path == "/reactivate":
                    daemon.reactivate(
                        observation_id=body.get("observation_id", ""),
                        session_id=body.get("session_id", "manual"),
                        reason=body.get("reason", "reactivated by agent"))
                    self._log_write(path, body, body.get("observation_id", ""))
                    self._send(200, {"ok": True})
                elif path == "/index/rebuild":
                    with daemon.lock_index:
                        result = daemon.service.rebuild_index(project=body.get("project", ""))
                    self._send(200, {"result": result})
                elif path == "/shutdown":
                    daemon.request_shutdown()
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": f"unknown path {path}"})
            except Exception as exc:
                logger.exception("POST %s failed", path)
                self._send(500, {"error": str(exc)[:300]})

    return Handler


def _reuse_live_daemon(port: int) -> bool:
    """Return True when a healthy mmem daemon already serves ``port``.

    On Windows ``SO_REUSEADDR`` lets a second bind to the same port succeed, so
    a daemon started while another is alive would split traffic between two
    different auth tokens (401 storms) and overwrite the locator with its own
    token. Probe /health (unauthenticated, answers as soon as the port binds)
    BEFORE binding and reuse the live daemon instead.
    """
    try:
        from mmem.client import health

        if health(port):
            print(f"mmem daemon already running on port {port}", file=sys.stderr)
            return True
    except Exception:
        pass
    return False


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    port = _env_int("MMEM_DAEMON_PORT", 3122)
    idle = _env_int("MMEM_DAEMON_IDLE_MINUTES", 0)
    for i, arg in enumerate(args):
        if arg == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
        elif arg == "--idle-minutes" and i + 1 < len(args):
            idle = int(args[i + 1])
    # --detach is handled by the client (Popen); accepted here for parity.
    if _reuse_live_daemon(port):
        return 0
    daemon = Daemon(port=port, idle_minutes=idle)
    try:
        daemon.start()
    except OSError as exc:
        # Port in use: if it serves a healthy mmem daemon, reuse it (exit 0);
        # otherwise report the conflict.
        if _reuse_live_daemon(port):
            return 0
        print(f"mmem daemon failed to bind 127.0.0.1:{port}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    raise SystemExit(main())
