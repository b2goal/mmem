from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from mmem import client as daemon_client
from mmem.config import project_slug
from mmem.eval import (
    compare_to_baseline,
    enrich_result,
    eval_runs_dir,
    load_baseline,
    load_fixture,
    run_eval,
    save_eval_run,
    write_baseline,
)
from mmem.ingest import import_transcript_dir, observe
from mmem.services import MemoryService
from mmem.store import TraceStore


def _print(text: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


def _daemon_mode(args: argparse.Namespace) -> bool:
    if getattr(args, "in_process", False):
        return False
    return os.environ.get("MMEM_DAEMON_OFF", "").strip().lower() not in {"1", "true", "yes"}


def _cmd_observe(args: argparse.Namespace) -> int:
    if _daemon_mode(args):
        return _cmd_observe_daemon(args)
    store = TraceStore()
    if args.stdin:
        payload = json.load(sys.stdin)
        content = payload.get("content") or payload.get("data", {}).get("tool_output") or ""
        session_id = payload.get("session_id") or payload.get("sessionId") or "unknown"
        project = payload.get("project") or project_slug(None)
        hook_type = payload.get("hook_type") or payload.get("hookType") or "observation"
        metadata = payload.get("metadata") or payload.get("data") or {}
        if not isinstance(metadata, dict):
            metadata = {"raw": metadata}
    else:
        content = args.content
        session_id = args.session_id
        project = args.project
        hook_type = args.hook_type
        metadata = json.loads(args.metadata_json) if args.metadata_json else {}

    unit = observe(
        store,
        content=content,
        session_id=session_id,
        project=project,
        hook_type=hook_type,
        metadata=metadata,
    )
    _print(json.dumps({"observation_id": unit.id}))
    return 0


def _cmd_observe_daemon(args: argparse.Namespace) -> int:
    if args.stdin:
        payload = json.load(sys.stdin)
        content = payload.get("content") or payload.get("data", {}).get("tool_output") or ""
        session_id = payload.get("session_id") or payload.get("sessionId") or "unknown"
        project = payload.get("project") or project_slug(None)
        hook_type = payload.get("hook_type") or payload.get("hookType") or "observation"
        metadata = payload.get("metadata") or payload.get("data") or {}
        if not isinstance(metadata, dict):
            metadata = {"raw": metadata}
    else:
        content = args.content
        session_id = args.session_id
        project = args.project
        hook_type = args.hook_type
        metadata = json.loads(args.metadata_json) if args.metadata_json else {}
    resp = daemon_client.observe(content=content, session_id=session_id, project=project,
                                 hook_type=hook_type, metadata=metadata)
    _print(json.dumps({"observation_id": resp["observation_id"]}))
    return 0


def _cmd_import_transcripts(args: argparse.Namespace) -> int:
    store = TraceStore()
    transcripts_dir = Path(args.dir).expanduser().resolve()
    project = project_slug(args.project or None)
    results = import_transcript_dir(store, transcripts_dir, project=project)
    _print(json.dumps({"project": project, "imports": results}, ensure_ascii=False, indent=2))
    return 0


def _cmd_sessions(args: argparse.Namespace) -> int:
    if _daemon_mode(args):
        _print(daemon_client.sessions(project=args.project or "")["result"])
        return 0
    service = MemoryService()
    _print(service.list_sessions(project=args.project or ""))
    return 0


def _cmd_recall(args: argparse.Namespace) -> int:
    if _daemon_mode(args):
        _print(daemon_client.recall(args.query, limit=args.limit, project=args.project or "",
                                    format=args.format,
                                    include_invalid=args.include_invalid,
                                    include_meta=args.include_meta)["result"])
        return 0
    service = MemoryService()
    _print(
        service.recall(
            args.query,
            limit=args.limit,
            project=args.project or "",
            format=args.format,
            include_invalid=args.include_invalid,
            include_meta=args.include_meta,
        )
    )
    return 0


def _cmd_invalidate(args: argparse.Namespace) -> int:
    if not args.reason:
        _print("error: --reason is required (audit trail)")
        return 1
    try:
        if _daemon_mode(args):
            resp = daemon_client.invalidate(
                observation_id=args.observation_id, reason=args.reason,
                superseded_by=args.superseded_by or "", session_id=args.session_id,
            )
        else:
            service = MemoryService()
            service.invalidate(
                observation_id=args.observation_id, reason=args.reason,
                superseded_by=args.superseded_by or "", session_id=args.session_id,
            )
            resp = {"ok": True}
    except (ValueError, daemon_client.DaemonError) as exc:
        _print(f"error: {exc}")
        return 1
    _print(json.dumps(resp))
    return 0


def _cmd_reactivate(args: argparse.Namespace) -> int:
    try:
        if _daemon_mode(args):
            resp = daemon_client.reactivate(
                observation_id=args.observation_id, session_id=args.session_id,
                reason=args.reason or "reactivated by agent",
            )
        else:
            service = MemoryService()
            service.reactivate(
                observation_id=args.observation_id, session_id=args.session_id,
                reason=args.reason or "reactivated by agent",
            )
            resp = {"ok": True}
    except (ValueError, daemon_client.DaemonError) as exc:
        _print(f"error: {exc}")
        return 1
    _print(json.dumps(resp))
    return 0


def _cmd_index_rebuild(args: argparse.Namespace) -> int:
    if _daemon_mode(args):
        _print(daemon_client.index_rebuild(project=args.project or "")["result"])
        return 0
    service = MemoryService()
    _print(service.rebuild_index(project=args.project or ""))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    if _daemon_mode(args):
        _print(daemon_client.explain(query=args.query or "", project=args.project or "")["result"])
        return 0
    service = MemoryService()
    _print(service.explain(query=args.query or "", project=args.project or ""))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    store = TraceStore()
    fixture = Path(args.fixture).expanduser().resolve()
    queries = load_fixture(fixture)
    project = project_slug(args.project or None)
    result = run_eval(store, project, queries, limit=args.limit)
    enriched = enrich_result(
        result,
        fixture=fixture,
        project=project,
        limit=args.limit,
    )

    saved_path: Path | None = None
    if not args.no_save:
        output_dir = Path(args.output).expanduser().resolve() if args.output else eval_runs_dir(store.root)
        saved_path = save_eval_run(enriched, output_dir=output_dir, label=args.label or "")

    if args.update_baseline:
        baseline_path = Path(args.update_baseline).expanduser().resolve()
        write_baseline(enriched, baseline_path)

    regression = None
    if args.check_baseline:
        baseline_path = Path(args.check_baseline).expanduser().resolve()
        regression = compare_to_baseline(enriched, load_baseline(baseline_path))

    payload: dict = {"result": enriched}
    if saved_path is not None:
        payload["saved_to"] = str(saved_path)
    if args.update_baseline:
        payload["baseline_updated"] = str(Path(args.update_baseline).expanduser().resolve())
    if regression is not None:
        payload["regression"] = regression.to_dict()

    _print(json.dumps(payload, ensure_ascii=False, indent=2))

    if regression is not None and not regression.passed:
        return 1
    return 0



def _cmd_server_start(args: argparse.Namespace) -> int:
    """Run the daemon in the foreground (Ctrl-C stops it). The client's ensure()
    spawns a detached copy on demand; this command is for manual supervision."""
    from mmem.server import main as server_main

    argv: list[str] = []
    if args.port:
        argv += ["--port", str(args.port)]
    if args.idle_minutes:
        argv += ["--idle-minutes", str(args.idle_minutes)]
    return server_main(argv)


def _cmd_server_stop(args: argparse.Namespace) -> int:
    try:
        resp = daemon_client.shutdown()
        _print(json.dumps(resp))
        return 0
    except daemon_client.DaemonError as exc:
        _print(f"daemon not running: {exc}")
        return 1


def _cmd_server_status(args: argparse.Namespace) -> int:
    h = daemon_client.health()
    if not h:
        _print("mmem daemon: not running")
        return 1
    try:
        s = daemon_client.stats()
        _print(json.dumps({**h, "queue_depth": s.get("queue_depth"),
                           "pending_units": s.get("pending_units"),
                           "last_index_run": s.get("last_index_run"),
                           "total_units": s.get("total_units")}, ensure_ascii=False, indent=2))
    except daemon_client.DaemonError:
        _print(json.dumps(h, ensure_ascii=False, indent=2))
    return 0


def _cmd_mcp_http(args: argparse.Namespace) -> int:
    """Run a persistent Streamable HTTP MCP gateway for URL-based clients."""
    from mmem.mcp.http_server import run_http

    run_http(host=args.host, port=args.port, path=args.path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mmem")
    subparsers = parser.add_subparsers(dest="command", required=True)

    observe_parser = subparsers.add_parser("observe", help="Append a trace unit")
    observe_parser.add_argument("--stdin", action="store_true", help="Read JSON payload from stdin")
    observe_parser.add_argument("--content", default="")
    observe_parser.add_argument("--session-id", default="unknown")
    observe_parser.add_argument("--project", default="")
    observe_parser.add_argument("--hook-type", default="observation")
    observe_parser.add_argument("--metadata-json", default="")
    observe_parser.add_argument("--in-process", action="store_true", help="Write directly, bypass the daemon")
    observe_parser.set_defaults(func=_cmd_observe)

    import_parser = subparsers.add_parser("import-transcripts", help="Import Cursor agent transcripts")
    import_parser.add_argument("dir", help="Path to agent-transcripts directory")
    import_parser.add_argument("--project", default="mmem")
    import_parser.set_defaults(func=_cmd_import_transcripts)

    sessions_parser = subparsers.add_parser("sessions", help="List stored sessions")
    sessions_parser.add_argument("--project", default="")
    sessions_parser.add_argument("--in-process", action="store_true", help="Bypass the daemon")
    sessions_parser.set_defaults(func=_cmd_sessions)

    recall_parser = subparsers.add_parser("recall", help="Search stored traces")
    recall_parser.add_argument("query")
    recall_parser.add_argument("--project", default="")
    recall_parser.add_argument("--limit", type=int, default=5)
    recall_parser.add_argument("--format", choices=["full", "compact", "narrative"], default="compact")
    recall_parser.add_argument("--include-invalid", action="store_true",
                               help="Also return invalidated/superseded units (debug/audit)")
    recall_parser.add_argument("--include-meta", action="store_true",
                               help="Also return memory-tool call envelopes (debug)")
    recall_parser.add_argument("--in-process", action="store_true", help="Bypass the daemon")
    recall_parser.set_defaults(func=_cmd_recall)

    invalidate_parser = subparsers.add_parser(
        "invalidate", help="Mark a unit invalid (garbage) or superseded (replaced) — Phase 5B")
    invalidate_parser.add_argument("observation_id")
    invalidate_parser.add_argument("--reason", required=True, help="Audit reason (required)")
    invalidate_parser.add_argument("--superseded-by", default="",
                                   help="observation_id of the live replacement")
    invalidate_parser.add_argument("--session-id", default="manual")
    invalidate_parser.add_argument("--in-process", action="store_true", help="Bypass the daemon")
    invalidate_parser.set_defaults(func=_cmd_invalidate)

    reactivate_parser = subparsers.add_parser(
        "reactivate", help="Restore an invalidated/superseded unit to active — Phase 5B")
    reactivate_parser.add_argument("observation_id")
    reactivate_parser.add_argument("--reason", default="", help="Optional reactivation note")
    reactivate_parser.add_argument("--session-id", default="manual")
    reactivate_parser.add_argument("--in-process", action="store_true", help="Bypass the daemon")
    reactivate_parser.set_defaults(func=_cmd_reactivate)

    index_parser = subparsers.add_parser("index", help="Index operations")
    index_sub = index_parser.add_subparsers(dest="index_command", required=True)
    rebuild_parser = index_sub.add_parser("rebuild", help="Rebuild graph and hierarchy")
    rebuild_parser.add_argument("--project", default="")
    rebuild_parser.add_argument("--in-process", action="store_true", help="Bypass the daemon")
    rebuild_parser.set_defaults(func=_cmd_index_rebuild)

    explain_parser = subparsers.add_parser("explain", help="Show index stats")
    explain_parser.add_argument("query", nargs="?", default="")
    explain_parser.add_argument("--project", default="")
    explain_parser.add_argument("--in-process", action="store_true", help="Bypass the daemon")
    explain_parser.set_defaults(func=_cmd_explain)


    server_parser = subparsers.add_parser("server", help="Manage the mmem daemon (Phase 5A)")
    server_sub = server_parser.add_subparsers(dest="server_command", required=True)
    start_p = server_sub.add_parser("start", help="Run the daemon (foreground); --port overrides")
    start_p.add_argument("--port", type=int, default=0)
    start_p.add_argument("--idle-minutes", type=int, default=0)
    start_p.set_defaults(func=_cmd_server_start)
    stop_p = server_sub.add_parser("stop", help="Stop a running daemon")
    stop_p.set_defaults(func=_cmd_server_stop)
    status_p = server_sub.add_parser("status", help="Show daemon health / stats")
    status_p.set_defaults(func=_cmd_server_status)

    mcp_http_parser = subparsers.add_parser(
        "mcp-http",
        help="Run a persistent Streamable HTTP MCP gateway (for Codex URL config)",
    )
    mcp_http_parser.add_argument("--host", default=os.environ.get("MMEM_MCP_HTTP_HOST", "127.0.0.1"))
    mcp_http_parser.add_argument(
        "--port", type=int,
        default=int(os.environ.get("MMEM_MCP_HTTP_PORT", "3141")),
    )
    mcp_http_parser.add_argument("--path", default=os.environ.get("MMEM_MCP_HTTP_PATH", "/mcp"))
    mcp_http_parser.set_defaults(func=_cmd_mcp_http)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Compare retrieval phases on fixture queries and log runs for tuning",
    )
    eval_parser.add_argument(
        "--fixture",
        default="tests/fixtures/eval_queries.json",
        help="Path to eval query fixture",
    )
    eval_parser.add_argument("--project", default="mmem")
    eval_parser.add_argument("--limit", type=int, default=5)
    eval_parser.add_argument(
        "--output",
        default="",
        help="Directory for eval run logs (default: MMEM_DATA_DIR/dev/eval-runs)",
    )
    eval_parser.add_argument("--label", default="", help="Optional label suffix for run filename")
    eval_parser.add_argument("--no-save", action="store_true", help="Skip writing eval run history")
    eval_parser.add_argument(
        "--check-baseline",
        default="",
        help="Compare against baseline JSON; exit 1 on regression",
    )
    eval_parser.add_argument(
        "--update-baseline",
        default="",
        help="Write baseline JSON from this run",
    )
    eval_parser.set_defaults(func=_cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
