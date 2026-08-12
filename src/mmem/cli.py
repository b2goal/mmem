from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def _cmd_observe(args: argparse.Namespace) -> int:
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


def _cmd_import_transcripts(args: argparse.Namespace) -> int:
    store = TraceStore()
    transcripts_dir = Path(args.dir).expanduser().resolve()
    project = project_slug(args.project or None)
    results = import_transcript_dir(store, transcripts_dir, project=project)
    _print(json.dumps({"project": project, "imports": results}, ensure_ascii=False, indent=2))
    return 0


def _cmd_sessions(args: argparse.Namespace) -> int:
    service = MemoryService()
    _print(service.list_sessions(project=args.project or ""))
    return 0


def _cmd_recall(args: argparse.Namespace) -> int:
    service = MemoryService()
    _print(
        service.recall(
            args.query,
            limit=args.limit,
            project=args.project or "",
            format=args.format,
        )
    )
    return 0


def _cmd_index_rebuild(args: argparse.Namespace) -> int:
    service = MemoryService()
    _print(service.rebuild_index(project=args.project or ""))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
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
    observe_parser.set_defaults(func=_cmd_observe)

    import_parser = subparsers.add_parser("import-transcripts", help="Import Cursor agent transcripts")
    import_parser.add_argument("dir", help="Path to agent-transcripts directory")
    import_parser.add_argument("--project", default="mmem")
    import_parser.set_defaults(func=_cmd_import_transcripts)

    sessions_parser = subparsers.add_parser("sessions", help="List stored sessions")
    sessions_parser.add_argument("--project", default="")
    sessions_parser.set_defaults(func=_cmd_sessions)

    recall_parser = subparsers.add_parser("recall", help="Search stored traces")
    recall_parser.add_argument("query")
    recall_parser.add_argument("--project", default="")
    recall_parser.add_argument("--limit", type=int, default=5)
    recall_parser.add_argument("--format", choices=["full", "compact", "narrative"], default="compact")
    recall_parser.set_defaults(func=_cmd_recall)

    index_parser = subparsers.add_parser("index", help="Index operations")
    index_sub = index_parser.add_subparsers(dest="index_command", required=True)
    rebuild_parser = index_sub.add_parser("rebuild", help="Rebuild graph and hierarchy")
    rebuild_parser.add_argument("--project", default="")
    rebuild_parser.set_defaults(func=_cmd_index_rebuild)

    explain_parser = subparsers.add_parser("explain", help="Show index stats")
    explain_parser.add_argument("query", nargs="?", default="")
    explain_parser.add_argument("--project", default="")
    explain_parser.set_defaults(func=_cmd_explain)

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
