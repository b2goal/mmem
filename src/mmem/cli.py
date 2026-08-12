from __future__ import annotations

import argparse
import json
import sys

from mmem.config import project_slug
from mmem.ingest import observe
from mmem.store import TraceStore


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
    print(json.dumps({"observation_id": unit.id}))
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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
