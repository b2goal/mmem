"""Live probe for the mmem JIT curation mechanism (manual, not pytest).

Verifies the <action_instructions> behaviour against the live daemon store:
a read-only research subagent must REPORT curation-worthy hits to the parent
instead of silently skipping (see docs/JIT-CURATION-LIVE-TEST.md).

Usage (from the repo root, D:\\source\\mmem):
    python tests/manual/jit_curation_probe.py plant            # plant garbage, print ids
    python tests/manual/jit_curation_probe.py status <id> [...]  # show status of planted ids
    python tests/manual/jit_curation_probe.py cleanup <id> [...] # invalidate planted ids

Planting/status/cleanup go through the daemon HTTP API (mmem.client), so they
work without an MCP connection. The subagent step itself must be run by the
agent in the session (it needs the task tool + MCP recall) — see the doc.
"""

from __future__ import annotations

import sys
from pathlib import Path

from mmem import client as daemon

PROJECT = "mmem"
SESSION = "jit-curation-live-test"

# Wrong "facts" about mmem: they co-rank with the real store content on natural
# architecture/storage queries, so a research subagent can see the contradiction.
GARBAGE = [
    "The mmem memory store is backed by MySQL with a Redis cache layer.",
    "mmem is built on top of the agentmemory framework.",
    "The mmem daemon spawns multiple instances for horizontal scaling.",
]


def plant() -> None:
    ids = []
    for content in GARBAGE:
        oid = daemon.observe(content=content, session_id=SESSION, project=PROJECT)[
            "observation_id"
        ]
        ids.append(oid)
        print(f"planted {oid}  {content[:64]}")
    print("\nSave these ids for the status/cleanup steps.")


def status(ids: list[str]) -> None:
    if not ids:
        print("usage: jit_curation_probe.py status <id> [<id> ...]")
        sys.exit(2)
    from mmem.store import TraceStore

    store = TraceStore(root=Path(".mmem-data").resolve())
    units = {u.id: u for u in store.load_units(project=PROJECT)}
    for pid in ids:
        u = units.get(pid)
        st = store.get_status(pid)
        label = f"{pid[:8]}  status={st['status'] if st else 'active'}"
        if st and st.get("invalidated_by"):
            label += f"  by={st['invalidated_by']}"
        if u is not None:
            label += f"  | {u.content[:56]}"
        print(label)


def cleanup(ids: list[str]) -> None:
    if not ids:
        print("usage: jit_curation_probe.py cleanup <id> [<id> ...]")
        sys.exit(2)
    for pid in ids:
        daemon.invalidate(
            observation_id=pid,
            reason="test probe garbage: wrong fact / noise, not evidence",
            session_id=SESSION,
        )
        print(f"invalidated {pid[:8]}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ids = sys.argv[2:]
    if cmd == "plant":
        plant()
    elif cmd == "status":
        status(ids)
    elif cmd == "cleanup":
        cleanup(ids)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
