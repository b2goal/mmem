---
name: handoff
description: Save and retrieve the mmem session handoff through the mmem memory store (CLI or MCP) instead of a HANDOFF.md file. Use at session end to persist status/decisions/next-steps and at session start to recover them.
---

# Handoff via mmem (no file)

The mmem store has two equal front doors sharing one data dir (`.mmem-data`):
MCP tools (`mcp-tool:mmem/*`, available after a Reasonix restart) and the CLI
(`mmem observe` / `mmem recall`). The CLI works from bash right now.

## Convention

- project: `mmem` (the dogfooding project)
- session_id: `handoff` (one JSONL accumulates all handoffs)
- hook_type: `memory_save` + metadata `{"memory_type": "handoff", "weight": 2.0, "date": "YYYY-MM-DD"}` (weight 2.0 boosts recall score)
- content: one structured markdown block per session end with sections:
  `## Status`, `## Decisions`, `## Known issues`, `## Next steps`, `## Env / hygiene`

## Save (session end)

Via CLI (works now; note: CLI observe does NOT auto-rebuild the index):

```bash
# 1. emit the handoff payload and pipe to observe --stdin
.venv/Scripts/python.exe - <<'PY'
import json, sys
sys.stdout.reconfigure(encoding='utf-8')
print(json.dumps({
    "content": "# Session Handoff <date>\n\n## Status\n...\n",
    "session_id": "handoff",
    "project": "mmem",
    "hook_type": "memory_save",
    "metadata": {"memory_type": "handoff", "weight": 2.0, "date": "<date>"},
}, ensure_ascii=False))
PY
  | MMEM_EMBED_BACKEND=hash .venv/Scripts/python.exe -m mmem.cli observe --stdin

# 2. keep the dual-view index fresh (CLI path)
MMEM_EMBED_BACKEND=hash .venv/Scripts/python.exe -m mmem.cli index rebuild --project mmem
```

Via MCP (after Reasonix restart): call `mcp-tool:mmem/memory_save` with the same
content; the MCP path auto-rebuilds the index, no extra step.

## Retrieve (session start)

```bash
MMEM_EMBED_BACKEND=hash .venv/Scripts/python.exe -m mmem.cli recall \
  "session handoff <date or topic>" --project mmem --limit 1 --format full
```

Or via MCP: `mcp-tool:mmem/memory_recall` with the same query.

## Gotchas

- CLI `observe` appends only; run `mmem index rebuild` after it or recall falls
  back to BM25-only ranking for graph/hierarchy views.
- `MMEM_EMBED_BACKEND=hash` keeps everything fast/deterministic (matches eval).
- Legacy `docs/HANDOFF.md` may be kept as a thin pointer, but the store is the
  source of truth.
- Saving via a subagent works: spawn `task` and have the subagent run the CLI
  commands above (subagents have foreground bash).
