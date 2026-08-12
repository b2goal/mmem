# Dogfooding + MCP Configuration Guide

mmem self-hosts: this repo's own development sessions feed the memory store, the eval runs on the real corpus, and failed real queries become canaries that drive upgrades (see `docs/PLAN.md` Phase 8).

## 1. MCP config — what's already in place

`.cursor/mcp.json` (workspace-scoped, auto-loaded by Cursor):

```json
{
  "mcpServers": {
    "mmem": {
      "command": "${workspaceFolder}/.venv/Scripts/python.exe",
      "args": ["-m", "mmem.mcp"],
      "env": {
        "MMEM_DATA_DIR": "${workspaceFolder}/.mmem-data"
      }
    }
  }
}
```

- `command` → the repo venv's Python (Windows). Verified: `.venv/Scripts/python.exe` exists and `python -m mmem.mcp` starts and registers 6 tools.
- `MMEM_DATA_DIR` → `.mmem-data` inside the workspace (gitignored). The CLI (`mmem ...`) and the MCP server share this same store — no separate data paths.
- No cache in memory: every `memory_recall` reads traces/index from disk, so CLI ingests (hooks, `import-transcripts`) are visible to the MCP server immediately.

## 2. Steps to activate in Cursor

1. **Open this workspace** in Cursor: `D:\source\mmem` (so `${workspaceFolder}` resolves).
2. **Restart Cursor** (or Command Palette → *Developer: Reload Window*). MCP servers are spawned when the window loads; a reload re-reads `.cursor/mcp.json`.
3. **Verify**: Cursor Settings → **MCP** (older versions: the ⚡/plug icon in the chat panel; newer: Settings → Features/Integrations → MCP). The `mmem` server should show **Enabled** with 6 tools: `memory_observe`, `memory_save`, `memory_recall`, `memory_sessions`, `memory_smart_search`, `zeromem_explain`.
4. **If it shows an error**: run `.venv/Scripts/python.exe -m mmem.mcp` in a terminal — if it starts and logs the tool list, the config is fine and the issue is Cursor-side (wrong workspace folder, or it needs a full quit/reopen rather than a reload).
5. **Self-test** — in the chat, ask the agent:
   - "Call `memory_observe` with content `dogfood smoke test`, session `smoke`, project `mmem`"
   - then "Call `memory_recall` for `dogfood smoke test`"
   - then "Call `memory_sessions`"
   You should get the observation id, the evidence back, and the session list. Data lands in `.mmem-data/projects/mmem/traces/`.

## 3. Env knobs for dev (optional)

Edit the `env` block in `.cursor/mcp.json` and reload:

| Env | Dev default | Notes |
|---|---|---|
| `MMEM_EMBED_BACKEND` | `hash` for snappy dev; omit for realistic data | `auto` + installed `sentence-transformers` loads the real model on first observe (~10 s) and re-embeds the corpus on every observe (index rebuild is O(n)). `hash` is fast and deterministic. |
| `MMEM_AUTO_INDEX` | `1` (default) | `0` disables auto index rebuild after observe — recall then silently falls back to BM25; only for debugging. |
| `MMEM_DENSE_SEED` | unset | Not needed yet: dense seed is on for `sentence-transformers`/`openvino`, off for `hash`. |

## 4. The dogfooding loop (how to use it daily)

```
dev session → agent calls memory_observe / hooks ingest (Phase 5)
        │
        ▼
mmem eval --project mmem --check-baseline tests/fixtures/eval_baseline.json
        │
        ▼
a real recall misses what you expected
        │
        ▼
add it to tests/fixtures/eval_queries.json as a canary (with golden keywords/units)
        │
        ▼
fix/upgrade (paper alignment, Phase 7) → verify canary flips → re-baseline
```

- **During dev**: have the agent call `memory_observe` for decisions and `memory_recall` to reuse earlier ones. Sessions from this repo accumulate under project `mmem`.
- **Evaluate**: `MMEM_EMBED_BACKEND=hash MMEM_DENSE_SEED=1 .venv/Scripts/python.exe -m mmem.cli eval --project mmem --check-baseline tests/fixtures/eval_baseline.json` (baseline: recall 83.3 / mrr 0.833).
- **Canaries**: when a real query fails, append it to `tests/fixtures/eval_queries.json` — it becomes a permanent regression gate.
- **Full auto-ingest** (no manual `memory_observe`): Phase 5 — `mmem session start/end` + `.cursor/hooks.json` + hook scripts. Not implemented yet.
