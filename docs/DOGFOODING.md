# Dogfooding + MCP Configuration Guide

mmem self-hosts: this repo's own development sessions feed the memory store, the eval runs on the real corpus, and failed real queries become canaries that drive upgrades (see `docs/PLAN.md` Phase 8). The dev environment is **Reasonix** (this chat), not Cursor — but both are configured.

## 1. MCP config — what's in place

### Reasonix (primary, used by this chat)

`.mcp.json` (project-scoped, portable — relative paths):

```json
{
  "mcpServers": {
    "mmem": {
      "command": ".venv/Scripts/python.exe",
      "args": ["-m", "mmem.mcp"],
      "env": {
        "MMEM_DATA_DIR": ".mmem-data",
        "MMEM_EMBED_BACKEND": "hash"
      }
    }
  }
}
```

Registered into `reasonix.toml` via `install_source` (op=install, replace) and verified: the server starts and `tools/list` returns 6 tools. **After a Reasonix restart** the tools are callable from chat as `mcp-tool:mmem/memory_observe`, `mcp-tool:mmem/memory_recall`, … (the current session snapshot predates the registration).

### Cursor (alternative, not the primary environment)

`.cursor/mcp.json` exists with the same server (`${workspaceFolder}`-expanded paths). Steps to activate there: open this workspace → restart Cursor (or *Developer: Reload Window*) → Settings → MCP → verify `mmem` enabled with 6 tools → self-test with `memory_observe`/`memory_recall`/`memory_sessions`.

### Shared store

Both configs point at the same `MMEM_DATA_DIR` (`.mmem-data`, gitignored). The CLI (`mmem ...`) and the MCP server read/write the same SQLite + JSONL store — no separate data paths. No in-memory cache: every `memory_recall` reads traces/index from disk, so CLI ingests are visible to the MCP server immediately.

`MMEM_EMBED_BACKEND=hash` keeps the server responsive (no model load on first observe, deterministic embeddings, matches the eval/CI profile).

## 3. Env knobs for dev (optional)

Edit the `env` block in `.mcp.json` (Reasonix) or `.cursor/mcp.json` (Cursor) and restart the client:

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
