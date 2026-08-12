# mmem Implementation Plan

Zero-Mem MCP server for Cursor. Replaces agentmemory. Python monolith, MCP stdio, paper-faithful retrieval, zero LLM in memory ops.

**Status:** Phases 0–4 complete (core → MCP+BM25 → substrate graph/hierarchy → dual-view retrieval → dense embedding). Phase 5 (Cursor hooks) and Phase 6 (polish/CI) not done. Review bugs 1–4 fixed; index auto-maintenance, composition root, and CI wired — see `docs/HANDOFF.md`.  
**Last updated:** 2026-08-12 (session 2)

---

## Locked decisions

| Topic | Decision |
|-------|----------|
| vs agentmemory | Full replacement; keep tool names (`memory_recall`, `memory_save`, …) |
| Stack | Python monolith (`mmem` package) |
| Transport | MCP stdio (Phase 1); no HTTP |
| Hooks | Phase 2 via `mmem` CLI subprocess |
| Retrieval | Paper-faithful: graph + hierarchy + PageRank + routing + calibration |
| Embedding | Configurable; default `bge-small` on CPU; `BGE-M3` + OpenVINO optional |
| Memory ops | Zero LLM tokens; MCP returns evidence only |
| Cursor target | See `.cursor/skills/mmem-cursor-target/SKILL.md` |
| Git discipline | Commit per logical unit — `commit-on-change` skill |

---

## Target architecture

```
┌─────────────────────────────────────────────────────────┐
│ Cursor Agent                                            │
│  ├─ MCP tools/call (stdio)                              │
│  └─ Hooks Phase 2 → mmem CLI                            │
└────────────┬────────────────────────────────────────────┘
             │
┌────────────▼────────────────────────────────────────────┐
│ mmem (Python)                                           │
│  ├─ mmem.mcp          MCP stdio server + tool handlers  │
│  ├─ mmem.cli          observe / session commands        │
│  ├─ ingest/           trace units, sessions, turns      │
│  ├─ store/            SQLite + JSONL provenance          │
│  ├─ substrate/        entity-context graph (spaCy)    │
│  ├─ hierarchy/        turn → window → episode → local   │
│  ├─ retrieval/        dual-view, PageRank, fusion        │
│  ├─ calibration/      deterministic filter + rank       │
│  └─ embed/            BM25 + dense (OpenVINO optional)  │
└────────────┬────────────────────────────────────────────┘
             │
┌────────────▼────────────────────────────────────────────┐
│ MMEM_DATA_DIR (default: .mmem-data/)                    │
│  projects/{project_id}/                                 │
│    traces/{session_id}.jsonl                            │
│    graph.db                                             │
│    index/          BM25 + embedding cache               │
│    hierarchy.json                                       │
└─────────────────────────────────────────────────────────┘
```

---

## Phases overview

| Phase | Goal | Est. |
|-------|------|------|
| **0** | Scaffold + contracts | 2–3 days |
| **1** | MCP + ingest + basic recall | 1 week |
| **2** | Paper substrate (graph + hierarchy) | 1 week |
| **3** | Paper retrieval (dual-view + calibration) | 1 week |
| **4** | OpenVINO + embedding pipeline | 3–4 days |
| **5** | Cursor hooks (CLI bridge) | 3–4 days |
| **6** | Polish, eval, docs | 3–5 days |

**Total:** ~4–6 weeks part-time

---

## Phase 0 — Scaffold & contracts

**Goal:** Runnable empty MCP server; CI-ready layout.

### Tasks

- [ ] `pyproject.toml` — deps: `mcp`, `fastapi` (optional later), `spacy`, `rank-bm25`, `sentence-transformers`, `networkx`, `sqlite-utils`
- [ ] Package layout:

```
src/mmem/
  __init__.py
  mcp.py              # MCP entry: python -m mmem.mcp
  cli.py              # mmem observe | session start|end
  config.py           # MMEM_DATA_DIR, embed model, OpenVINO flag
  ingest/
  store/
  substrate/
  hierarchy/
  retrieval/
  calibration/
  embed/
tests/
  contract/
    test_mcp_tools.py
.cursor/mcp.json
.gitignore            # .mmem-data/, models cache, .venv
```

- [ ] `.cursor/mcp.json` — Cursor MCP config template
- [ ] Contract test skeleton: `tools/list` shape, `tools/call` content envelope
- [ ] README minimal: install, run MCP, env vars

### Done when

- `python -m mmem.mcp` starts without error
- `tools/list` returns empty or stub tools
- One contract test passes

### Commit units

1. `chore: scaffold pyproject and package layout`
2. `feat(mcp): stub stdio server with tools/list`
3. `chore: add mcp.json and gitignore`

---

## Phase 1 — Ingest + MCP tools + basic recall

**Goal:** Cursor can call tools; traces persist; BM25 recall works.

### 1.1 Store layer

- [ ] `TraceUnit` model: `id`, `session_id`, `project`, `timestamp`, `hook_type`, `content`, `metadata`, `source_type` (`observation` | `curated`)
- [ ] JSONL append per session: `traces/{session_id}.jsonl`
- [ ] SQLite index: sessions, observation counts, project scope
- [ ] `SessionManager`: start / end / list

### 1.2 Ingest

- [ ] `observe(payload)` — validate, append JSONL, enqueue index job
- [ ] Turn boundary: group by `user_prompt` + following tool calls (metadata flag)

### 1.3 MCP tools (Phase 1 subset)

| Tool | Implementation |
|------|----------------|
| `memory_observe` | → `observe()` |
| `memory_save` | → `observe()` with `source_type=curated`, higher weight |
| `memory_sessions` | → `SessionManager.list()` |
| `memory_recall` | → BM25 only over trace text (no graph yet) |

### 1.4 MCP contract compliance

- [ ] Deterministic tool order in `tools/list`
- [ ] All errors → `isError: true` + text content
- [ ] Log to stderr only
- [ ] Contract tests for each tool

### Done when

- Register mmem in Cursor → tools appear
- `memory_observe` + `memory_recall` round-trip in Cursor chat
- Contract tests green

### Commit units

1. `feat(store): trace JSONL + SQLite session index`
2. `feat(ingest): observe pipeline`
3. `feat(mcp): memory_observe, memory_save, memory_sessions`
4. `feat(retrieval): BM25 memory_recall`
5. `test(contract): MCP tool schemas and responses`

---

## Phase 2 — Paper substrate (graph + hierarchy)

**Goal:** Non-generative structures over traces per Zero-Mem paper §3.1.

### 2.1 Entity–context graph

- [ ] spaCy NER on each trace unit → entity nodes + context nodes
- [ ] Edges: entity–context co-occurrence (weighted), context adjacency
- [ ] Store in SQLite / networkx export
- [ ] Lazy (re)build on observe or batch indexer

### 2.2 Temporal hierarchy

- [ ] `U_turn` — atomic units from ingest
- [ ] `U_window` — fixed or semantic window (N turns)
- [ ] `U_episode` — session boundary or time gap > 30min
- [ ] `U_local` — neighbor spans around candidate turns
- [ ] `hierarchy.json` per project

### 2.3 Index signals

- [ ] BM25 index over all hierarchy levels
- [ ] Dense embedding index (stub → Phase 4)

### Done when

- Graph + hierarchy built from sample traces
- Unit tests: NER entities, episode boundaries, provenance preserved

### Commit units

1. `feat(substrate): entity-context graph from spaCy NER`
2. `feat(hierarchy): turn/window/episode/local units`
3. `feat(index): BM25 over hierarchy levels`

---

## Phase 3 — Paper retrieval + calibration

**Goal:** Dual-view retrieval, fusion, closure, calibration — paper §3.2–3.4.

### 3.1 Query profile (heuristic, no LLM)

- [ ] `φ(q)`: subject, keywords, answer-type, temporal cues, boundary
- [ ] Extract from query text + regex (dates, numbers, quoted strings)

### 3.2 Routing

- [ ] `Route(q)` → relational vs local
- [ ] Weight ρ (default 0.6) for primary view

### 3.3 Graph view

- [ ] Entity match from query → dense similarity
- [ ] Activation propagation (eq. 9)
- [ ] Personalized PageRank (γ=0.6)
- [ ] Lexical refinement for names/dates

### 3.4 Hierarchy view

- [ ] Coarse-to-fine: episode → window → turn → local
- [ ] Structural compatibility signals (subject, temporal, boundary, type)

### 3.5 Fusion + closure + calibration

- [ ] Score normalization + fuse (eq. 12–13)
- [ ] Evidence closure: graph neighbors + local spans
- [ ] Deterministic filter + rank → `R(q)`
- [ ] `token_budget` trim on output

### 3.6 MCP tools (full)

- [ ] `memory_recall` → full pipeline
- [ ] `memory_smart_search` → + `expandIds`, graph expansion
- [ ] `zeromem_explain` → routing mode, scores, paths

### Done when

- Recall quality visibly better than BM25-only on hand-crafted multi-hop examples
- `zeromem_explain` shows dual-view scores

### Commit units

1. `feat(retrieval): query profile and routing`
2. `feat(retrieval): graph PageRank view`
3. `feat(retrieval): hierarchical coarse-to-fine view`
4. `feat(retrieval): fusion, closure, calibration`
5. `feat(mcp): memory_smart_search and zeromem_explain`

---

## Phase 4 — Embedding + OpenVINO

**Goal:** Dense retrieval + Intel laptop optimization.

### 4.1 Embedding backend

- [ ] `embed/` module with pluggable backend
- [ ] Default: `sentence-transformers` + `BAAI/bge-small-en-v1.5`
- [ ] Optional: `BAAI/bge-m3` via env `MMEM_EMBED_MODEL`

### 4.2 OpenVINO path

- [ ] `MMEM_USE_OPENVINO=1` → export/compile INT8 model
- [ ] Fallback to PyTorch if OpenVINO unavailable
- [ ] Lazy load on first recall (not at `tools/list`)

### 4.3 Index integration

- [ ] Dense vectors in `index/` (numpy or sqlite-vec)
- [ ] Graph + hierarchy views use dense seeds

### Done when

- Recall works on CPU laptop without GPU
- OpenVINO path tested on Windows Intel if available

### Commit units

1. `feat(embed): sentence-transformers backend with lazy load`
2. `feat(embed): OpenVINO optional backend`
3. `feat(index): dense vector store integration`

---

## Phase 5 — Cursor hooks (CLI bridge)

**Goal:** Auto-ingest without HTTP; hooks → `mmem` CLI → same store.

### 5.1 CLI commands

```bash
mmem session start --id <id> --project <slug>
mmem session end --id <id>
mmem observe --stdin          # JSON trace from stdin
```

- [ ] Fast path: append JSONL only (< 100ms)
- [ ] Background indexer (optional thread/subprocess)

### 5.2 Hook scripts

- [ ] `.cursor/scripts/mmem-session-start.mjs`
- [ ] `.cursor/scripts/mmem-prompt-submit.mjs`
- [ ] `.cursor/scripts/mmem-post-tool-use.mjs`
- [ ] `.cursor/scripts/mmem-post-tool-failure.mjs`
- [ ] `.cursor/scripts/mmem-session-end.mjs`
- [ ] `.cursor/hooks.json` — wire events per hooks-contract.md

### 5.3 Cloud agent fallback

- [ ] Derive `session_id` from hook payload when `sessionStart` unavailable
- [ ] `postToolUse` + `beforeSubmitPrompt` sufficient for ingest

### Done when

- Agent session auto-populates traces
- `memory_recall` finds tool outputs from same session without manual `memory_observe`

### Commit units

1. `feat(cli): session and observe commands`
2. `feat(hooks): Cursor hook scripts and hooks.json`
3. `test(hooks): stdin JSON mapping contract`

---

## Phase 6 — Polish & validation

### Tasks

- [ ] `memory_governance_delete`, `memory_export`, `memory_audit` (parity with agentmemory)
- [ ] `.env.example` — all `MMEM_*` env vars
- [ ] Install script / `pip install -e .`
- [ ] Hand eval script (LoCoMo-style Q&A over fixture traces)
- [ ] Performance: recall latency target < 500ms on laptop (BM25+dense, top-5)
- [ ] README: replace agentmemory setup guide

### Done when

- Can uninstall agentmemory from Cursor MCP config and use mmem only
- Documented migration path from agentmemory projects

---

## Dependencies (initial)

```toml
[project]
name = "mmem"
requires-python = ">=3.11"
dependencies = [
  "mcp>=1.9",
  "spacy>=3.7",
  "rank-bm25>=0.2",
  "networkx>=3.2",
  "sqlite-utils>=3.36",
  "sentence-transformers>=3.0",
  "numpy>=1.26",
]

[project.optional-dependencies]
openvino = ["openvino>=2024.3", "optimum-intel>=1.20"]
dev = ["pytest>=8.0", "pytest-asyncio>=0.24"]
```

Post-install: `python -m spacy download en_core_web_sm`

---

## Risk register

| Risk | Mitigation |
|------|------------|
| MCP Python SDK vs spec `2026-07-28` gap | Contract tests; pin SDK; validate envelope |
| spaCy on Windows install | Document `pip install` + model download |
| OpenVINO model export friction | Default PyTorch path always works |
| Hook timeout (10s) | CLI append-only; index async |
| Paper code not public | Implement from paper equations; ablation fixtures |
| Large `tool_output` in hooks | Truncate 8k like agentmemory |

---

## Milestone checklist

| Milestone | Phase | Verification |
|-----------|-------|--------------|
| M0: MCP boots | 0 | `tools/list` in Cursor |
| M1: Manual memory works | 1 | observe + recall in chat |
| M2: Structures built | 2 | graph + hierarchy unit tests |
| M3: Paper retrieval | 3 | explain tool shows dual-view |
| M4: Laptop perf | 4 | recall < 500ms top-5 |
| M5: Auto ingest | 5 | hooks populate traces |
| M6: agentmemory replaced | 6 | full tool parity + README |

---

## Next action

Continue from `docs/HANDOFF.md` §7. Remaining: Phase 5 (Cursor hooks), Phase 6 polish, and the conditional paper-alignment work (item 5 in the handoff: enable dense seed by default + BGE-M3, implement Eq. 8–9, real Filter/Rank calibration).
