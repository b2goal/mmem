# mmem Implementation Plan

Zero-Mem MCP server for Cursor. Replaces agentmemory. Python monolith, MCP stdio, paper-faithful retrieval, zero LLM in memory ops.

**Status:** Phases 0–4 done (core → MCP+BM25 → substrate graph/hierarchy → dual-view retrieval → dense embedding). Review bugs 1–4 fixed; index auto-maintenance, composition root, and CI wired (see `docs/HANDOFF.md`). Phase 5 (hooks) is next — it is the enabler for the **dogfooding loop**. Paper alignment (Phase 7) is the confirmed goal.
**Last updated:** 2026-08-12 (session 2)

---

## Locked decisions

| Topic | Decision |
|-------|----------|
| vs agentmemory | Full replacement; keep tool names (`memory_recall`, `memory_save`, …) |
| Stack | Python monolith (`mmem` package) |
| Transport | MCP stdio (Phase 1); no HTTP |
| Hooks | `mmem` CLI subprocess bridge (Phase 5) |
| Retrieval goal | **Full paper alignment** (user decision, session 2): implement Eq. 8–9 + Eq. 15, BGE-M3 dense, spaCy NER; 3rd-fusion-term/floor/tiebreak extensions explicitly documented or dropped |
| Embedding | Default → `BAAI/bge-m3` (multilingual, 1024-dim, paper model); `intfloat/multilingual-e5-small` as the light alternative; OpenVINO INT8 on Intel laptop; `MMEM_EMBED_MODEL` override stays |
| Dense in retrieval | **On by default** — fix the `auto`-backend contradiction (`dense_seed_in_retrieval()` must not return `False` when a real embedder resolves) |
| Dogfooding | **mmem self-hosts in its own dev environment**: hooks auto-ingest this repo's dev sessions; eval runs on the real corpus; failed real queries become eval canaries that drive upgrades |
| Eval | Relevance-based judgment (not substring keyword match); cross-lingual cases included; baseline regenerated on the dogfood corpus |
| Memory ops | Zero LLM tokens; MCP returns evidence only |
| Cursor target | See `.cursor/skills/mmem-cursor-target/SKILL.md` |
| Git discipline | Commit per logical unit — `commit-on-change` skill |

---

## Target architecture

```
┌─────────────────────────────────────────────────────────┐
│ Cursor Agent (incl. mmem's own dev sessions — dogfood)  │
│  ├─ MCP tools/call (stdio)                              │
│  └─ Hooks Phase 5 → mmem CLI (auto-ingest)              │
└────────────┬────────────────────────────────────────────┘
             │
┌────────────▼────────────────────────────────────────────┐
│ mmem (Python)                                           │
│  ├─ mmem.mcp          MCP stdio server + tool handlers  │
│  ├─ mmem.cli          observe / import / eval commands  │
│  ├─ ingest/           trace units, sessions, turns      │
│  ├─ store/            SQLite + JSONL provenance         │
│  ├─ substrate/        entity-context graph (spaCy)      │
│  ├─ hierarchy/        turn → window → episode → local   │
│  ├─ retrieval/        dual-view, PageRank, fusion       │
│  ├─ calibration/      Filter + Rank (Eq. 15)            │
│  └─ embed/            BGE-M3 dense + BM25 hybrid        │
└────────────┬────────────────────────────────────────────┘
             │
┌────────────▼────────────────────────────────────────────┐
│ MMEM_DATA_DIR (default: .mmem-data/)                    │
│  projects/{project_id}/                                 │
│    traces/{session_id}.jsonl                            │
│    graph.db                                             │
│    hierarchy.json                                       │
│    dense_vectors.*                                      │
│  dev/eval-runs/   ← run history + baselines             │
└─────────────────────────────────────────────────────────┘
```

---

## Phases overview

| Phase | Goal | Est. |
|-------|------|------|
| **0–4** | Core → MCP+BM25 → substrate graph/hierarchy → dual-view retrieval → dense embedding | ✅ done (41 tests; eval deterministic) |
| **5** | Cursor hooks — auto-ingest + dogfooding enabler | 3–4 days |
| **6** | Polish — governance/export/audit tools, `.env.example`, README migration, eval methodology | 3–5 days |
| **7** | Paper alignment — Eq. 8–9, Eq. 15, BGE-M3, spaCy NER, extension decision | 1–2 weeks |
| **8** | Dogfooding feedback loop — continuous, runs across 5–7 | ongoing |

---

## Phase 0–4 — Done (history)

Shipped: MCP stdio server (`create_server(service)` factory), CLI (`observe/import-transcripts/sessions/recall/index/explain/eval`), trace store (SQLite `mmem.db` + JSONL, per-session `seq` ordinals, path-traversal hardening), entity-context graph + hierarchy (`hierarchy.json`), dual-view retrieval (BM25 + PageRank + hierarchy + dense seed), embedding backends (hash / sentence-transformers / OpenVINO), eval tooling (`benchmark.py` + `run_log.py` + baseline checks), CI (pytest 3.11/3.13 + eval-regression job).

---

## Phase 5 — Cursor hooks (auto-ingest; dogfooding enabler)

**Goal:** every dev session (starting with mmem's own repo) auto-populates traces with zero manual `memory_observe`.

### 5.1 CLI session commands

- [ ] `mmem session start --id <id> --project <slug>` — register session, set ordinal
- [ ] `mmem session end --id <id>` — close session (`ended_at`)
- [ ] Fast path: append JSONL only (< 100 ms); index maintenance stays on `observe()` (`MMEM_AUTO_INDEX`)

### 5.2 Hook scripts + wiring

- [ ] `.cursor/scripts/mmem-session-start.mjs`, `mmem-prompt-submit.mjs`, `mmem-post-tool-use.mjs`, `mmem-post-tool-failure.mjs`, `mmem-session-end.mjs`
- [ ] `.cursor/hooks.json` — wire events per `hooks-contract.md`
- [ ] **Dogfood wiring:** activate hooks + MCP config in this repo so mmem's own development is ingested
- [ ] Cloud-agent fallback: derive `session_id` from hook payload when `sessionStart` unavailable

### Done when

- mmem's own dev sessions appear in `mmem sessions` without manual observe
- `memory_recall` finds tool outputs from earlier mmem dev sessions

### Commit units

1. `feat(cli): session start/end commands`
2. `feat(hooks): Cursor hook scripts and hooks.json`
3. `chore(dogfood): enable hooks + MCP for this repo`
4. `test(hooks): stdin JSON mapping contract`

---

## Phase 6 — Polish & eval methodology

### 6.1 Tool parity (agentmemory replacement)

- [ ] `memory_governance_delete`, `memory_export`, `memory_audit`
- [ ] `.env.example` — document every `MMEM_*` var (add `MMEM_AUTO_INDEX`, `MMEM_EMBED_MODEL`, …)
- [ ] README: uninstall/replace agentmemory migration guide

### 6.2 Eval methodology (fix design flaw #9)

- [ ] Replace substring-keyword "hit" with relevance judgment (judge top-k: relevant/not; or golden-unit lists per query)
- [ ] Add cross-lingual eval cases (English query → Vietnamese evidence, e.g. the `brainstorm architecture decisions` canary)
- [ ] Eval runs against the **dogfood corpus** (real dev traces), not only the hand-made fixture
- [ ] Track per-query history so canaries don't silently regress

### Done when

- `mmem eval` numbers are meaningful on real data and every failed real query has a canary entry
- agentmemory can be uninstalled from `.cursor/mcp.json` and mmem used alone

---

## Phase 7 — Paper alignment (arXiv 2607.29377)

**Goal:** implement the paper's dense/calibration machinery that mmem currently diverges from; keep what aligns (Eq. 4 graph weights, Eq. 10 PageRank, hierarchy, γ=ρ=0.6, fusion Eq. 12–13). Reference copy of the paper: `docs/paper/arxiv-2607.29377.md`.

### 7.1 Dense channel on by default

- [ ] Fix `dense_seed_in_retrieval()` for `auto`: return `True` when a real embedder resolves (design flaw #6)
- [ ] Default model → `BAAI/bge-m3`; `intfloat/multilingual-e5-small` documented as light alternative; keep `MMEM_EMBED_MODEL` override
- [ ] OpenVINO INT8 export path for the chosen model on Intel laptop
- [ ] **Canary gate:** `brainstorm architecture decisions one by one` (Vietnamese ground truth) flips miss → hit

### 7.2 Eq. 8 — dense entity alignment

- [ ] Replace lexical `_entity_matches` (`graph_view.py`) with dense cosine similarity between query entity mentions and graph entity representations
- [ ] Keep lexical fallback when dense is unavailable (hash backend)

### 7.3 Eq. 9 — sentence-level propagation

- [ ] Sentence-level scoring `sim(q, z)` for each sentence `z` in candidate contexts
- [ ] Build the PageRank reset from entity-context weights × sentence similarity (replace the direct entity-context reset)

### 7.4 Eq. 15 — Filter + Rank calibration

- [ ] Two-stage: `Filter` (structural/score gate) then `Rank` (deterministic re-rank by combined evidence)
- [ ] Preserve provenance + zero-LLM constraint
- [ ] Re-tune magic numbers (γ, ρ, weights, floors) behind a config layer (design flaw #7)

### 7.5 NER

- [ ] Enable the spaCy path (`extract_entities(use_spacy=True)`) with regex fallback, or explicitly document regex-only as a deliberate trade-off
- [ ] Measure NER quality on the dogfood corpus

### 7.6 Extension decision (paper vs pragmatic)

- [ ] Decide for each of: 3rd fusion term (`combined_seed`), `apply_bm25_floor`, `apply_lexical_tiebreak` — keep (configurable + documented as delta) or drop (paper-exact)
- [ ] Default lean: keep behind config knobs, evaluate on canaries, drop only if paper-exactness is required

### Done when

- Eq. 8–9 + Eq. 15 implemented and unit-tested
- Both known eval misses (BM25 memory recall; brainstorm) resolved or explicitly justified
- Baseline regenerated; recall/mrr on the dogfood corpus ≥ current, no canary regressions

### Commit units

1. `feat(embed): multilingual default model + dense seed on for auto`
2. `feat(retrieval): dense entity alignment (Eq. 8)`
3. `feat(retrieval): sentence-level propagation (Eq. 9)`
4. `feat(calibration): Filter + Rank (Eq. 15)`
5. `refactor(config): expose retrieval weights`
6. `feat(eval): relevance judgment + cross-lingual cases`

---

## Phase 8 — Dogfooding feedback loop (continuous)

**Goal:** mmem's own development is the test bed — real usage evaluates it and drives upgrades.

### The loop (repeat per dev cycle)

```
dev session (hooks auto-ingest)
        │
        ▼
eval on dogfood corpus (recall@5 / mrr / latency, per-query history)
        │
        ▼
missed/weak real query ──► add as eval canary (with golden unit)
        │
        ▼
fix/upgrade (paper alignment or tuning) ──► verify canary flips
        │
        ▼
regenerate baseline on the grown corpus
```

### Tasks

- [ ] Periodic (weekly or per-milestone): `mmem eval` over the dogfood corpus; record run history
- [ ] Canary registry: failed real queries committed to the eval fixture with golden units
- [ ] Baseline regeneration cadence documented (hash backend + dense seed for determinism; latency advisory)
- [ ] Cross-session metrics trend (does the store get better as the corpus grows?)

### Done when

- The loop is documented and followed for one full dev cycle
- Every retrieval change is gated by the canary set

---

## Milestone checklist

| Milestone | Phase | Verification |
|-----------|-------|--------------|
| M0–M4 | 0–4 | ✅ done |
| M5: Auto ingest | 5 | hooks populate traces from mmem's own dev sessions |
| M6: agentmemory replaced | 6 | tool parity + README migration guide |
| M7: Paper-aligned retrieval | 7 | Eq. 8–9/15 implemented; canary queries flip; dogfood eval ≥ current |
| M8: Dogfood loop live | 8 | weekly eval cadence; canaries tracked; baseline regenerated on real corpus |

---

## Next action

Start **Phase 5** — implement `mmem session start/end`, hook scripts + `.cursor/hooks.json`, and wire dogfooding into this repo so the first real dev traces land in `.mmem-data` and the Phase 8 loop can begin. Paper alignment (Phase 7) follows once the store is self-feeding.
