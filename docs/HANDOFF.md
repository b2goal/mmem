# Session Handoff — mmem

**Created:** 2026-08-12 · **Updated:** 2026-08-12 (session 2) · **HEAD:** `17e7f4d`
**Purpose:** Handoff from a heavy review session (session 1) plus the bug-fix/hardening session (session 2). Read this first in the next session; it summarizes the full project review, verified bugs, fixes applied, and remaining work.

---

## 1. Project at a glance

- **What:** `mmem` — Zero-Mem MCP server for Cursor. Python monolith, MCP stdio transport, zero-LLM-token memory operations (store traces locally, retrieve evidence with BM25 + graph + hierarchy + optional dense).
- **Layout:** `src/mmem/{cli,config,models,formatting,store,ingest,mcp,services,retrieval,embed,hierarchy,substrate,index,eval}` (~3k LOC), `tests/` (41 tests, ~2s, offline), `docs/PLAN.md`, `.cursor/skills/`, `.github/workflows/ci.yml`.
- **Status:** Phases 0–4 done (core → MCP+BM25 → substrate graph/hierarchy → dual-view retrieval → dense embedding). Phase 5 (Cursor hooks) and Phase 6 (polish/CI) not done.
- **Reference paper:** arXiv 2607.29377 "Zero-Mem: Zero-Token Memory Operations for LLM Agents" — the project re-implements its memory pipeline (see §4).

## 2. How to run

```bash
.venv/Scripts/python.exe -m pytest          # tests — fast, offline (conftest pins hash backend)
.venv/Scripts/python.exe -m mmem.mcp        # MCP stdio server
.venv/Scripts/python.exe -m mmem.cli eval --check-baseline tests/fixtures/eval_baseline.json
```

- Environment quirks: `.venv` has **full extras installed** (`sentence-transformers 5.7.0`, `mcp 2.0.0`); `BAAI/bge-small-en-v1.5` is already cached in `~/.cache/huggingface` (the test suite no longer touches it — `tests/conftest.py` pins `MMEM_EMBED_BACKEND=hash`).
- Env vars: `MMEM_DATA_DIR` (default `.mmem-data`), `MMEM_EMBED_BACKEND` (auto/hash/sentence-transformers/openvino), `MMEM_EMBED_ENABLED`, `MMEM_DENSE_SEED`, `MMEM_AUTO_INDEX` (default 1), `MMEM_EMBED_MODEL`, `MMEM_USE_OPENVINO`.

## 3. Review findings (all verified by execution/probes)

### 3.1 Confirmed bugs — **all four fixed in session 2**

| # | Bug | Fix |
|---|-----|-----|
| 1 | **Path traversal** — `project`/`session_id` used raw as path components | `config.safe_component()` applied in `project_slug`, `TraceStore`, `ProjectIndexer`, `DenseStore` |
| 2 | **Latency regression never fails** — `compare_to_baseline` appends regression but leaves `passed=True` | `report.passed = False` added in latency branch |
| 3 | **Chronology scrambled** — units sorted by `(timestamp, uuid4-hex)`; same-timestamp imports gave random turn/episode/adjacency order | `TraceUnit.seq` per-session ordinal assigned on append, backfilled from JSONL line order on load; `unit_order_key` used in builder/graph/dense |
| 4 | **Numbers treated as temporal cues** — `temporal_cues` = dates + *all* numbers; substring match vs ISO timestamps inflated nearly every unit | cues now date-like only (`_DATE_RE` covers ISO datetimes + `M/D/YYYY`) |

Commit: `59d2479`. Eval became **deterministic** (was 83.3↔100.0 randomly on the same commit).

### 3.2 Design flaws (fixed / remaining)

1. **Index freshness (biggest, fixed):** `MemoryService.observe_trace` now rebuilds the project index after every observe (`MMEM_AUTO_INDEX=0` disables); `explain()` reports `indexed_units`/`stale`. **Still missing:** incremental index (full rebuild is O(n) per observe — fine for current sizes; with sentence-transformers, set `MMEM_EMBED_BACKEND=hash` for interactive use).
2. **Split-brain storage (fixed):** `ProjectIndexer` derives its root from the injected store, so `graph.db` and `hierarchy.json` always share one root.
3. **Unversioned persistence (open):** `hierarchy.json`/`dense_vectors.json` have no schema version; `load_hierarchy` uses `TurnNode(**item)` → `TypeError` on older/newer payloads.
4. **Dense vectors as JSON (open):** `list[list[float]]`, whole file loaded per `score()` — should be numpy/SQLite blobs.
5. **Module-level singleton (fixed):** MCP server built via `create_server(service)` factory; `MemoryService` takes a `Config` composition root.
6. **Default config contradiction (open):** `MMEM_EMBED_BACKEND=auto` + `MMEM_EMBED_ENABLED=1` builds dense index with the real model, but `dense_seed_in_retrieval()` returns `False` for `"auto"` → dense never used in retrieval by default (see §7.5).
7. **~15 magic numbers (open):** γ=0.6, ρ=0.6, weights [0.55,0.45], floors 0.97/1e-6, factors 0.35/0.25/0.85… no config layer; `route_query(override=...)` is dead API.
8. **`append()` not transactional (open):** JSONL write then separate count update; no locking — concurrent writers / mid-crash drift.
9. **Eval process (open):** "hit" = substring keyword match (not relevance); `eval_baseline.json` embeds a machine-specific fixture path; latency is machine-dependent; CI eval baseline deliberately excludes latency (see below).

### 3.3 Test issues — **fixed in session 2**

- `tests/conftest.py` pins `MMEM_EMBED_BACKEND=hash` + `MMEM_EMBED_ENABLED=1` and resets the embedder — suite is offline and ~2s.
- `test_create_embedder_defaults_to_hash_without_ml_deps` now simulates a missing `sentence-transformers` via a fake `__import__` instead of depending on the host env.
- CI (`.github/workflows/ci.yml`): pytest on 3.11/3.13 + an `eval-regression` job that seeds a store from `tests/fixtures/transcripts` and checks `tests/fixtures/ci_baseline.json` (recall/mrr only).

## 4. Paper-fidelity assessment (arXiv 2607.29377)

Verdict: **faithful skeleton, weak in the dense/sentence machinery.** Unchanged from session 1 — see §7.5 for the alignment options.

- **Matches exactly:** graph edge weight Eq. 4; adjacency edges; hierarchy turn/window/episode/local; min-max normalization + fusion Eq. 12-13; Personalized PageRank Eq. 10 (γ=0.6, 25 iters); γ=ρ=0.6; top-5 budget; provenance preservation; zero-LLM memory ops.
- **Missing/divergent:** Eq. 8 entity alignment via dense cosine (lexical fallback); Eq. 9 sentence-level propagation; Eq. 15 Filter+Rank calibration (weight multiply only); BGE-M3 (defaults to `bge-small-en-v1.5`); spaCy NER (regex fallback default); a 3rd fusion term + BM25 floor/tiebreak extensions not in the paper; eval on a self-made fixture, not LoCoMo/HotpotQA.

## 5. Changes made (session 2)

1. `59d2479 fix: address confirmed review bugs 1-4` — path traversal, latency-fail, per-session ordinals, date-only temporal cues (+8 tests).
2. `27896ab feat(index): auto-maintain index on observe via composition root` — `Config` dataclass (`config.py`), root propagation fix, auto-rebuild on observe with `MMEM_AUTO_INDEX` knob, `explain()` freshness, `DualViewRetriever(dense_seed=...)`, `create_server(service)` MCP factory (+4 tests).
3. `17e7f4d test: pin deterministic embed backend and wire CI` — `tests/conftest.py`, deterministic embedder fallback test, transcripts fixture + `ci_baseline.json`, `.github/workflows/ci.yml`.
4. `eval_baseline.json` **regenerated** to the deterministic values: recall_at_k **83.3**, mrr **0.833** (was 100.0/0.84 — that old number was a lucky random-ordering draw). Two queries now consistently miss (see §6).

## 6. Known retrieval misses (post-fix, deterministic)

Eval `--check-baseline` passes, but two of 12 fixture queries miss:

- `BM25 memory recall implementation` (keywords: `Bm25Retriever`, `rank_bm25`, `memory_recall`) — the ground-truth units are tool-JSON records containing those identifiers; plain BM25 puts them at ranks 4–5 (a knife-edge hit), but the dual-view fusion (graph view dominant at 0.6 for the relational route + min-max normalization + the 3rd fusion term) pushes the best one to final rank 7.
- `brainstorm architecture decisions one by one` (keywords: `AskQuestion`, `quyết định`, `kiến trúc` — **Vietnamese**) — the ground truth is Vietnamese while the query is English; the ASCII-only tokenizer shreds Vietnamese words (`quyết định` → `['quy','t','nh']`), so **plain BM25 misses too** (bm25=0 for all 17 ground-truth units). Only the dense channel can bridge this, and it is off by default for the `auto` backend.

Root causes: fusion-weight/calibration quality (design flaws 7/9) for query 1; **cross-lingual gap** for query 2 (fix = multilingual dense, BGE-M3, on by default). Both are targets of the paper-alignment phase (`docs/PLAN.md` Phase 7), with canary gates.

## 7. Suggested next steps (priority order)

1. ~~Fix confirmed bugs 1–4~~ **done** (`59d2479`).
2. ~~Index lifecycle: auto-maintain on observe + freshness~~ **done** (`27896ab`); incremental index still open (see §3.2.1).
3. ~~Composition root + MCP injection~~ **done** (`27896ab`).
4. ~~Test hardening + CI~~ **done** (`17e7f4d`).
5. **Plan revised (session 2):** `docs/PLAN.md` now plans Phases 5–8 — Cursor hooks (auto-ingest), polish + eval methodology (relevance-based, cross-lingual), **paper alignment** (Eq. 8–9, Eq. 15, BGE-M3 default + dense seed on for `auto`, spaCy NER, extension decision; canary gates: the two misses above), and a **dogfooding feedback loop** (mmem self-hosts in its own dev: hooks ingest dev sessions → eval on the real corpus → failed real queries become canaries → upgrades → re-baseline).
6. **Next session starts with Phase 5** (hooks + dogfood wiring in this repo), then Phase 7 paper alignment. Current baseline reference: recall 83.3 / mrr 0.833 (hash backend + dense seed 1).

## 8. Repo hygiene notes

- `.reasonix/desktop-topic-*.json` are untracked harness state — still not gitignored.
- `docs/PLAN.md` restructured (session 2): Phases 0–4 done; Phases 5–8 planned — hooks, polish + eval methodology, paper alignment, dogfooding loop.
- CI present (`.github/workflows/ci.yml`); no lint config yet (`.ruff_cache` ignored but ruff not configured).
