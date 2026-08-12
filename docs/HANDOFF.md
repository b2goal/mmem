# Session Handoff — mmem

**Created:** 2026-08-12 · **HEAD:** `c286199` (14 commits)
**Purpose:** Handoff from a heavy review session. Read this first in the next session; it summarizes the full project review, verified bugs, design flaws, paper-fidelity assessment, and changes made.

---

## 1. Project at a glance

- **What:** `mmem` — Zero-Mem MCP server for Cursor. Python monolith, MCP stdio transport, zero-LLM-token memory operations (store traces locally, retrieve evidence with BM25 + graph + hierarchy + optional dense).
- **Layout:** `src/mmem/{cli,config,models,formatting,store,ingest,mcp,services,retrieval,embed,hierarchy,substrate,index,eval}` (~2.9k LOC), `tests/` (~520 LOC, 31 tests), `docs/PLAN.md`, `.cursor/skills/`.
- **Status:** Phases 0–4 done (core → MCP+BM25 → substrate graph/hierarchy → dual-view retrieval → dense embedding). Phase 5 (Cursor hooks) and Phase 6 (polish/CI) not done.
- **Reference paper:** arXiv 2607.29377 "Zero-Mem: Zero-Token Memory Operations for LLM Agents" — the project re-implements its memory pipeline (see §4).

## 2. How to run

```bash
.venv/Scripts/python.exe -m pytest          # tests
.venv/Scripts/python.exe -m mmem.mcp        # MCP stdio server
.venv/Scripts/python.exe -m mmem.cli eval --check-baseline tests/fixtures/eval_baseline.json
```

- Environment quirks: `.venv` has **full extras installed** (`sentence-transformers 5.7.0`, `mcp 2.0.0`); `BAAI/bge-small-en-v1.5` is already cached in `~/.cache/huggingface` (test runs download it otherwise).
- Env vars: `MMEM_DATA_DIR` (default `.mmem-data`), `MMEM_EMBED_BACKEND` (auto/hash/sentence-transformers/openvino), `MMEM_EMBED_ENABLED`, `MMEM_DENSE_SEED`.

## 3. Review findings (all verified by execution/probes; code unchanged)

### 3.1 Confirmed bugs

| # | Bug | Location |
|---|-----|----------|
| 1 | **Path traversal** — `project`/`session_id` used raw as path components; probe wrote files outside `MMEM_DATA_DIR` | `store/trace_store.py:44-50`, `config.py:15-19` |
| 2 | **Latency regression never fails** — `compare_to_baseline` appends latency regression but leaves `passed=True` | `eval/run_log.py:173-185` |
| 3 | **Chronology scrambled** — units sorted by `(timestamp, uuid4-hex)`; transcript imports give all units the same timestamp → random turn/episode/adjacency order | `models.py:36`, `hierarchy/builder.py:62`, `graph_store.py:78` |
| 4 | **Numbers treated as temporal cues** — `temporal_cues` = dates + *all* numbers; substring match vs ISO timestamps gives +0.35 to nearly every unit | `retrieval/query_profile.py:38,60`, `retrieval/hierarchy_view.py:27-32,76` |

### 3.2 Design flaws (see previous review for detail)

1. **Index freshness (biggest):** `observe()` only appends traces; graph/hierarchy/dense need manual `mmem index rebuild`. Stale/missing `hierarchy.json` → `DualViewRetriever` silently falls back to BM25 (`dual_view.py:87-89`). No incremental index.
2. **Split-brain storage:** `ProjectIndexer.root = data_dir()` while `store.root`/`GraphStore.root` come from the passed root — probe showed `graph.db` and `hierarchy.json` landing in different dirs when no env var set.
3. **Unversioned persistence:** `hierarchy.json`/`dense_vectors.json` have no schema version; `load_hierarchy` uses `TurnNode(**item)` → `TypeError` on both older and newer payloads.
4. **Dense vectors as JSON** (`list[list[float]]`, whole file loaded per `score()`) — does not scale; should be numpy/SQLite blobs.
5. **Module-level singleton** `_service = MemoryService()` at import in `mcp/server.py:16` — no DI, not unit-testable.
6. **Default config contradiction:** `MMEM_EMBED_BACKEND=auto` + `MMEM_EMBED_ENABLED=1` builds dense index with the real model, but `dense_seed_in_retrieval()` returns `False` for `"auto"` → dense never used in retrieval by default.
7. **~15 magic numbers** (γ=0.6, ρ=0.6, weights [0.55,0.45], floors 0.97/1e-6, factors 0.35/0.25/0.85…) scattered with no config layer; `route_query(override=...)` is dead API.
8. **`append()` not transactional** (JSONL write then separate count update; no locking) — concurrent writers / mid-crash drift.
9. **Eval process:** "hit" = substring keyword match (not relevance); `eval_baseline.json` embeds an absolute Windows path; latency in baseline is machine-dependent; no CI.

### 3.3 Test issues

- `tests/test_phase4_embed.py::test_create_embedder_defaults_to_hash_without_ml_deps` **fails** in this env (sentence-transformers installed) — env-dependent; should `pytest.importorskip` or monkeypatch.
- No `conftest.py`; suite hits HuggingFace (downloads model, ~50s) — pin `MMEM_EMBED_BACKEND=hash` / `MMEM_EMBED_ENABLED=0` in tests.

## 4. Paper-fidelity assessment (arXiv 2607.29377)

Verdict: **faithful skeleton, weak in the dense/sentence machinery.**

- **Matches exactly:** graph edge weight Eq. 4 (`count/total` per unit, `graph_store.py:88-107`); adjacency edges; hierarchy turn/window/episode/local; min-max normalization + fusion Eq. 12-13 (`scoring.py`, `fusion.py`); Personalized PageRank Eq. 10 (`scoring.py:32-67`, γ=0.6, 25 iters); γ=ρ=0.6; top-5 budget; provenance preservation; zero-LLM memory ops.
- **Missing/divergent:**
  - Eq. 8 entity alignment via **dense cosine** → replaced by lexical `_entity_matches` (`graph_view.py:9-17`).
  - Eq. 9 sentence-level propagation with `sim(q,z)` → not implemented; reset built directly from entity-context weights.
  - Eq. 15 calibration `Filter + Rank` → only weight multiply + score>0 filter (`calibration.py:44-57`).
  - Eq. 16 answer calibration → N/A (mmem has no reader/answer stage).
  - Dense model: paper uses **BGE-M3**; default here is `bge-small-en-v1.5`; NER: paper uses spaCy, mmem defaults to regex fallback (`use_spacy=False`).
  - mmem adds a **3rd fusion term** (`combined_seed` BM25+dense with `lexical_rho`, `dual_view.py:129-134`) + `apply_bm25_floor`/`apply_lexical_tiebreak` — extensions not in the paper.
  - Eval is on a self-made 12-query fixture (from this repo's own transcripts), not LoCoMo/HotpotQA — numbers not comparable.

## 5. Changes made this session

1. **New project skill** `.reasonix/skills/temp-scripts/SKILL.md` — scratch/probe scripts must go under `<workspace>/.temp/` (gitignored), cleaned up before finishing.
2. **`.gitignore`** — added `.temp/`.
3. **Commit:** `c286199 chore: add temp-scripts skill and gitignore .temp`.

## 6. Repo hygiene notes

- `.reasonix/desktop-topic-*.json` are untracked harness state — decide whether to gitignore.
- `docs/PLAN.md` is stale ("Phase 2 complete; Phase 3 next") — update if touched.
- No CI (`.github/`), no lint config (`.ruff_cache` ignored but ruff not configured).

## 7. Suggested next steps (priority order)

1. Fix confirmed bugs 1–4: sanitize `project`/`session_id`; set `passed=False` on latency regression; add per-session ordinal ordering; restrict temporal cues to date-like patterns.
2. Index lifecycle: auto-maintain graph/hierarchy/dense on `observe()` (or expose freshness in `explain()`).
3. Composition root: single root/config object; inject service into MCP server (drop module singleton).
4. Test hardening: add `conftest.py` pinning `MMEM_EMBED_BACKEND=hash`; skip env-dependent embedder test; wire CI to run `pytest` + `mmem eval --check-baseline`.
5. Paper alignment (if that is the goal): enable dense seed by default + BGE-M3; implement Eq. 8-9 (dense entity alignment + sentence propagation); real `Filter`/`Rank` calibration; document or drop the 3rd fusion term.
