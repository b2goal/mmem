# mmem Implementation Plan

Zero-Mem MCP server for Cursor. Replaces agentmemory. Python monolith, MCP stdio, paper-faithful retrieval, zero LLM in memory ops.

**Status:** Phases 0–7 done (core → MCP+BM25 → substrate graph/hierarchy → dual-view retrieval → dense embedding → **paper alignment: Eq. 8–9, Eq. 15, BGE-M3 default, dense seed on for auto, relevance-judged eval, OpenVINO INT4+GPU default**). Dogfood eval (OpenVINO INT4, hybrid NER, 190 units): recall_at_k 100.0 / mrr 0.845 (14/14); hash baseline 100.0/0.895; `brainstorm` cross-lingual canary hit@4. **Ưu tiên hiện tại: Phase 5A — singleton daemon** (hook bridge Reasonix đang freeze, chờ daemon); rà soát 2026-08-13.
**Last updated:** 2026-08-12 (session 3)

---

## Locked decisions

| Topic | Decision |
|-------|----------|
| vs agentmemory | Full replacement; keep tool names (`memory_recall`, `memory_save`, …) |
| Stack | Python monolith (`mmem` package) |
| Transport | MCP stdio cho client (Phase 1); **mmem daemon singleton dùng local HTTP (127.0.0.1) cho IPC nội bộ** (hooks/CLI/MCP → daemon) — xem Phase 5A |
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
| **0–4** | Core → MCP+BM25 → substrate graph/hierarchy → dual-view retrieval → dense embedding | ✅ done (60 tests; eval deterministic) |
| **5** | Cursor hooks — auto-ingest + dogfooding enabler | 3–4 days |
| **6** | Polish — governance/export/audit tools, `.env.example`, README migration, eval methodology | 3–5 days |
| **7** | Paper alignment — Eq. 8–9, Eq. 15, BGE-M3, spaCy NER, extension decision | ✅ done (session 3: 100.0/0.815 dogfood eval; canary flipped) |
| **8** | Dogfooding feedback loop — continuous, runs across 5–7 | ongoing |

---

## Phase 0–4 — Done (history)

Shipped: MCP stdio server (`create_server(service)` factory), CLI (`observe/import-transcripts/sessions/recall/index/explain/eval`), trace store (SQLite `mmem.db` + JSONL, per-session `seq` ordinals, path-traversal hardening), entity-context graph + hierarchy (`hierarchy.json`), dual-view retrieval (BM25 + PageRank + hierarchy + dense seed), embedding backends (hash / sentence-transformers / OpenVINO), eval tooling (`benchmark.py` + `run_log.py` + baseline checks), CI (pytest 3.11/3.13 + eval-regression job).

---

## Phase 5A — Singleton daemon server (ƯU TIÊN HÀNG ĐẦU)

**Problem (rà soát 2026-08-13):** mọi path hiện tại tự spawn process riêng mỗi lần gọi
(hook event, CLI recall, MCP tool) → mỗi process trả giá **cold load model INT4 ~10–15s**,
index không liên tục (hook append thô không vào dense/graph cho tới khi rebuild thủ công),
config dễ drift (`MMEM_OV_CACHE` relative, env khác nhau giữa path), và MCP plugin phụ
thuộc registry của Reasonix (project vs global, auto-start mong manh). Hook bridge đang
bị **freeze** — chờ daemon.

**Thiết kế chi tiết:** `docs/DAEMON-DESIGN.md` (draft 2026-08-13).

**Giải pháp:** một **mmem daemon singleton** — process duy nhất giữ toàn bộ memory
pipeline (model INT4-GPU **warm**, indexer, TraceStore), mọi đường ghi/đọc đều đi qua
nó = **single input function** thật sự (mỗi observe → incremental index, ~100–300ms vì
model warm).

```
Reasonix hooks ──┐
MCP stdio ───────┼──► mmem daemon (127.0.0.1:<port>, token auth) ──► MemoryService.observe_trace()
CLI ─────────────┘        │            (single input: observe + indexer.update incremental)
                          ├─ TraceStore (SQLite + JSONL — format GIỮ NGUYÊN, migrate 0)
                          ├─ ProjectIndexer (INT4 GPU embedder resident, warm)
                          └─ DualViewRetriever (recall / smart_search / explain)
```

### Tasks (đồng bộ DAEMON-DESIGN.md)

1. `mmem/client.py` — HTTP client + `ensure()` (start-on-demand, locator, `/health` service verify, retry/backoff, unlink locator stale)
2. `mmem/server.py` — ThreadingHTTPServer, handlers, IndexQueue + worker (debounce/count + dedupe/project + flush shutdown&idle + startup reconcile count-based), 2-lock (LOCK_APPEND/LOCK_INDEX), single-instance (bind-first), idle timer (default 0), `--detach`
3. Fix `DenseStore._write_vectors` atomic (tmp + rename) — trước hoặc cùng task 2
4. CLI: `mmem server start|stop|status` + route `observe/recall/sessions/index/explain` → client (+`--in-process` fallback)
5. MCP server → thin client (giữ tool surface)
6. Hook bridge → `POST /observe` (bỏ ghi thẳng store) — mở FREEZE
7. `POST /index/rebuild` 1 lần + verify done-when + tests (server, concurrency, batch, reconcile, fallback)

### Done when

- Hook event → daemon → trace + incremental index, `memory_recall` tìm được unit **ngay
  trong session** (không cần rebuild thủ công)
- 1 process duy nhất giữ model (RAM ~1.3GB, INT4) — không cold load lặp lại
- MCP auto-start không còn phụ thuộc registry Reasonix (daemon start-on-demand)

---

## Phase 5B — Agent-in-the-loop memory curation (invalidate/prune)

**Động lực (bằng chứng probe 2026-08-13):** query MCP "trạng thái mới nhất project mmem
hiện tại" → hit #1 là **meta-observation tự tham chiếu** (observation về việc gọi tool
search), fact thật (BOMEROI, daemon live 387/387) không vào top 5; milestone cũ (`fae0df3`)
át 2 commit mới (`b22e9b3`, `4b2af77`) vì ranking không ưu tiên recency. Heuristic chống
rác (boost recency, filter meta bằng rule) giòn và tốn công duy trì → thay bằng **agent
là người chấm node**: agent đọc kết quả recall → nhìn rác rõ nhất → gọi `memory_invalidate`
→ node inactive, hết pollute. Phản hồi tường minh (tool call), soft flag (hồi được),
reason bắt buộc + audit. Hybrid: 1 filter deterministic chặn meta-observation (feedback
reactive — chặn trước khi pollute), agent lo phần còn lại.

**Thiết kế chi tiết:** `docs/DAEMON-DESIGN.md` §9.

**Đã chốt (2026-08-13):** (1) lưu status = sidecar SQLite `unit_status` (JSONL giữ nguyên);
(2) index = v1 mask query-time trước, **sửa reconcile expected=active-count ngay**, v2 gỡ
hẳn index chỉ sau dogfood + đo `invalid_ratio`; (3) meta-filter = hẹp, chỉ envelope tool
`memory_*`/`zeromem_explain`; (4) superseded ở recall = resolve chain `superseded_by` →
bản live cuối + marker `(superseded: <id>)`, `invalid` luôn ẩn hẳn.

### Tasks

1. Sidecar `unit_status` + merge vào `TraceStore.load_units` — JSONL giữ nguyên, backward-compatible
2. **Sửa reconcile**: expected count = số unit active (server.py:174) — không re-embed node inactive
3. `POST /save` thêm `supersedes` + `POST /invalidate` + `POST /reactivate` (daemon, LOCK_APPEND, reason required, idempotent)
4. MCP tools `memory_save(supersedes?)` / `memory_invalidate` / `memory_reactivate` + CLI `mmem invalidate|reactivate`
5. Recall/smart_search: filter `status != active` trong retriever trước fusion (v1 mask) + `include_invalid` / `include_meta`
6. Superseded chain resolution (depth cap 10 + cycle detect; invalid thắng) + marker
7. Filter deterministic meta-observation: chỉ envelope tool `memory_*`/`zeromem_explain`
8. `/stats` + `zeromem_explain`: active/invalid/superseded count + `invalid_ratio`
9. Tests: invalidate → hết recall; reactivate → hồi; supersedes chain A→B→C; cycle; invalid-thắng; concurrent; JSONL cũ không regression; reconcile không re-embed
10. (sau dogfood, optional) v2: gỡ hẳn khỏi dense/entity/graph

### Done when

- Recall không trả node invalid (kể cả query đích danh observation_id); node superseded → resolve chain + marker khi query chỉ match node cũ
- Query chung "trạng thái mới nhất" không bị meta-observation chiếm top
- Reconcile chạy xong KHÔNG re-embed node inactive (dense count = active count)
- `zeromem_explain` + `/stats` expose active/invalid/superseded + `invalid_ratio`; audit đầy đủ (ai/khi nào/lý do)
- JSONL cũ load + recall y hệt trước đây — không regression

---

## Phase 5 — Cursor hooks (auto-ingest; dogfooding enabler)

> **Reasonix edition (freeze 2026-08-13 — chờ Phase 5A daemon):** kế hoạch + trạng thái
> chi tiết tại `docs/REASONIX-AUTO-INGEST.md`. Đã xong: bridge 13 events
> (`.reasonix/hooks/mmem-reasonix.py`), settings wiring (commit `0e8ac20`), inspect mode,
> session-id mapping, trust, config pin INT4+GPU (`a2ccef3`); đã xóa hooks agentmemory.
> **Hook bridge đang bị FREEZE** — mọi việc tiếp theo dồn vào Phase 5A (singleton daemon):
> bridge sẽ đổi thành HTTP client gọi daemon (bỏ ghi thẳng store).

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

- [x] Fix `dense_seed_in_retrieval()` for `auto`: return `True` when a real embedder resolves (design flaw #6)
- [x] Default model → `BAAI/bge-m3`; `intfloat/multilingual-e5-small` documented as light alternative; keep `MMEM_EMBED_MODEL` override
- [x] OpenVINO INT8 export path — rewritten backend (openvino + nncf direct): persistent INT8 IR cache (`.cache/ov`, `MMEM_OV_CACHE`), CLS pooling per model config, length-aware batching. Load ~25s (was ~7 min fp32), single embed 24ms, fidelity vs fp32 cos 0.999+, rebuild 253s @8192 (was 20+ min). `MMEM_USE_OPENVINO=1` / `MMEM_EMBED_BACKEND=openvino`
- [x] **Canary gate:** `brainstorm architecture decisions one by one` (Vietnamese ground truth) flips miss → hit — **hit@4 with BGE-M3** (was miss on hash)

### 7.2 Eq. 8 — dense entity alignment

- [x] Replace lexical `_entity_matches` (`graph_view.py`) with dense cosine similarity between query entity mentions and graph entity representations (`EntityVectorStore.align_mentions`, argmax cosine per mention)
- [x] Keep lexical fallback when dense is unavailable (hash backend)

### 7.3 Eq. 9 — sentence-level propagation

- [x] Sentence-level scoring `sim(q, z)` for each sentence `z` in candidate contexts (dense query–context cosine)
- [x] Build the PageRank reset from entity-context weights × sentence similarity (replace the direct entity-context reset)

### 7.4 Eq. 15 — Filter + Rank calibration

- [x] Two-stage: `Filter` (structural/score gate) then `Rank` (deterministic re-rank by combined evidence)
- [x] Preserve provenance + zero-LLM constraint
- [x] Re-tune magic numbers (γ, ρ, weights, floors) behind a config layer (design flaw #7 — `RetrievalConfig`, `MMEM_*` env knobs)
- [x] **Dropped the metadata-weight boost** (`calibrate_scores` ×2.0 on curated `memory_save` units): not in the paper — Eq. 15 ranks by query-profile compatibility only, metadata is provenance. The boost let weight-2.0 handoff units hijack top-5 as the corpus grew (canary 100.0 → 92.9 on every backend); removing it restored 100.0/0.845 (OV) and lifted the hash baseline to 100.0/0.895. Restore with `MMEM_EVIDENCE_WEIGHT=1`

### 7.5 NER

- [x] **Decision (session 3, revised): hybrid is the default** — spaCy multilingual `xx_ent_wiki_sm` ∪ regex patterns (`MMEM_NER=hybrid`), with `regex` as the deterministic escape hatch and `spacy` as model-only. Measured on the dogfood corpus: hybrid adds 32 → 122 Vietnamese entities and lifts mrr 0.821 → 0.881 (hash backend) with zero recall regressions; on BGE-M3 it is neutral (100.0/0.812 vs 100.0/0.815, canary still hit@5). The earlier regex-only decision is superseded by this data.
- [ ] Measure NER quality on the dogfood corpus *(deferred to Phase 8 loop)*

### 7.6 Extension decision (paper vs pragmatic)

- [x] **Decision (session 3): keep all three behind config knobs** — 3rd fusion term (`combined_seed`), `apply_bm25_floor` (identifier queries), `apply_lexical_tiebreak` (deterministic tiebreak). Documented deltas vs paper-exact; drop only if paper-exactness is ever required.
- [x] Default lean: keep behind config knobs, evaluate on canaries, drop only if paper-exactness is required

### Done when

- [x] Eq. 8–9 + Eq. 15 implemented and unit-tested (58 → 60 tests; hash-backend path unchanged)
- [x] Both known eval misses (BM25 memory recall; brainstorm) resolved or explicitly justified — BM25 query hit@3 (corpus grew a `memory_recall` curated fact + relevance judge); brainstorm hit@4 with BGE-M3
- [x] Baseline regenerated; recall/mrr on the dogfood corpus ≥ current, no canary regressions — hash baseline 92.9/0.81 (14 queries, committed); BGE-M3 run 100.0/0.815, 14/14 hit, zero regressions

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

## Phase 9 — Packaging & distribution

**Goal:** mmem installable từ wheel/sdist (`pip install mmem`), version nhất quán, CI verify trên
Windows + Linux — không chỉ chạy dưới dạng editable checkout của repo này.

**Hiện trạng (2026-08-13):** `pyproject.toml` đã có (src layout, console script `mmem`, extras
`dev`/`full`/`openvino`, `requires-python >= 3.11`); nhưng version hardcode 2 nơi
(`pyproject.toml` + `src/mmem/__init__.py` — dễ drift), chưa build wheel/sdist trong CI, README chỉ
hướng dẫn `pip install -e`, chưa có release process; daemon spawn (pythonw.exe + CREATE_NO_WINDOW)
mới chỉ được verify trên editable install.

### Tasks

1. **Single version source** — version đọc từ 1 nơi (dynamic trong pyproject từ `src/mmem/__init__.py`,
   hoặc `importlib.metadata` ở runtime); xóa hardcode trùng; `mmem --version` khớp package version
2. **Build artifacts** — `python -m build` → wheel + sdist; thêm `build`/`twine` vào extra `dev`
3. **CI packaging job** — build wheel, cài vào venv **sạch (không editable)**, chạy full test suite trên
   wheel; matrix Windows + Linux + Python 3.11/3.13
4. **Daemon spawn từ wheel** — verify `ensure()` spawn detached (pythonw.exe, CREATE_NO_WINDOW,
   daemon.log, locator) hoạt động khi cài từ wheel chứ không chỉ editable
5. **Publish** — workflow release: tag `v*` → build → publish lên PyPI (hoặc index nội bộ); gated bằng
   tay (workflow_dispatch) — không tự động publish khi push
6. **README install guide** — `pip install "mmem[full]"` / `"mmem[openvino]"`; hướng dẫn MCP config khi
   cài từ PyPI (entry point `mmem` thay vì đường dẫn `.venv/Scripts/python.exe`); migration guide
   agentmemory (liên kết Phase 6.1)
7. **(Stretch) Standalone binary** — PyInstaller bundle (daemon + MCP server trong 1 exe) cho máy không
   có Python; chỉ làm khi có nhu cầu thật

### Done when

- `pip install mmem` từ PyPI (hoặc index nội bộ) vào venv sạch → `mmem server start` + MCP stdio chạy
  được, toàn bộ test suite pass trên wheel
- Version 1 nguồn duy nhất; `mmem --version` khớp `pyproject`
- CI: job packaging chạy xanh trên Windows + Linux; workflow publish chạy được trên tag

---

## Milestone checklist

| Milestone | Phase | Verification |
|-----------|-------|--------------|
| M0–M4 | 0–4 | ✅ done |
| M5: Auto ingest | 5 | hooks populate traces from mmem's own dev sessions |
| M6: agentmemory replaced | 6 | tool parity + README migration guide |
| M7: Paper-aligned retrieval | 7 | ✅ done — Eq. 8–9/15 implemented; `brainstorm` canary flipped miss→hit@4 (BGE-M3); dogfood eval 100.0/0.815 ≥ hash baseline 92.9/0.81 |
| M8: Dogfood loop live | 8 | weekly eval cadence; canaries tracked; baseline regenerated on real corpus |
| M9: Packaged | 9 | wheel/sdist trên PyPI; full test suite pass khi cài từ wheel trên Windows + Linux; version 1 nguồn |

---

## Next action

**Phase 5A (daemon singleton) + Phase 5B (agent-in-the-loop curation) đã live** (73→95 tests); hook
bridge Reasonix đã mở freeze qua daemon. Ưu tiên tiếp theo:
1. **Phase 5** — Cursor hooks / `mmem session start|end` + dogfood wiring để vòng lặp Phase 8 bắt đầu;
   kèm dogfood hướng dẫn curation mới (skill `curate-on-recall`).
2. **Phase 9 (song song)** — packaging: single version source + CI wheel build trước, publish sau khi
   có nhu cầu cài ngoài repo.
3. **Phase 8 loop** — eval định kỳ trên dogfood corpus (canary đã flip với BGE-M3: 100.0 recall / 0.815 mrr).
