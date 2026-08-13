# mmem Daemon Server — Kế hoạch & Thiết kế (Phase 5A)

**Trạng thái:** Draft 2026-08-13 · Ưu tiên #1 · Hook bridge Reasonix đang FREEZE, chờ daemon.

---

## 1. Goals & Non-goals

**Goals**
- **Singleton daemon** = process duy nhất giữ toàn bộ memory pipeline: model **INT4-GPU warm**,
  `MemoryService` (single input function), `ProjectIndexer`, `TraceStore`, `DualViewRetriever`.
- Mọi đường ghi/đọc (hooks, MCP, CLI) đi qua daemon → **single input**: mỗi `observe` →
  incremental index ngay (~100–300ms, model warm) → hết index stale, hết cold-load 10–15s.
- Config thống nhất 1 nơi (INT4 + GPU + absolute cache) → hết drift giữa các path.
- MCP auto-start không còn phụ thuộc registry Reasonix (daemon **start-on-demand**).

**Non-goals (v1)**
- Không phải HTTP API public cho agent khác (chỉ localhost IPC nội bộ).
- Không auth phức tạp (token đơn giản + bind 127.0.0.1).
- Không multi-node / không clustering.
- Không thay đổi format store (SQLite + JSONL giữ nguyên — migrate 0).

## 2. Process model & lifecycle

```
hook event / CLI / MCP tool
        │  mmem.client.ensure()  → GET /health
        ▼
daemon chưa chạy?  ──► spawn detached: .venv\python -m mmem.server --detach
        │              (CREATE_NEW_PROCESS_GROUP, stdout/stderr → .mmem-data/daemon.log)
        ▼
ready (poll /health ≤ 30s) ──► request → response
```

| Việc | Cơ chế |
|---|---|
| Single instance | Bind TCP `127.0.0.1:<port>` — fail ⇒ đã có instance ⇒ client dùng luôn |
| Locator | `.mmem-data/daemon.json`: `{port, token, pid, started_at, version}` (localhost-only) |
| Port | `MMEM_DAEMON_PORT` (default **3122**); xung đột → thử port+1 …+5 rồi báo lỗi rõ |
| Token | `secrets.token_urlsafe(32)`, sinh lần đầu, lưu locator; header `Authorization: Bearer` |
| Start | `mmem server start` (foreground) / `--detach` (daemon) / **start-on-demand** qua `ensure()` |
| Stop | `mmem server stop` → `POST /shutdown` (token); SIGTERM fallback |
| Idle | `MMEM_DAEMON_IDLE_MINUTES` (default **0 = không tự shutdown** trên máy dev — warm quan trọng hơn 1.3GB); nếu bật: **drain queue (`queue.join()`) TRƯỚC khi thoát** (cả idle lẫn `/shutdown`) |
| Crash | `ensure()` respawn khi `/health` fail / không phải `service=="mmem-daemon"`; **unlink locator stale** trước khi spawn mới; GPU abort (0xC0000409, không catch được) ⇒ daemon chết ⇒ respawn ở request kế (workaround CPU cho batch dài) |
| ensure() | retry + **exponential backoff**, verify `/health` (service + version) trước khi reuse; chỉ spawn `--detach` sau khi chắc chắn không có instance sống |

## 3. HTTP API (stdlib `http.server.ThreadingHTTPServer` — zero dep)

Base `http://127.0.0.1:<port>/`, JSON body, header `Authorization: Bearer <token>`.

| Endpoint | Body / params | Trả về | Ghi chú |
|---|---|---|---|
| `GET /health` | — | `{service: "mmem-daemon", version, status, projects, units, uptime_ms}` | không cần token; **client verify `service=="mmem-daemon"`** trước khi tin (tránh gửi token cho app khác chiếm port) |
| `POST /observe` | `{content, session_id, project, hook_type, source_type, metadata}` | `{observation_id}` | **write duy nhất** → append durable (~ms) + enqueue index; ACK ngay không chờ index |
| `POST /save` | `{content, session_id, project, memory_type, concepts, files}` | `{observation_id}` | curated fact → như observe (source_type=curated) |
| `GET /recall` | `query, limit, project, format` | hits (giống CLI) | BM25 luôn tươi; dense có thể lệch ≤ batch window |
| `GET /sessions` | `project` | danh sách session | |
| `GET /explain` | `query, project` | explanation | |
| `GET /stats` | — | index health: dense/graph/hierarchy mtime, units, backend, **queue_depth, pending_units, last_index_run** | chẩn đoán index stale + backlog |
| `POST /index/rebuild` | `{project}` | `{units, entities, dense}` | admin; chạy trong lock |
| `POST /shutdown` | — | `{ok}` | graceful |

**Giới hạn an toàn:** content/toolResult cap (vd 64KB) → 413; body ≤ 1MB; invalid JSON → 400;
mọi handler bọc try/except → 500 kèm lỗi ngắn (không leak traceback chi tiết ra client).

## 4. Concurrency, Queue & Batch Index (điểm mấu chốt)

### 4.1 Hai giai đoạn tách bạch (write nhanh / index nền)

```
POST /observe
   │  (1) append trace vào store  — SQLite BEGIN IMMEDIATE + JSONL  (~1-5ms, DURABLE)
   │  (2) enqueue job {project} vào IndexQueue                       (~µs)
   ▼  ACK ngay {observation_id}   ← latency ~ms, không chờ index
IndexQueue ──► worker thread (daemon, model warm)
   │  drain (debounce/time hoặc count) → 1 lần indexer.update(project)
   ▼
   graph/hierarchy + dense embed CHỈ units mới (append vào vectors cũ)
```

- **Durability:** trace append nằm TRONG request (durable trước khi ACK) — queue chỉ chứa
  *việc index*, không chứa data. Daemon crash giữa chừng ⇒ trace còn, index thiếu ⇒
  **reconcile lúc startup** (traces mtime > index mtime ⇒ chạy `update()`; gap lớn ⇒ `rebuild()`).
- **Latency `/observe`:** ~ms (append + enqueue) — hook/CLI/MCP không bao giờ chờ index.
- **Batch trigger** (kết hợp, chạy cái tới trước):
  - `MMEM_INDEX_BATCH_SECONDS` (default **5**): worker chờ tối đa 5s gom thêm units rồi chạy
  - `MMEM_INDEX_BATCH_SIZE` (default **20**): đủ 20 units pending thì chạy ngay
  - **Dedupe theo project**: worker drain toàn bộ queue rồi chạy **1 `update()`/project** (không chạy 1 lần/job)
  - Flush bắt buộc khi `/shutdown` **và idle timer** (drain queue trước khi thoát)
- **Backpressure:** queue bounded (default 10k jobs); đầy ⇒ vẫn append trace (không mất data),
  log warning "index lag". `/stats` expose `queue_depth`, `pending_units`, `last_index_run`;
  **cảnh báo lag khi `queue_depth > 100`** (log + surface qua CLI).
- **Consistency khi recall:** BM25 tự build on-the-fly từ store (luôn tươi); dense/graph có thể
  lệch ≤ batch window (~5s) — chấp nhận cho dogfood; document trong docstring recall.

### 4.2 Locking (2-lock model — không giữ lock trong lúc index)

- **`LOCK_APPEND`**: append trace vào SQLite/JSONL + enqueue job (~ms). Observe path **chỉ** giữ lock này → không bao giờ chờ index.
- **`LOCK_INDEX`**: worker `indexer.update()` + recall/explain đọc dense/graph/BM25 cache. Worker tính embedding **không giữ LOCK_APPEND**; chỉ đụng LOCK_INDEX khi ghi/đọc index (không có "pointer swap" — indexer ghi xuống SQLite + .npy, không có object index trong memory).
- Recall có thể chờ ≤ ~300ms nếu trùng lúc update đang chạy — chấp nhận (dogfood scale).
- Cross-process: SQLite `BEGIN IMMEDIATE` giữ nguyên (CLI `--in-process` fallback vẫn an toàn).

### 4.3 Atomic write + count-based reconcile (từ review 1B)

- **Fix `DenseStore._write_vectors`**: ghi `.npy` qua file tạm rồi rename atomic (hiện tại `np.save` ghi thẳng → crash giữa chừng hỏng .npy). Fix 1 lần ở code chung, mọi path hưởng lợi.
- **Reconcile KHÔNG dùng mtime** (NTFS buffering không tin cậy): so `sessions.observation_count` (SQLite) vs `len(dense_unit_ids)` — thiếu bao nhiêu thì `update()` embed bấy nhiêu. Áp dụng ở startup reconcile lẫn `/stats`.

## 5. Clients

| Client | Thay đổi | Fallback |
|---|---|---|
| **Hook bridge** (`mmem-reasonix.py`) | `observe()` trực tiếp → `mmem.client.observe()` (ensure → POST /observe); vẫn `MMEM_HOOK_INSPECT=1` trước khi forward | Daemon không lên → **skip** (exit 0, log) — KHÔNG ghi thẳng store (giữ single input) |
| **MCP server** | `MemoryService` trực tiếp → thin client gọi daemon; tool surface `memory_*`/`zeromem_explain` giữ nguyên; MCP init → `ensure()` | Daemon fail → tool trả lỗi rõ + hint `mmem server start` |
| **CLI** | `observe/recall/sessions/index/explain` mặc định → daemon; thêm `server start/stop/status`; `--in-process` (hoặc `MMEM_DAEMON_OFF=1`) ép chạy local (test/CI) | daemon down + không có cờ → tự `ensure()`; `--in-process` thì không gọi daemon |

**Lợi ích MCP:** process MCP trở nên nhẹ (không load model) → startup nhanh, RAM thấp;
không còn phụ thuộc plugin registry Reasonix.

## 6. Config (pin — khớp MCP đã thiết lập)

Daemon là nơi duy nhất đọc config runtime; clients chỉ gửi request:
- `MMEM_DATA_DIR`, `MMEM_EMBED_BACKEND=openvino`, `MMEM_OV_DEVICE=GPU`, `MMEM_OV_INT4=1`,
  `MMEM_OV_CACHE` (absolute) — **giống hệt** env MCP plugin đã set (không lệch).
- Mới: `MMEM_DAEMON_PORT`, `MMEM_DAEMON_TOKEN`, `MMEM_DAEMON_IDLE_MINUTES`, `MMEM_DAEMON_LOG`,
  `MMEM_INDEX_BATCH_SECONDS` (default 5), `MMEM_INDEX_BATCH_SIZE` (default 20), `MMEM_INDEX_QUEUE_MAX` (default 10_000).
- Locator `.mmem-data/daemon.json` là nguồn sự thật cho client (port + token).

## 7. Migration & verification

- Format store **không đổi** → data cũ (273 units) dùng ngay; không migrate.
- 1 lần: daemon start → `POST /index/rebuild` (index đang stale 10:23) → dense/graph/hierarchy
  gom đủ units.
- **Done-when:**
  - Hook event → `POST /observe` → **ACK < 10ms** (không chờ index) → `mmem recall` tìm thấy unit
    trong ≤ batch window (~5s) mà **không rebuild thủ công**
  - Đúng 1 process giữ model (RAM ~1.3GB INT4) — kiểm tra bằng `tasklist` + `/stats`
  - `/stats.queue_depth` = 0 sau khi worker drain; daemon crash giữa chừng → reconcile lúc
    startup (không mất trace, không cần rebuild tay)
  - MCP tools hoạt động với daemon down → start-on-demand tự kéo daemon lên
  - Tests: `test_server.py` (urllib, không cần httpx), concurrency test (2 thread observe đồng thời),
    batch test (N observe → 1 lần `indexer.update`), fallback test (`--in-process`)

## 8. Tasks (thứ tự triển khai)

1. `mmem/client.py` — HTTP client + `ensure()` (start-on-demand, locator, health poll, respawn)
2. `mmem/server.py` — ThreadingHTTPServer, handlers, **IndexQueue + worker thread (debounce/count + dedupe/project + flush shutdown&idle + startup reconcile count-based)**, **2-lock (LOCK_APPEND/LOCK_INDEX)**, single-instance (bind-first), idle timer (default 0), `--detach`
3. **Fix `DenseStore._write_vectors` atomic (tmp + rename)** — trước hoặc cùng task 2
4. CLI: `mmem server start|stop|status` + route `observe/recall/sessions/index/explain` → client (+`--in-process`)
5. MCP server → thin client (giữ tool surface)
6. Hook bridge → `POST /observe` (bỏ ghi thẳng store) — mở FREEZE
7. `POST /index/rebuild` 1 lần + verify done-when + tests (server, concurrency, batch, reconcile, fallback)

**Không làm trong v1:** HTTP cho client khác, Unix socket (Windows), TLS, multi-project gateway.

---

## 9. Agent feedback loop — memory curation (Phase 5B)

**Trạng thái:** Design review 2026-08-13 (chưa code). Quyết định scope: viết design trước, review rồi mới implement.

### 9.1 Động lực (bằng chứng thực tế 2026-08-13)

Probe dùng MCP `memory_smart_search` query "trạng thái mới nhất project mmem hiện tại" trên store thật:
- **Hit #1 là chính observation *về việc gọi tool tìm kiếm*** (meta-observation tự tham chiếu) — không phải nội dung thật.
- Fact thật ("Trạng thái mới nhất... BOMEROI... daemon Phase 5A live, index 387/387") **không vào top 5**.
- Milestone cũ (HEAD `fae0df3`) át 2 commit mới hơn (`b22e9b3` turn dedup, `4b2af77` pythonw) vì **ranking không ưu tiên recency**; phải query đích danh mới ra.

Kết luận: heuristic chống rác (boost recency, lọc meta bằng rule) giòn, phải duy trì và dễ sai chỗ này đúng chỗ kia. Thay bằng **agent là người chấm node**: agent đang đọc kết quả recall → nhìn rác rõ nhất → gọi feedback tool → node bị inactive → không còn pollute. Đây là vòng phản hồi tự nhiên, không cần bộ luật.

### 9.2 Nguyên tắc

- **Soft flag, không hard delete** — mọi node giữ nguyên trong store (JSONL append-only), chỉ thay đổi trạng thái. Hồi được.
- **Feedback là tool call tường minh** — recall/smart_search KHÔNG mutation implicit (tránh side-effect khó debug); agent chủ động gọi `memory_invalidate` sau khi đọc kết quả.
- **Agent chấm theo ngữ cảnh, không theo rule:** rác chắc chắn → `invalid`; bị thay thế → `superseded` + `superseded_by` (giữ trace lịch sử).
- **Hybrid với 1 filter deterministic:** class rác phổ biến nhất (meta-observation — observation về việc gọi tool search/recall) vẫn chặn bằng rule nhỏ ngay ở recall, vì feedback **reactive** — rác đã pollute ranking 1 lần trước khi agent kịp invalidate. Agent feedback lo phần còn lại.

### 9.3 Schema (`TraceUnit` — src/mmem/models.py, backward-compatible)

Thêm field, default giữ nguyên hành vi cũ (JSONL thiếu field → load như cũ):

| Field | Type | Default | Ý nghĩa |
|---|---|---|---|
| `status` | `"active"\|"superseded"\|"invalid"` | `"active"` | trạng thái node |
| `superseded_by` | `str \| None` | `None` | observation_id thay thế (khi status=superseded) |
| `invalidated_at` | `str \| None` | `None` | ISO timestamp |
| `invalidated_reason` | `str \| None` | `None` | **bắt buộc khi invalidate** (audit) |
| `invalidated_by` | `str \| None` | `None` | session_id của agent chấm |

**Lưu trữ:** sidecar SQLite `unit_status(observation_id PK, status, superseded_by, invalidated_at, reason, invalidated_by)` — **KHÔNG rewrite JSONL** (JSONL giữ nguyên là source of truth; reconcile count-based không vỡ). Load path merge status vào `TraceUnit`; dense/entity rebuild phải đọc sidecar.

### 9.4 Write path (giống hạ tầng observe — thêm vào daemon)

| Endpoint | Body | Ghi chú |
|---|---|---|
| `POST /invalidate` | `{observation_id, reason, superseded_by?}` | ghi sidecar dưới `LOCK_APPEND`/`BEGIN IMMEDIATE`; reason required; `invalidated_by` = session hiện tại |
| `POST /reactivate` | `{observation_id}` | xóa/đổi status về active — hồi node bị chấm nhầm |

- MCP tools (thin client → daemon): `memory_invalidate(observation_id, reason, superseded_by?)`, `memory_reactivate(observation_id)`.
- CLI: `mmem invalidate <id> --reason "..." [--superseded-by <id>]`, `mmem reactivate <id>`.
- Audit: mọi thay đổi status ghi vào sidecar (ai/khi nào/lý do) — nền cho `memory_audit` (Phase 6.1).

### 9.5 Read path (recall / smart_search)

- Mặc định **lọc `status != "active"`** sau scoring.
- **v1 (query-time mask):** dense/BM25 vẫn tính, lọc id invalid khỏi kết quả cuối; entity/graph vẫn chứa node (vô hại ở dogfood scale). Rẻ, đủ dùng.
- **v2 (coordinated removal, tùy chọn sau dogfood):** gỡ hẳn vector khỏi `dense_unit_ids.json`/`.npy` + entity vectors + graph node (cần rebuild/update incremental + test concurrency).
- `include_invalid=1` cho debug/audit; `zeromem_explain` expose `active`/`invalid` count.

### 9.6 Tasks Phase 5B (thứ tự)

1. Sidecar `unit_status` + merge vào load path (backward-compatible, JSONL giữ nguyên)
2. `POST /invalidate` + `POST /reactivate` (daemon, LOCK_APPEND, reason required)
3. MCP tools `memory_invalidate` / `memory_reactivate` + CLI `mmem invalidate|reactivate`
4. Recall/smart_search filter `status != active` (v1 mask) + `include_invalid`
5. Filter deterministic meta-observation (source_type/hook_type + tool search/recall) ở recall
6. Tests: invalidate → hết recall; reactivate → hồi; superseded chain; concurrent; backward-compat JSONL cũ
7. (sau dogfood, optional) v2: gỡ hẳn dense/entity/graph

### 9.7 Done-when

- Recall không trả node đã invalidate (kể cả query đích danh observation_id)
- Query chung ("trạng thái mới nhất project") không bị meta-observation chiếm top
- `zeromem_explain` expose active/invalid; audit đầy đủ (ai/khi nào/lý do)
- JSONL cũ (không có field status) load + recall y hệt trước đây — không regression
