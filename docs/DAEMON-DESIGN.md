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
| Idle | `MMEM_DAEMON_IDLE_MINUTES` (default 60) — shutdown tự động sau N phút không request |
| Crash | `ensure()` respawn khi `/health` fail; GPU abort (0xC0000409, không catch được) ⇒ daemon chết ⇒ respawn ở request kế (đã biết, workaround CPU cho batch dài) |

## 3. HTTP API (stdlib `http.server.ThreadingHTTPServer` — zero dep)

Base `http://127.0.0.1:<port>/`, JSON body, header `Authorization: Bearer <token>`.

| Endpoint | Body / params | Trả về | Ghi chú |
|---|---|---|---|
| `GET /health` | — | `{status, version, projects, units, uptime_ms}` | không cần token; dùng cho `ensure()` |
| `POST /observe` | `{content, session_id, project, hook_type, source_type, metadata}` | `{observation_id}` | **write duy nhất** → `observe_trace` (lock) |
| `POST /save` | `{content, session_id, project, memory_type, concepts, files}` | `{observation_id}` | curated fact → `observe_trace(source_type=curated)` |
| `GET /recall` | `query, limit, project, format` | hits (giống CLI) | |
| `GET /sessions` | `project` | danh sách session | |
| `GET /explain` | `query, project` | explanation | |
| `GET /stats` | — | index health: dense/graph/hierarchy mtime, units, backend | chẩn đoán index stale |
| `POST /index/rebuild` | `{project}` | `{units, entities, dense}` | admin; chạy trong lock |
| `POST /shutdown` | — | `{ok}` | graceful |

**Giới hạn an toàn:** content/toolResult cap (vd 64KB) → 413; body ≤ 1MB; invalid JSON → 400;
mọi handler bọc try/except → 500 kèm lỗi ngắn (không leak traceback chi tiết ra client).

## 4. Concurrency & state (điểm mấu chốt)

- Daemon tạo **1** `MemoryService` + **1** `ProjectIndexer` + **1** embedder (INT4 GPU, warm từ boot).
- **Một `threading.Lock` toàn cục** cho write path (`observe_trace` + `indexer.update`) — vì
  `indexer.update` đụng state dùng chung (graph, dense append). Scale dogfood (vài chục req/phút) OK.
- Recall/explain dùng chung lock v1 (Bm25Retriever có cache dict — chưa thread-safe); tối ưu
  read-write lock sau nếu cần (ghi rõ trong code).
- `keep_dense_backend=True` giữ nguyên — daemon chỉ có đúng 1 embedder nên không bao giờ flip.
- Cross-process: SQLite `BEGIN IMMEDIATE` (đã có) vẫn bảo vệ nếu CLI `--in-process` fallback
  ghi song song.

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
- Mới: `MMEM_DAEMON_PORT`, `MMEM_DAEMON_TOKEN`, `MMEM_DAEMON_IDLE_MINUTES`, `MMEM_DAEMON_LOG`.
- Locator `.mmem-data/daemon.json` là nguồn sự thật cho client (port + token).

## 7. Migration & verification

- Format store **không đổi** → data cũ (273 units) dùng ngay; không migrate.
- 1 lần: daemon start → `POST /index/rebuild` (index đang stale 10:23) → dense/graph/hierarchy
  gom đủ units.
- **Done-when:**
  - Hook event → `POST /observe` → `mmem recall` tìm thấy unit **ngay** (dense, không rebuild thủ công)
  - Đúng 1 process giữ model (RAM ~1.3GB INT4) — kiểm tra bằng `tasklist` + `/stats`
  - MCP tools hoạt động với daemon down → start-on-demand tự kéo daemon lên
  - Tests: `test_server.py` (urllib, không cần httpx), concurrency test (2 thread observe đồng thời),
    fallback test (`--in-process`)

## 8. Tasks (thứ tự triển khai)

1. `mmem/client.py` — HTTP client + `ensure()` (start-on-demand, locator, health poll, respawn)
2. `mmem/server.py` — ThreadingHTTPServer, handlers, write lock, single-instance, idle timer, `--detach`
3. CLI: `mmem server start|stop|status` + route `observe/recall/sessions/index/explain` → client (+`--in-process`)
4. MCP server → thin client (giữ tool surface)
5. Hook bridge → `POST /observe` (bỏ ghi thẳng store) — mở FREEZE
6. `POST /index/rebuild` 1 lần + verify done-when + tests

**Không làm trong v1:** HTTP cho client khác, Unix socket (Windows), TLS, multi-project gateway.
