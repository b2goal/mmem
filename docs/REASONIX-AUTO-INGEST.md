# Reasonix Auto-Ingest Plan (mmem Phase 5 — Reasonix edition)

**Goal:** mọi session Reasonix (dev dogfood, bắt đầu từ repo mmem) tự động đi vào
`.mmem-data` — zero manual `memory_observe`. Thay thế hooks agentmemory (đã xóa,
backup tại `~/.reasonix/settings.json.agentmemory-bak-20260813`).

---

## 1. Trạng thái hiện tại (đã verify)

| Thành phần | Trạng thái | Bằng chứng |
|---|---|---|
| Bridge `.reasonix/hooks/mmem-reasonix.py` | ✅ xong | 13/13 events rc=0; 11 ingest + 2 inspect-only |
| Settings `.reasonix/settings.json` (13 events) | ✅ xong | commit `0e8ac20` |
| Session-id mapping (transcript filename) | ✅ xong | `20260813-073123...` → mmem session id |
| Inspect mode `MMEM_HOOK_INSPECT=1` | ✅ xong | raw payload → `.temp/reasonix-hook-inspect.jsonl` |
| Trust `D:\source\mmem` | ✅ xong | `~/.reasonix/trust.json` |
| Hooks agentmemory (global) | ❌ đã xóa | backup `.agentmemory-bak-20260813` |

**Field map đã nắm (13 events):** `cwd, toolName, toolArgs, toolResult, prompt,
lastAssistantText, message, trigger, reasoning, turn` — KHÔNG có session_id trong
payload (lấy từ transcript filename).

## 2. Kiến trúc

```
Reasonix agent loop
  ├─ SessionStart/UserPromptSubmit/PostToolUse(+/Failure)/PermissionRequest/
  │  Stop(+/Failure)/PostLLMCall/SubagentStop/Notification/PreCompact/SessionEnd
  │     └─ .reasonix/settings.json ──► .reasonix/hooks/mmem-reasonix.py (stdin JSON)
  │            ├─ MMEM_HOOK_INSPECT=1 → .temp/reasonix-hook-inspect.jsonl (raw payload)
  │            └─ observe() → TraceStore(.mmem-data/projects/<project>/traces/<sid>.jsonl)
  └─ transcript: %APPDATA%\reasonix\projects\<slug>\sessions\<ts>.jsonl (nguồn batch import)
```

Nguyên tắc giữ nguyên từ Zero-Mem:
- **Zero LLM trong memory path** (bridge chỉ parse + append, không gọi LLM).
- **Trace thô là source of record**; index (graph/hierarchy/dense) build riêng.
- Bridge không gọi MCP/tool → không tự kích hoạt lại; exit 0 luôn → không chặn agent loop.

## 3. Live ingestion (đã làm — còn 1 bước kích hoạt)

- [x] Wire 13 events → bridge
- [x] Handler: user_prompt / observation(tool, failed flag) / assistant_response(subagent flag) / markers
- [ ] **Restart Reasonix** (hooks load 1 lần lúc boot — `boot.go:383`) → `/hooks` thấy 13 (bản cài hiện tại fire 10: thiếu PostToolUseFailure/PermissionRequest/StopFailure)
- [ ] Kiểm chứng: `/hooks` + spawn subagent + `mmem recall "subagent"`

## 4. Historical batch import (CHƯA làm — việc chính còn lại)

Lý do: hooks chỉ bắt hoạt động **mới**; data session cũ (trước khi wire hooks) cần import 1 lần.

### 4.1 Nguồn
```
%APPDATA%\reasonix\projects\<slug>\sessions\*.jsonl        # transcript chính
%APPDATA%\reasonix\projects\<slug>\sessions\subagents\sa_*.jsonl  # transcript subagent
~\.reasonix\sessions\*.jsonl                               # desktop (legacy)
```
Định dạng transcript: JSONL, entry có `role` (system/user/assistant) + tool events
(`tool_use`/`tool_result`…) — cần đọc mẫu để map chính xác.

### 4.2 Command đề xuất
```
mmem import-reasonix [--dir <transcript-dir>] [--project <slug>] [--since <iso>] [--dry-run]
```
- `--dir` mặc định: quét `%APPDATA%\reasonix\projects\*\sessions` (mỗi slug → 1 project mmem)
- `--since`: chỉ import sau mốc thời gian (tránh trùng với hook ingest)
- Map entry: user/assistant role → `user_prompt`/`assistant_response`; tool_use + tool_result → `observation`
- Session id = transcript filename (giữ convention 1:1)

### 4.3 Idempotency (tránh import lại)
- Manifest `projects/<slug>/imported_sessions.json`: {filename, mtime, hash, imported_at}
- Skip nếu (filename, mtime, size) đã có — hooks + batch không đè nhau
- `--dry-run` in số units sẽ thêm trước khi ghi

### 4.4 Index sau import
- observe() append-only (fast) → index update qua `MMEM_AUTO_INDEX` (incremental, đã có)
- Nếu import > N units: chạy `mmem index rebuild` 1 lần cuối thay vì incremental từng unit

## 5. Index & retrieval (giữ nguyên)

- Dense: OpenVINO INT4 default + GPU default (đã đổi, commit `192157a`/`5a9ff4d`)
- Dual-view (BM25 + graph + hierarchy) — không đổi
- RAM: ~1.3GB steady (INT4) — đã đo

## 6. Verification (done-when)

- [ ] `mmem sessions` liệt kê session Reasonix thật (không phải test)
- [ ] `mmem recall "câu hỏi trong session cũ"` trả đúng evidence từ Reasonix hook
- [ ] Batch import chạy 2 lần → unit count không tăng (idempotent)
- [ ] Hook latency < 500ms (PostToolUse timeout 10s dư sức)

## 7. Rollout checklist

1. Restart Reasonix (load settings mới + project hooks mmem)
2. `/hooks` — xác nhận 13 (10) events mmem, 0 agentmemory
3. Spawn 1 subagent → verify capture (`MMEM_HOOK_INSPECT=1` xem payload thật)
4. Chạy `mmem import-reasonix --dry-run` trên transcript cũ → review → import thật
5. `mmem index rebuild` project → recall test
6. Nếu OK 1 tuần: gỡ hẳn agentmemory khỏi `config.toml`/MCP (fallback hiện tại)
