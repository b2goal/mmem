# Reasonix Auto-Ingest Plan (mmem Phase 5 — Reasonix edition)

**Goal:** mọi session Reasonix (dev dogfood, bắt đầu từ repo mmem) tự động đi vào
`.mmem-data` — zero manual `memory_observe`. Thay thế hooks agentmemory (đã xóa,
backup tại `~/.reasonix/settings.json.agentmemory-bak-20260813`).

> **Review (2026-08-13): APPROVED WITH MINOR ADJUSTMENTS.** Các điều chỉnh được
> gộp vào mục 3 (live path). Batch import cũ **đã bỏ — chưa cần thiết** (mục 5).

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
| Concurrency an toàn | ✅ có sẵn | `TraceStore.append`: BEGIN IMMEDIATE serialize cross-process |
| Subagent → parent session | ✅ có sẵn | live capture dùng session id = transcript cha |

**Field map (13 events):** `cwd, toolName, toolArgs, toolResult, prompt,
lastAssistantText, message, trigger, reasoning, turn` — KHÔNG có session_id trong
payload (lấy từ transcript filename).

## 2. Kiến trúc

```
Reasonix agent loop
  ├─ 13 hook events (settings.json)
  │     └─ .reasonix/hooks/mmem-reasonix.py (stdin JSON)   ← Normalizer duy nhất
  │            ├─ MMEM_HOOK_INSPECT=1 → .temp/reasonix-hook-inspect.jsonl (raw payload)
  │            └─ observe() → TraceStore(.mmem-data/projects/<project>/traces/<sid>.jsonl)
  └─ transcript: %APPDATA%\reasonix\projects\<slug>\sessions\<ts>.jsonl (chỉ để đọc/lấy session id)
```

Nguyên tắc giữ nguyên từ Zero-Mem:
- **Zero LLM trong memory path** (bridge chỉ parse + append, không gọi LLM).
- **Trace thô là source of record**; index (graph/hierarchy/dense) build riêng.
- Bridge không gọi MCP/tool → không tự kích hoạt lại; exit 0 luôn → không chặn agent loop.
- **Bridge là normalizer duy nhất**: toàn bộ logic map payload → `TraceUnit`
  (hook_type, metadata, truncation) chỉ tồn tại ở 1 chỗ — nếu sau này có importer
  khác (mục 5) phải dùng chung normalizer này để schema TraceUnit không lệch nhau.

## 3. Live ingestion (đã làm — chỉ còn kích hoạt)

- [x] Wire 13 events → bridge
- [x] Handler: user_prompt / observation(tool, failed flag) / assistant_response(subagent flag) / markers
- [x] **Subagent linking**: SubagentStop ghi dưới **session id của parent transcript**
  (bridge bỏ qua `sa_*.jsonl`) → không có orphan trace ở live path
- [x] **Concurrency**: nhiều process cùng append (bridge + MCP server) — `BEGIN IMMEDIATE`
  trong `TraceStore.append` serialize, không duplicate seq (đã verify trong code)
- [ ] **Restart Reasonix** (hooks load 1 lần lúc boot — `boot.go:383`) → `/hooks` thấy 13
  (bản cài hiện tại fire 10: thiếu PostToolUseFailure/PermissionRequest/StopFailure)
- [ ] Kiểm chứng: `/hooks` + spawn subagent + `mmem recall "subagent"`

## 4. Index & retrieval (giữ nguyên)

- Dense: OpenVINO INT4 default + GPU default (commit `192157a`/`5a9ff4d`)
- Dual-view (BM25 + graph + hierarchy); `MMEM_AUTO_INDEX` incremental per observe
- Live hooks là append rời rạc (1 event/lần) → không có spike như batch import
- RAM: ~1.3GB steady (INT4) — đã đo

## 5. Deferred: Historical batch import (CHƯA cần thiết — đã bỏ khỏi scope hiện tại)

Khi cần import transcript cũ (trước khi wire hooks), quay lại phần này. Các điều
kiện bắt buộc ghi nhận từ review:

- Chỉ import transcript có `mtime < thời điểm kích hoạt live hooks`; **skip session
  đang active** (tránh duplicate với live hooks)
- Dùng **chung normalizer** với bridge (mục 2) — không viết parser schema riêng
- `--no-auto-index` khi import; chỉ `mmem index rebuild` 1 lần ở cuối
- Subagent (`sessions/subagents/sa_*.jsonl`): file **không chứa parent session id**
  (đã verify) → cần heuristic gắn vào parent session tương ứng, hoặc import dưới
  session riêng `sa_<id>` kèm metadata chỉ parent

## 6. Verification (done-when)

- [ ] `mmem sessions` liệt kê session Reasonix thật (không phải test)
- [ ] `mmem recall "câu hỏi trong session cũ"` trả đúng evidence từ Reasonix hook
- [ ] Hook latency < 500ms (PostToolUse timeout 10s dư sức)
- [ ] (khi có batch import) import 2 lần → unit count không tăng; test chạy song song
      hook live + import để xác nhận không duplicate (append đã serialized)

## 7. Rollout checklist

1. Restart Reasonix (load settings mới + project hooks mmem)
2. `/hooks` — xác nhận 13 (10) events mmem, 0 agentmemory
3. Spawn 1 subagent → verify capture (`MMEM_HOOK_INSPECT=1` xem payload thật)
4. `mmem index rebuild` project → recall test
5. Nếu OK 1 tuần: gỡ hẳn agentmemory khỏi `config.toml`/MCP (fallback hiện tại)
