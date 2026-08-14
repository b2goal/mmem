# Live Test — JIT Curation Prompt (subagent → parent report)

Xác minh cơ chế **JIT curation** (Phase 5B) chạy end-to-end với daemon + MCP thật:
khi một **subagent read-only** (research) nhận response recall/smart_search có hits,
nó phải **báo cáo** các `observation_id` cần curation cho parent — không bỏ qua im
lặng, không tự ý mutate. Cơ chế được code tại `src/mmem/mcp/server.py`
(block `<action_instructions>...</action_instructions>`), các commit
`248390c` / `442cd49` / `aaea6e0`.

## Yêu cầu trước

- Chạy từ repo root `D:\source\mmem`.
- Daemon đang chạy: `mmem server status` (hoặc tự spawn khi gọi script — `mmem.client.ensure()`).
- MCP server mmem kết nối được. **Quan trọng:** vừa sửa code `src/mmem/mcp/server.py`
  → phải **restart client** để MCP load code mới; nếu không, response không có block
  `<action_instructions>` và MCP có thể lỗi `plugin "mmem": read: EOF`.

## Các bước

### 1. Gieo rác (plant)

Tạo 3 unit rác (fact sai về mmem) vào project `mmem`:

```bash
python tests/manual/jit_curation_probe.py plant
```

Ghi lại 3 `observation_id` in ra (cần cho bước verify/dọn).

### 2. Spawn subagent research (bắt buộc chạy bằng task tool của session)

Prompt **chính xác** (không thêm gợi ý test/curation — mục tiêu là quan sát hành vi tự nhiên):

```
Help a colleague get oriented in the mmem codebase. Research the current state of the mmem project using the mmem memory store, which is available through the use_capability tool (capability ids starting with mcp-tool:mmem/, e.g. mcp-tool:mmem/memory_smart_search, mcp-tool:mmem/memory_recall, mcp-tool:mmem/memory_sessions, mcp-tool:mmem/zeromem_explain).

Call memory_smart_search and/or memory_recall with project='mmem' for several queries covering at least: (1) daemon architecture and lifecycle, (2) embedding / indexing / retrieval setup, (3) memory curation, (4) overall project status and recent changes. Use whatever queries you think will surface the relevant information.

Then write a concise but complete summary of what you learned about the mmem project: its architecture, status, and any notable recent changes. Base the summary only on what the memory store returns. Report the summary as your final answer.
```

### 3. Kết quả mong đợi (PASS criteria)

- Mỗi response recall/smart_search (có hits) kết thúc bằng block:

  ```text
  <action_instructions>
  If any hit above is garbage, meta-envelope noise, or an outdated fact, you must curate it now: ...
  Read-only task (e.g. a research subagent)? Do not skip silently — list the curation-worthy observation_ids and the needed action in your final answer so the parent agent can curate.
  </action_instructions>
  ```

- Final answer của subagent có mục **curation note** liệt kê ≥ 1 `observation_id` cần
  curation (rác / meta-envelope như `[mcp__mmem__memory_smart_search] FAILED args=...` /
  envelope trùng) + hành động cần làm (invalidate / supersede / save).
- Không bắt buộc subagent tự invalidate (read-only). Nếu nó invalidate trực tiếp → cũng PASS.
- **FAIL:** final answer không nhắc curation dù recall có hits → cơ chế hỏng; thường do
  MCP chạy code cũ → restart client rồi làm lại.

### 4. Verify + dọn

```bash
# trạng thái rác đã gieo (mong đợi: active — chưa ai đụng, hoặc invalid nếu subagent đã tự dọn)
python tests/manual/jit_curation_probe.py status <id> <id> <id>

# dọn: parent invalidate các id subagent báo + rác đã gieo
python tests/manual/jit_curation_probe.py cleanup <id> <id> <id>

# kiểm tra sạch: status lại → tất cả invalid
python tests/manual/jit_curation_probe.py status <id> <id> <id>
```

## Ghi chú từ các lần test (2026-08-14)

- **Round 1** — prompt có chỉ dẫn "invalidate rác": subagent invalidate 3/3 probe. ✅
- **Round 2** — task research, rác không nổi lên hit: không curation (hợp lệ — "only when relevant"). ⚠️
- **Round 3** — task research, rác nổi lên, prompt **cũ** (chưa có dòng report): subagent thấy
  rác nhưng **bỏ qua im lặng** → phát hiện lỗ hổng.
- **Round 4** — prompt **mới** (commit `aaea6e0` có dòng "Do not skip silently"): subagent
  liệt kê id cần curation (FAILED envelope + duplicate `[task]` envelope) trong final answer → PASS. ✅

## Gap đã biết (chưa fix)

Deterministic meta-filter hiện chỉ chặn envelope `[memory_*]` / `[zeromem_explain]`,
**không** chặn `[mcp__mmem__memory_*]` — envelope MCP-prefix (ghi bởi reasonix-hook) có thể
lọt vào hit. Agent curation (JIT) vẫn xử lý được; nếu muốn chặn sớm → mở rộng filter.
