# mmem project guidance

## Memory store (agentmemory MCP)

- Dùng MCP tools của mmem (`memory_recall` / `memory_smart_search`, project=`mmem`) để lấy thông tin
  session trước và codebase đã khám phá khi cần ngữ cảnh. Xem `docs/DOGFOODING.md` cho cấu hình.

## Curation khi recall (JIT prompt — không cần load skill qua MCP)

- Recall qua MCP (`memory_recall` / `memory_smart_search`): response **tự kèm prompt
  `<action_instructions>...</action_instructions>`** mỗi khi có hits — làm theo prompt đó:
  - **meta-envelope noise** (`[memory_*] args=…`) / **rác** → `memory_invalidate(observation_id=<id>, reason="...")`
  - **fact cũ/mâu thuẫn** mà bản thay thế ĐÃ tồn tại → `memory_invalidate(observation_id=<id cũ>, superseded_by=<id mới>, reason="...")`
  - cần lưu bản mới → `memory_save(content=<bản mới>, supersedes=<id cũ>, supersedes_reason="...")`
- Luật: `reason` bắt buộc (audit); ưu tiên `superseded` hơn `invalid` khi nghi ngờ; không invalidate hàng
  loạt; mọi thứ hồi được bằng `memory_reactivate`.
- **Subagent/read-only:** nếu bạn là subagent làm task read-only (research) — **không bỏ qua im lặng**: liệt kê
  `observation_id` cần curation + hành động cần làm vào final answer để parent agent dọn.
- Full playbook + ví dụ (cho CLI `mmem recall` và case hiếm): `.cursor/skills/curate-on-recall/SKILL.md`.

## Repo conventions

- Mỗi thay đổi có nghĩa → commit theo skill `commit-on-change` (commit từng logical unit, message nêu "why").
- Scratch/temp files để ngoài repo (xem skill `temp-scripts`).
- Trước khi đổi API MCP/Cursor → đọc skill `mmem-cursor-target`.
