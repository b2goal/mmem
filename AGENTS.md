# mmem project guidance

## Memory store (agentmemory MCP)

- Dùng MCP tools của mmem (`memory_recall` / `memory_smart_search`, project=`mmem`) để lấy thông tin
  session trước và codebase đã khám phá khi cần ngữ cảnh. Xem `docs/DOGFOODING.md` cho cấu hình.

## Curation khi recall (bắt buộc đọc skill `curate-on-recall`)

- Khi recall trả về **meta-envelope noise** (`[memory_*] args=…`), **fact mâu thuẫn**, **fact cũ đã bị
  thay thế**, hoặc **rác** → agent chủ động dọn store ngay bằng feedback tools:
  - `memory_invalidate(observation_id=<id>, reason="...")` — rác chắc chắn / noise
  - `memory_save(content=<bản mới>, supersedes=<id cũ>)` hoặc
    `memory_invalidate(observation_id=<id cũ>, superseded_by=<id mới>, reason="...")` — fact cũ bị thay thế
- Luật: `reason` bắt buộc (audit); ưu tiên `superseded` hơn `invalid` khi nghi ngờ; không invalidate hàng
  loạt; mọi thứ hồi được bằng `memory_reactivate`.
- Full playbook + ví dụ: `.cursor/skills/curate-on-recall/SKILL.md`.

## Repo conventions

- Mỗi thay đổi có nghĩa → commit theo skill `commit-on-change` (commit từng logical unit, message nêu "why").
- Scratch/temp files để ngoài repo (xem skill `temp-scripts`).
- Trước khi đổi API MCP/Cursor → đọc skill `mmem-cursor-target`.
