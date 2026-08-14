---
name: curate-on-recall
description: Guide the agent to curate the mmem memory store while recalling — invalidate garbage and supersede outdated/conflicting facts via memory_invalidate / memory_save(supersedes=) when recall results show noise or conflicts. Use during every agentmemory recall that surfaces meta-observations, contradictions, or stale facts.
---

# Curate on Recall (mmem Phase 5B)

> **Cơ chế chính đã chuyển sang JIT prompt (2026-08-13):** với recall qua **MCP**
> (`memory_recall` / `memory_smart_search`), bảng quyết định dưới đây được server
> tự đính kèm trong response dạng `<action_instructions>...</action_instructions>` mỗi khi có hits —
> agent **không cần load skill này**. Skill còn lại là **full reference** cho:
> `mmem recall` qua CLI (không có JIT prompt), case hiếm, và giải thích cơ chế
> (marker `(superseded: …)`, chain resolution, `include_invalid`).

**The agent that reads recall results is the judge.** When a recall surfaces
garbage or conflicts, the agent curates the store on the spot with the
feedback tools — no brittle heuristics, soft flags only (everything is
reversible via `memory_reactivate`).

## When to apply

Whenever a recall result shows curation-worthy hits — the **JIT prompt in the
MCP response already tells you the actions**, this skill is the deeper
reference. For CLI `mmem recall` (no JIT prompt) or when the MCP prompt is too
terse, apply the table below. Recall (MCP hoặc CLI) đưa ra:

1. **Meta-envelope noise** — hits whose content is `[memory_*] args=…` /
   `[zeromem_explain] args=…` (the agent's own search calls recorded as
   observations; they out-rank real facts — observed 2026-08-13).
2. **Contradicting active facts** — two or more `active` units answer the same
   question differently (e.g. "HEAD is fae0df3" vs "HEAD is 4b2af77").
3. **Outdated-but-replaced facts** — an active fact you know is stale because a
   newer unit states the current truth.
4. **Garbage** — duplicates, wrong/irrelevant content, test probes, noise.

## Decision table

| Situation | Action | Tool call |
|---|---|---|
| Meta-envelope noise (`[memory_*] args=…`) | invalidate | `memory_invalidate(observation_id=<id>, reason="meta-envelope noise")` |
| Garbage (wrong/dup/noise) | invalidate | `memory_invalidate(observation_id=<id>, reason="<why it's garbage>")` |
| Contradiction — replacement **already exists** | supersede old → new | `memory_invalidate(observation_id=<old>, reason="contradicts <new>; new wins", superseded_by=<new>)` |
| Contradiction — you save the replacement now | save + supersede | `memory_save(content=<new truth>, supersedes=<old>, supersedes_reason="<why>")` (optionally `session_id=<current>`) |
| Old fact replaced by a newer milestone/version | supersede | same as contradiction — keep the chain, don't destroy history |

**Always write `supersedes_reason`** (the LLM's "why"): it's stored in the old
unit's audit trail AND shown to future recalls in the marker
`(superseded: <id> — <reason>)`, so the next agent sees why the fact changed
without re-deriving it. When omitted, an automatic "superseded by newer save
<id>" note is used — good enough for audit, but your reason is more useful.

## Rules (guardrails)

- **`invalid` = garbage only** (wrong, duplicate, noise). **`superseded` = valid
  but outdated** — when unsure, prefer `superseded` with `superseded_by`; it
  keeps the trace and recall resolves chains to the live unit.
- **`reason` is REQUIRED** for every invalidation — be specific, it's the audit
  trail (`invalidated_by` = your `session_id`).
- **Subagent / read-only tasks:** if you are not going to write (e.g. a research
  subagent), do NOT skip silently — report the curation-worthy `observation_id`s
  and the needed action (invalidate / supersede / save) in your final answer so
  the parent agent can curate.
- **One unit at a time.** Never mass-invalidate in a loop; if >~5 garbage units
  appear, fix the top ones and note the rest for a maintenance pass.
- **Don't invalidate your own search envelope mid-flight** — the meta filter
  already hides it; only clean up when you actually see it polluting results.
- **Mistakes are recoverable**: `memory_reactivate(observation_id)` restores a
  unit (audit note preserved). Prefer under-curating to over-curating.
- **`expand_ids` on an invalid unit errors** with a hint — that's intentional;
  pass `include_invalid=1` only when you genuinely need to inspect it.

## How recall behaves (so you can verify your curation worked)

- Inactive (invalid/superseded) units are hidden from recall by default.
- If a query lexically matches ONLY a superseded unit, recall resolves the
  `superseded_by` chain and returns the **last live unit with a marker**
  `(superseded: <old_id>)` — never an empty answer for a real question.
- Cycles (`A→B→A`) and chains ending in an `invalid` unit are hidden
  (invalid wins, no resurrection).
- `include_invalid=1` / `include_meta=1` restore visibility for debug/audit.
- `zeromem_explain` / `/stats` expose `status.active/superseded/invalid` +
  `invalid_ratio` — check the ratio occasionally; if it grows, a v2 cleanup
  (removing vectors from dense/entity/graph) may be warranted.

## Worked example (real, 2026-08-13)

Recall `"trạng thái mới nhất project mmem"` surfaced a meta-envelope
`[memory_smart_search] args=…` as hit #1 and the old milestone fact
"HEAD `fae0df3`, 73/73 tests" outranking the newer commits — because the
store had no curation yet. The fix the agent applies:

```text
# 1) hide the self-referential search envelope
memory_invalidate(observation_id=<meta id>, reason="meta-envelope noise")

# 2) new milestone fact supersedes the old one
memory_save(
  content="Phase 5A daemon LIVE: HEAD 4b2af77, 73/73 tests, index 387/387",
  session_id=<current>, project="mmem",
  supersedes=<old milestone id>,
  supersedes_reason="HEAD moved fae0df3 -> 4b2af77 (turn dedup + pythonw spawn)")
```

After that, `recall("trạng thái mới nhất")` returns the current milestone
directly and any query that only matched the old milestone resolves the chain
to the new one with the `(superseded: …)` marker.

## Files

- Mechanics: `docs/DAEMON-DESIGN.md` §9 (design, locked decisions)
- Plan/tasks: `docs/PLAN.md` Phase 5B
- Tests: `tests/test_curation.py`, `tests/test_server.py` (Phase 5B suite)
- Live test (subagent → parent report): `docs/JIT-CURATION-LIVE-TEST.md` + `tests/manual/jit_curation_probe.py`
