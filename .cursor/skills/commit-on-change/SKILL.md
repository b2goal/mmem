---
name: commit-on-change
description: Creates a git commit after each meaningful code change in the mmem project for traceability and easy revert. Use when editing, adding, or deleting files in mmem, or when the user asks to checkpoint, save progress, or revert work.
---

# Commit on Change (mmem)

## When to apply

After completing a **logical unit of work** in `mmem` — one feature slice, one fix, one refactor step, or one scaffold step. Do not batch unrelated changes into one commit.

## Workflow

1. Finish the change (code, config, docs for that unit only).
2. Run in parallel:
   - `git status`
   - `git diff` (staged + unstaged)
3. Stage only files for this unit: `git add <paths>`
4. Commit with a concise message focused on **why** (1–2 sentences).
5. Run `git status` to confirm a clean working tree for that unit.

## Commit message

```
<type>(<scope>): <short summary>

<optional body — why, not file list>
```

Types: `feat`, `fix`, `refactor`, `docs`, `chore`, `test`

Examples:
- `feat(core): add trace ingest endpoint`
- `fix(mcp): handle empty query in memory_recall`
- `chore: scaffold project layout`

## Rules

- **Never** update git config.
- **Never** use destructive git commands (`reset --hard`, `push --force`) unless the user explicitly asks.
- **Never** skip hooks (`--no-verify`) unless the user explicitly asks.
- **Never** commit secrets (`.env`, credentials, API keys).
- **Do not push** unless the user explicitly asks.
- If commit fails due to a hook, fix the issue and create a **new** commit (do not amend unless amend rules apply).

## Revert guidance

When the user wants to undo:

```bash
git log --oneline -10          # find commit
git show <hash>                # inspect
git revert <hash>                # safe undo (new commit)
# or: git checkout <hash> -- <path>   # restore single file
```

Tell the user which commit to revert and what it contained before reverting.

## Scope

This skill applies to the **mmem** repository only.

## Related skills

Before changing Cursor-facing APIs, read `mmem-cursor-target` skill and its contract files.
