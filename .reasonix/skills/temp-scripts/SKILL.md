---
name: temp-scripts
description: Place all temporary/scratch script files (repro scripts, probes, generated output, throwaway code) under the gitignored .temp directory in the mmem workspace. Use when creating or about to create any scratch file.
---

# Temp Scripts (.temp)

## When to apply

Any time a temporary script, probe, repro, or generated scratch file would otherwise land inside the repository tree: `*.py`/`*.sh` probes, throwaway notebooks, dump/log output, comparison artifacts, ad-hoc fixtures.

## Rules

1. Create scratch files under `<workspace>/.temp/` — never in `src/`, `tests/`, the repo root, or any tracked location.
2. `.temp/` is gitignored: nothing there can be accidentally staged or committed.
3. Name files descriptively (e.g. `.temp/probe_ranking.py`) so multiple scratch files do not collide.
4. Keep throwaway inputs (small fixtures, sample data) alongside the script inside `.temp/`.
5. **Clean up** before finishing a task: delete `.temp/` files no longer needed, unless the user asked to keep them.
6. Never reference `.temp/` paths from committed code, tests, or docs.
