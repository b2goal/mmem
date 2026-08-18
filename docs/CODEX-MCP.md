# Codex integration

The native Rust runtime is integrated into this Codex project as an **opt-in
project-scoped canary**. Python remains the oracle/rollback path, and the normal
Cursor configs remain unchanged.

Codex reads project MCP settings from `.codex/config.toml` for trusted
projects. The checked-in canary config registers `mmem_native_canary` over
stdio and points it at the release binary:

```toml
[mcp_servers.mmem_native_canary]
command = "native/target/release/mmem.exe"
args = ["mcp"]
cwd = "D:\\projects\\mmem"
```

The canary deliberately uses separate runtime and data roots:

```text
Codex ── stdio ──> native mmem.exe mcp
                    │
                    └── Rust host ── ZeroMQ ── Python model worker
                        ├── .temp/codex-native-home
                        └── .temp/codex-native-canary
```

This prevents native and Python processes from writing the production
`.mmem-data` store while mixed-writer and crash-boundary parity are still being
validated. Read-only tools are auto-approved; observe/save/invalidate/
reactivate remain approval-gated.

## Activation

Build the release binary and worker dependencies from the repository root:

```powershell
& C:\Users\thanh\.cargo\bin\cargo.exe build --manifest-path native\Cargo.toml --release
& C:\Users\thanh\.cargo\bin\cargo.exe test --manifest-path native\Cargo.toml
& .\.venv\Scripts\python.exe -m pip check
```

Restart Codex after changing `.codex/config.toml`, then verify the native
canary appears in `/mcp`. The first checks should be `memory_sessions`,
`memory_recall` with `dense=false`, and `zeromem_explain`. Use the write tools
only against the isolated canary store during this pilot.

## Rollback and boundaries

- Set `enabled = false` for `mmem_native_canary` and restart Codex to disable
  the pilot.
- Keep `.mcp.json` and `.cursor/mcp.json` on Python until native parity is
  accepted.
- Do not enable Codex hooks as part of this MCP activation; hooks are a second,
  separately gated rollout.
- Native retrieval does not yet port the complete Python graph/hierarchy
  `DualViewRetriever` path, so compare ranked sets and provenance rather than
  requiring exact ranking parity.
