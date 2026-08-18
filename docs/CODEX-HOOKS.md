# Codex hooks → native mmem

Codex is dogfooding the native hook adapter through a user-level configuration:

```text
C:\Users\thanh\.codex\hooks.json
C:\Users\thanh\.codex\hooks\mmem-hook.ps1
```

The global configuration applies to every Codex project. Each event is passed
to the native runtime as JSON on stdin:

```text
<Codex event JSON on stdin>
  → powershell.exe → native\target\release\mmem.exe hook
  → .temp\codex-native-canary
```

The wrapper keeps the hook fail-open: missing binaries, startup failures,
timeouts, and adapter errors return `{}` so a Codex turn can continue. The
native hook path appends observations directly and does not run model
inference. It uses the fixed worker backend with a one-second idle TTL to keep
the global hook lightweight.

Configured Codex events:

- `SessionStart` and `SessionEnd` (synchronous lifecycle boundaries)
- `UserPromptSubmit`, `PostToolUse`, `Stop`, `PreCompact`, `PostCompact`,
  `SubagentStart`, and `SubagentStop` (asynchronous)

The native adapter drops `memory_*` and `zeromem_explain` from `PostToolUse` so
mmem's own memory calls do not create recursive meta-observations. The Codex
matcher is intentionally broad (`.*`) because Codex's regex engine does not
support look-around. The native adapter also accepts Cursor-style event
aliases and retains its existing DLQ behavior for records that cannot be
appended.

All projects share the global data root, while the event `cwd` is used to
derive the project namespace. The wrapper currently isolates the native home,
data, and Python paths under:

```text
D:\projects\mmem\.temp\codex-global-hook-home
D:\projects\mmem\.temp\codex-native-canary
D:\projects\mmem\.venv\Scripts\python.exe
```

## Activate and verify

Restart or reload Codex after changing the global file. Then open `/hooks`,
review the hook definition, and trust it when Codex requests approval. Hook
trust is hash-based, so editing the JSON or wrapper may require trusting the
updated definition again. The official discovery and trust behavior is
documented in [Codex Hooks](https://learn.chatgpt.com/docs/hooks).

The wrapper can be smoke-tested without a Codex turn:

```powershell
$payload = '{"hook_event_name":"PostToolUse","session_id":"global-hook-smoke","tool_name":"Shell","tool_input":{"command":"echo smoke"},"tool_output":"passed","cwd":"D:\\projects\\mmem"}'
$payload | powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Users\thanh\.codex\hooks\mmem-hook.ps1
```

Expected output is `{}` and a new trace under
`D:\projects\mmem\.temp\codex-native-canary\projects`.

## Rollback

Rename or remove the user-level `C:\Users\thanh\.codex\hooks.json`, then
reload Codex. This disables the global hooks without changing the project MCP
canary in `.codex\config.toml`. The wrapper itself is also safe to leave in
place because it makes no changes when it is not invoked.
