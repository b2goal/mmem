# Codex integration

Codex's `command` MCP configuration uses stdio. A stdio host owns the child
process, so a short-lived Codex session can start a fresh Python interpreter on
each turn. This is expected transport behavior, not a memory-daemon crash.

For a long-lived local server, run mmem over Streamable HTTP:

```powershell
mmem-mcp-http --host 127.0.0.1 --port 3141
```

Configure Codex in `~/.codex/config.toml`:

```toml
[mcp_servers.mmem]
url = "http://127.0.0.1:3141/mcp"
startup_timeout_sec = 30
tool_timeout_sec = 120
```

The gateway is intentionally separate from the memory daemon:

```text
Codex ── Streamable HTTP ──> mmem MCP gateway (lightweight, persistent)
                                  │
                                  └── localhost HTTP ──> mmem daemon
                                                        └── lazy heavy backend
```

The gateway does not instantiate `MemoryService`; its tools use
`DaemonService`, so the heavy embedding model remains in the daemon path. A
daemon may be started by the first tool call and reused by later turns.

The stdio entry point remains supported for Cursor and other hosts that only
accept local subprocess servers. Do not configure both transports under the
same Codex server name.

## Why HTTP here?

The MCP Python SDK supports both stdio and Streamable HTTP from the same tool
server. Codex supports URL-based MCP entries, so the URL configuration removes
the per-turn stdio process from the Codex path while preserving the existing
tool schemas.
