"""Minimal stdio MCP server for isolating Codex MCP process lifecycle."""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer


server = MCPServer("fixed-mcp")


@server.tool(name="fixed_response")
def fixed_response() -> str:
    """Return a fixed response without starting a daemon or loading a model."""
    return "fixed-mcp-ok"


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
