"""Long-lived Streamable HTTP MCP gateway for Codex and other hosts.

stdio is intentionally kept for clients that own a local subprocess (for
example Cursor).  Codex can use a URL-based MCP server, which avoids starting
this Python interpreter for every conversation turn.  The gateway itself is
lightweight: :func:`create_server` builds ``DaemonService`` and the heavy
embedding backend remains behind the existing on-demand daemon client.
"""

from __future__ import annotations

import argparse
import logging
import os

from mmem.mcp.server import create_server

logger = logging.getLogger("mmem.mcp.http")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 3141
DEFAULT_PATH = "/mcp"


def run_http(*, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
             path: str = DEFAULT_PATH) -> None:
    """Run the MCP gateway until the hosting process is stopped.

    ``stateless_http`` lets Codex reconnect or distribute requests without a
    sticky MCP session.  ``json_response`` keeps each tool call a single HTTP
    response, which is sufficient for mmem's request/response tools and avoids
    an unnecessary SSE stream.
    """
    if not path.startswith("/"):
        path = "/" + path
    server = create_server()
    logger.info("starting mmem MCP Streamable HTTP gateway on %s:%s%s", host, port, path)
    server.run(
        transport="streamable-http",
        host=host,
        port=port,
        streamable_http_path=path,
        stateless_http=True,
        json_response=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mmem-mcp-http")
    parser.add_argument("--host", default=os.environ.get("MMEM_MCP_HTTP_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--port", type=int,
        default=int(os.environ.get("MMEM_MCP_HTTP_PORT", str(DEFAULT_PORT))),
    )
    parser.add_argument("--path", default=os.environ.get("MMEM_MCP_HTTP_PATH", DEFAULT_PATH))
    args = parser.parse_args(argv)
    run_http(host=args.host, port=args.port, path=args.path)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
