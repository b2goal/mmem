"""Tests for the persistent Codex-facing MCP transport."""

from __future__ import annotations

from mmem.mcp import http_server


def test_run_http_uses_streamable_http_and_normalizes_path(monkeypatch) -> None:
    calls: dict = {}

    class FakeServer:
        def run(self, **kwargs):
            calls.update(kwargs)

    monkeypatch.setattr(http_server, "create_server", lambda: FakeServer())

    http_server.run_http(host="127.0.0.1", port=3141, path="mcp")

    assert calls == {
        "transport": "streamable-http",
        "host": "127.0.0.1",
        "port": 3141,
        "streamable_http_path": "/mcp",
        "stateless_http": True,
        "json_response": True,
    }
