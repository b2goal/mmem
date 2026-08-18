"""Fixed-response stdio MCP server for isolating Codex process lifecycle.

This probe intentionally does not import mmem or start the memory daemon.  It
can exercise three independent shutdown paths:

* normal stdio EOF (the host closes the connection),
* a signal sent by the host, and
* an application-side idle TTL (optionally after a tool response).

Example::

    python tests/manual/fixed_mcp_server.py --ttl-seconds 5

The ``fixed_response`` result includes PID/PPID, the configured exit signal,
and TTL state so a process-tree probe can correlate the response with the
process that should disappear.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import threading
import time

from mcp.server.mcpserver import MCPServer

logger = logging.getLogger("fixed-mcp")

_started = time.monotonic()
_last_activity = _started
_ttl_seconds = 0.0
_exit_signal = signal.SIGTERM
_exit_signal_name = "SIGTERM"
_received_signal: str | None = None
_exit_after_response = False
_exit_grace_seconds = 0.1
_exit_lock = threading.Lock()


def _touch() -> None:
    global _last_activity
    with _exit_lock:
        _last_activity = time.monotonic()


def _signal_label(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal-{signum}"


def _request_exit(signum: int | None = None) -> None:
    """Terminate through the configured signal so the probe tests that path."""
    os.kill(os.getpid(), signum if signum is not None else _exit_signal)


def _on_signal(signum: int, _frame) -> None:
    global _received_signal
    _received_signal = _signal_label(signum)
    logger.info("received %s; exiting", _received_signal)
    raise SystemExit(0)


def _ttl_watchdog() -> None:
    if _ttl_seconds <= 0:
        return
    interval = min(0.25, max(0.02, _ttl_seconds / 4))
    while True:
        time.sleep(interval)
        with _exit_lock:
            idle = time.monotonic() - _last_activity
        if idle >= _ttl_seconds:
            logger.info("idle TTL %.3fs reached; sending %s", _ttl_seconds, _exit_signal_name)
            _request_exit()
            return


server = MCPServer("fixed-mcp")


@server.tool(name="fixed_response")
def fixed_response() -> str:
    """Return fixed data plus lifecycle metadata without loading a model."""
    _touch()
    now = time.monotonic()
    with _exit_lock:
        idle_seconds = now - _last_activity
    payload = {
        "response": "fixed-mcp-ok",
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "started_monotonic": _started,
        "idle_seconds": round(idle_seconds, 3),
        "ttl_seconds": _ttl_seconds,
        "exit_signal": _exit_signal_name,
        "exit_after_response": _exit_after_response,
        "received_signal": _received_signal,
    }
    if _exit_after_response:
        exit_timer = threading.Timer(_exit_grace_seconds, _request_exit)
        exit_timer.daemon = True
        exit_timer.start()
    return json.dumps(payload, sort_keys=True)


def main(argv: list[str] | None = None) -> None:
    global _ttl_seconds, _exit_signal, _exit_signal_name, _exit_after_response
    global _exit_grace_seconds

    parser = argparse.ArgumentParser(prog="fixed_mcp_server")
    parser.add_argument(
        "--ttl-seconds", type=float, default=0.0,
        help="Idle TTL before sending --exit-signal; 0 disables the watchdog",
    )
    parser.add_argument(
        "--exit-signal", choices=("SIGTERM", "SIGINT"), default="SIGTERM",
        help="Signal used by TTL and --exit-after-response",
    )
    parser.add_argument(
        "--exit-after-response", action="store_true",
        help="Send --exit-signal shortly after fixed_response returns",
    )
    parser.add_argument(
        "--exit-grace-ms", type=float, default=100.0,
        help="Delay before --exit-after-response sends its signal",
    )
    args = parser.parse_args(argv)
    if args.ttl_seconds < 0:
        parser.error("--ttl-seconds must be >= 0")
    if args.exit_grace_ms < 0:
        parser.error("--exit-grace-ms must be >= 0")

    _ttl_seconds = args.ttl_seconds
    _exit_signal_name = args.exit_signal
    _exit_signal = getattr(signal, args.exit_signal)
    _exit_after_response = args.exit_after_response
    # The SDK should shut down when stdin reaches EOF. These handlers cover the
    # explicit signal and TTL paths, and keep the observed exit reason in logs.
    signal.signal(signal.SIGTERM, _on_signal)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _on_signal)
    if args.exit_after_response:
        _exit_grace_seconds = args.exit_grace_ms / 1000.0
    threading.Thread(target=_ttl_watchdog, name="fixed-mcp-ttl", daemon=True).start()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
