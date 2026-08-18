"""Spawn the fixed MCP probe and verify its shutdown paths.

This is deliberately a manual probe rather than a pytest test: it needs the
MCP SDK installed and must inspect a real child process. It uses only stdio
JSON-RPC so it can reproduce the same lifecycle a host uses.

Examples::

    python tests/manual/probe_mcp_lifecycle.py --mode eof
    python tests/manual/probe_mcp_lifecycle.py --mode ttl --ttl-seconds 1
    python tests/manual/probe_mcp_lifecycle.py --mode response-exit
"""
from __future__ import annotations

import argparse
import json
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(__file__).with_name("fixed_mcp_server.py")


def _readline_with_timeout(proc: subprocess.Popen[str], timeout: float) -> str:
    assert proc.stdout is not None
    result: queue.Queue[str] = queue.Queue(maxsize=1)

    def read() -> None:
        try:
            result.put(proc.stdout.readline())
        except Exception as exc:  # pragma: no cover - diagnostic path
            result.put(f"__read_error__:{exc}")

    threading.Thread(target=read, daemon=True).start()
    try:
        line = result.get(timeout=timeout)
    except queue.Empty as exc:
        raise AssertionError(f"timed out waiting for MCP response; pid={proc.pid}") from exc
    if line == "":
        raise AssertionError(f"MCP process closed stdout early; pid={proc.pid}")
    if line.startswith("__read_error__:"):
        raise AssertionError(line)
    return line


def _send(proc: subprocess.Popen[str], message: dict) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(message) + "\n")
    proc.stdin.flush()


def _wait_exit(proc: subprocess.Popen[str], timeout: float) -> int:
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"MCP process stuck after {timeout:.1f}s: pid={proc.pid}, "
            f"returncode={proc.returncode}"
        ) from exc


def run(mode: str, ttl_seconds: float, exit_signal: str, exit_grace_ms: float) -> dict:
    args = [sys.executable, str(SERVER)]
    args += ["--exit-signal", exit_signal]
    if mode == "ttl":
        args += ["--ttl-seconds", str(ttl_seconds)]
    elif mode == "response-exit":
        args += ["--exit-after-response", "--exit-grace-ms", str(exit_grace_ms)]

    proc = subprocess.Popen(
        args,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        _send(proc, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "fixed-mcp-probe", "version": "1"},
            },
        })
        init = json.loads(_readline_with_timeout(proc, 5))
        assert init.get("id") == 1 and "result" in init, init
        _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        _send(proc, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "fixed_response", "arguments": {}},
        })
        call = json.loads(_readline_with_timeout(proc, 5))
        assert call.get("id") == 2 and "result" in call, call
        text = call["result"]["content"][0]["text"]
        payload = json.loads(text)
        assert payload["response"] == "fixed-mcp-ok", payload
        assert payload["pid"] == proc.pid, payload
        assert payload["ttl_seconds"] == (ttl_seconds if mode == "ttl" else 0.0), payload
        assert payload["exit_signal"] == exit_signal, payload
        assert payload["exit_after_response"] is (mode == "response-exit"), payload

        if mode == "eof":
            assert proc.stdin is not None
            proc.stdin.close()
            exit_code = _wait_exit(proc, 5)
        elif mode == "ttl":
            exit_code = _wait_exit(proc, max(5, ttl_seconds * 4))
        elif mode == "signal":
            proc.send_signal(getattr(signal, exit_signal))
            exit_code = _wait_exit(proc, 5)
        else:
            exit_code = _wait_exit(proc, 5)
        return {"mode": mode, "response": payload, "pid": proc.pid, "exit_code": exit_code}
    finally:
        if proc.poll() is None:
            proc.kill()
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        if stderr:
            print(stderr, file=sys.stderr, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="probe_mcp_lifecycle")
    parser.add_argument("--mode", choices=("eof", "signal", "ttl", "response-exit"), default="eof")
    parser.add_argument("--ttl-seconds", type=float, default=1.0)
    parser.add_argument("--exit-signal", choices=("SIGTERM", "SIGINT"), default="SIGTERM")
    parser.add_argument(
        "--exit-grace-ms", type=float, default=1000.0,
        help="Delay used by response-exit so the stdio writer can flush the response",
    )
    args = parser.parse_args(argv)
    if args.ttl_seconds <= 0:
        parser.error("--ttl-seconds must be > 0")
    if args.exit_grace_ms < 0:
        parser.error("--exit-grace-ms must be >= 0")
    result = run(args.mode, args.ttl_seconds, args.exit_signal, args.exit_grace_ms)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
