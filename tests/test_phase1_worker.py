"""Contract tests for the Phase 1 Python worker.

The optional worker dependencies are intentionally not part of the default
test environment. The pure helper test still validates deterministic vector
shape everywhere; the subprocess test runs when the [worker] extras are
installed alongside the Rust lifecycle proof.
"""

from __future__ import annotations

import hashlib
import math
import os
import socket
import subprocess
import sys
import time
import uuid

import pytest

from mmem.model_worker import DIMENSION, _vector_for_text


def test_fixed_vector_is_deterministic_and_normalized() -> None:
    first = _vector_for_text("cross-process lifecycle")
    second = _vector_for_text("cross-process lifecycle")
    assert first == second
    assert len(first) == DIMENSION
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-6)
    assert first != _vector_for_text("different request")


def test_worker_zero_mq_contract() -> None:
    zmq = pytest.importorskip("zmq")
    msgpack = pytest.importorskip("msgpack")

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    endpoint = f"tcp://127.0.0.1:{port}"
    nonce = str(uuid.uuid4())
    process = subprocess.Popen(
        [sys.executable, "-m", "mmem.model_worker", "--endpoint", endpoint, "--nonce", nonce],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    context = zmq.Context()
    client = context.socket(zmq.DEALER)
    client.setsockopt(zmq.IDENTITY, b"phase1-test")
    client.setsockopt(zmq.RCVTIMEO, 3000)
    client.setsockopt(zmq.SNDTIMEO, 3000)
    client.connect(endpoint)

    def call(op: str, payload: dict, request_id: str, model_identity: str = "fixed/hash/v1") -> dict:
        client.send(msgpack.packb({
            "version": 1,
            "request_id": request_id,
            "op": op,
            "deadline_ms": 3000,
            "model_identity": model_identity,
            "payload": payload,
        }, use_bin_type=True))
        return msgpack.unpackb(client.recv(), raw=False)

    try:
        mismatched = call("hello", {"nonce": nonce}, "hello-wrong", "wrong/model")
        assert mismatched["ok"] is False
        assert "identity mismatch" in mismatched["error"]

        hello = None
        for _ in range(20):
            try:
                hello = call("hello", {"nonce": nonce}, "hello-1")
                break
            except zmq.Again:
                time.sleep(0.05)
        assert hello is not None
        assert hello["ok"] is True
        assert hello["payload"]["model_identity"] == "fixed/hash/v1"

        embedded = call("embed", {"kind": "inline", "texts": ["one", "two"]}, "embed-1")
        assert embedded["ok"] is True
        assert embedded["dimension"] == DIMENSION
        assert len(embedded["payload"]["vectors"]) == 2

        stopped = call("shutdown", {}, "shutdown-1")
        assert stopped["payload"]["shutdown_ack"] is True
        assert process.wait(timeout=3) == 0
    finally:
        client.close(0)
        context.term()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)


def test_event_driven_worker_preserves_busy_timeout_cancel_and_recovery() -> None:
    zmq = pytest.importorskip("zmq")
    msgpack = pytest.importorskip("msgpack")

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    endpoint = f"tcp://127.0.0.1:{port}"
    nonce = str(uuid.uuid4())
    env = os.environ.copy()
    env["MMEM_WORKER_BACKEND"] = "fixed"
    env["MMEM_TEST_WORKER_DELAY_MS"] = "75"
    process = subprocess.Popen(
        [sys.executable, "-m", "mmem.model_worker", "--endpoint", endpoint, "--nonce", nonce],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    context = zmq.Context()
    client = context.socket(zmq.DEALER)
    client.setsockopt(zmq.IDENTITY, b"event-driven-test")
    client.setsockopt(zmq.RCVTIMEO, 3000)
    client.setsockopt(zmq.SNDTIMEO, 3000)
    client.connect(endpoint)

    def send(op: str, request_id: str, payload: dict, deadline_ms: int = 3000) -> None:
        client.send(
            msgpack.packb(
                {
                    "version": 1,
                    "request_id": request_id,
                    "op": op,
                    "deadline_ms": deadline_ms,
                    "model_identity": "fixed/hash/v1",
                    "payload": payload,
                },
                use_bin_type=True,
            )
        )

    def recv() -> dict:
        return msgpack.unpackb(client.recv(), raw=False)

    try:
        send("hello", "hello", {"nonce": nonce})
        assert recv()["ok"] is True

        send("embed", "slow-busy", {"kind": "inline", "texts": ["slow"]})
        send("embed", "busy", {"kind": "inline", "texts": ["busy"]})
        busy = recv()
        slow = recv()
        assert busy["request_id"] == "busy"
        assert busy["error"] == "worker busy with another request"
        assert slow["request_id"] == "slow-busy"
        assert slow["ok"] is True

        send("embed", "timeout", {"kind": "inline", "texts": ["timeout"]}, deadline_ms=10)
        timeout = recv()
        assert timeout["request_id"] == "timeout"
        assert timeout["error"] == "worker request deadline exceeded"
        time.sleep(0.1)
        send("embed", "after-timeout", {"kind": "inline", "texts": ["after"]})
        assert recv()["request_id"] == "after-timeout"

        send("embed", "cancel-me", {"kind": "inline", "texts": ["cancel"]})
        send("cancel", "cancel-request", {"request_id": "cancel-me"})
        cancelled = recv()
        assert cancelled["request_id"] == "cancel-request"
        assert cancelled["payload"]["cancelled"] is True
        assert client.poll(200) == 0, "cancelled inference must not emit a late result"
        send("embed", "after-cancel", {"kind": "inline", "texts": ["after cancel"]})
        assert recv()["request_id"] == "after-cancel"

        send("shutdown", "shutdown", {})
        assert recv()["payload"]["shutdown_ack"] is True
        assert process.wait(timeout=3) == 0
    finally:
        client.close(0)
        context.term()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)
