"""ZeroMQ model worker for the Rust runtime.

The Rust host owns this process and the worker owns only tokenizer/model
inference. ``MMEM_WORKER_BACKEND=fixed`` remains available for deterministic
lifecycle tests; production defaults to the pinned OpenVINO dense backend.
The worker never opens the memory store or spawns descendants.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
from contextlib import suppress
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
from typing import Any

PROTOCOL_VERSION = 1
DIMENSION = 4
DEFAULT_MODEL = "xuanthanh318/bge-m3-int4-asym-g64-openvino"
DEFAULT_REVISION = "279093c2c54368c7da526d2dd79802141f8b34f6"


def _vector_for_text(text: str) -> list[float]:
    """Return a deterministic, L2-normalized fixed-size vector."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = [
        (int.from_bytes(digest[offset : offset + 4], "big") / 2**32) * 2.0 - 1.0
        for offset in range(0, DIMENSION * 4, 4)
    ]
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


def _backend_name() -> str:
    # Direct worker contract tests intentionally omit the runtime selector and
    # must stay dependency-light. The Rust host always supplies the selector,
    # defaulting to OpenVINO for production.
    return os.environ.get("MMEM_WORKER_BACKEND", "fixed").strip().lower() or "fixed"


_backend: Any = None


def _timing_log(stage: str, started: float, **fields: Any) -> None:
    if "MMEM_RUNTIME_TIMING" not in os.environ and "MMEM_RUNTIME_TIMING_FILE" not in os.environ:
        return
    record = {
        "stage": stage,
        "elapsed_ms": (monotonic() - started) * 1000.0,
        "pid": os.getpid(),
        **fields,
    }
    line = json.dumps(record, separators=(",", ":"))
    path = os.environ.get("MMEM_RUNTIME_TIMING_FILE")
    if path:
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass
    else:
        print(f"[mmem-timing] {line}", file=sys.stderr, flush=True)


def _get_backend() -> Any:
    """Load the real embedder lazily, after the host has completed hello."""
    global _backend
    if _backend is None:
        started = monotonic()
        backend_name = _backend_name()
        if backend_name == "fixed":
            return None
        if backend_name not in {"openvino", "sentence-transformers", "auto", "hash"}:
            raise RuntimeError(f"unsupported MMEM_WORKER_BACKEND: {backend_name}")
        os.environ.setdefault("MMEM_EMBED_BACKEND", backend_name)
        from mmem.embed import get_embedder

        _backend = get_embedder()
        _timing_log("worker.model_load", started, backend=backend_name)
    return _backend


def _model_identity() -> str:
    backend_name = _backend_name()
    if backend_name == "fixed":
        return "fixed/hash/v1"
    model = os.environ.get("MMEM_EMBED_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    revision = (
        os.environ.get("MMEM_EMBED_MODEL_REVISION", "").strip()
        or os.environ.get("MMEM_OV_MODEL_REVISION", "").strip()
        or (DEFAULT_REVISION if model == DEFAULT_MODEL else "unversioned")
    )
    return f"{backend_name}/{model}/{revision}"


def _dimension() -> int:
    return DIMENSION if _backend_name() == "fixed" else int(getattr(_get_backend(), "dimension"))


def _response(request: dict[str, Any], *, ok: bool, payload: Any = None,
              error: str | None = None, dimension: int | None = None) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "request_id": request.get("request_id", "unknown"),
        "ok": ok,
        "dimension": dimension if request.get("op") == "embed" and ok else None,
        "payload": payload if payload is not None else {},
        "error": error,
    }


def _test_delay() -> None:
    """Add deterministic latency only for subprocess contract tests."""
    raw = os.environ.get("MMEM_TEST_WORKER_DELAY_MS", "")
    try:
        delay_ms = max(float(raw), 0.0)
    except ValueError:
        delay_ms = 0.0
    if delay_ms:
        sleep(delay_ms / 1000.0)


def _handle(request: dict[str, Any], nonce: str) -> tuple[dict[str, Any], bool]:
    if request.get("version") != PROTOCOL_VERSION:
        return _response(request, ok=False, error="worker protocol version mismatch"), False

    op = request.get("op")
    if op == "hello":
        request_nonce = (request.get("payload") or {}).get("nonce")
        if request_nonce != nonce:
            return _response(request, ok=False, error="worker nonce mismatch"), False
        actual_identity = _model_identity()
        if request.get("model_identity") != actual_identity:
            return _response(
                request,
                ok=False,
                error=f"worker model identity mismatch: expected {actual_identity}",
            ), False
        return _response(
            request,
            ok=True,
            payload={
                "service": "mmem-python-worker",
                "capabilities": ["hello", "health", "warmup", "embed", "cancel", "shutdown"],
                "model_identity": actual_identity,
                "backend": _backend_name(),
            },
        ), False
    if op in {"health", "warmup"}:
        if op == "warmup" and _backend_name() != "fixed":
            _get_backend()
        return _response(request, ok=True, payload={"ready": True}), False
    if op == "cancel":
        return _response(request, ok=True, payload={"cancelled": True}), False
    if op == "shutdown":
        return _response(request, ok=True, payload={"shutdown_ack": True}), True
    if op == "embed":
        payload = request.get("payload") or {}
        texts = payload.get("texts")
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            return _response(request, ok=False, error="embed payload requires texts[]"), False
        _test_delay()
        started = monotonic()
        if _backend_name() == "fixed":
            vectors = [_vector_for_text(text) for text in texts]
            dimension = DIMENSION
        else:
            backend = _get_backend()
            vectors = backend.embed(texts)
            dimension = int(getattr(backend, "dimension"))
        _timing_log(
            "worker.model_embed",
            started,
            backend=_backend_name(),
            text_count=len(texts),
            text_chars=sum(len(text) for text in texts),
            dimension=dimension,
        )
        return _response(
            request,
            ok=True,
            payload={
                "kind": "inline",
                "vectors": vectors,
            },
            dimension=dimension,
        ), False
    return _response(request, ok=False, error=f"unknown worker operation: {op}"), False


async def _run_async(endpoint: str, nonce: str) -> int:
    """Serve requests with asyncio-owned ZeroMQ and executor completion."""
    try:
        import msgpack  # type: ignore[import-not-found]
        import zmq.asyncio  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised by deployment
        raise RuntimeError("install the [worker] extras: pyzmq and msgpack") from exc

    context = zmq.asyncio.Context()
    socket = context.socket(zmq.ROUTER)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(endpoint)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmem-inference")
    loop = asyncio.get_running_loop()
    active: dict[str, Any] | None = None
    receive_task = asyncio.ensure_future(socket.recv_multipart())

    async def send_response(identity: bytes, response: dict[str, Any]) -> None:
        await socket.send_multipart([identity, msgpack.packb(response, use_bin_type=True)])

    try:
        while True:
            waitables = {receive_task}
            timeout: float | None = None
            if active is not None:
                waitables.add(active["future"])
                if not active["deadline_sent"]:
                    timeout = max(0.0, active["deadline"] - monotonic())

            done, _ = await asyncio.wait(
                waitables,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                if active is not None and not active["deadline_sent"]:
                    active["deadline_sent"] = True
                    active["suppressed"] = True
                    timeout_response = _response(
                        active["request"],
                        ok=False,
                        error="worker request deadline exceeded",
                    )
                    await send_response(active["identity"], timeout_response)
                continue

            if active is not None and active["future"] in done:
                # A Future and the deadline timer can become ready in the
                # same event-loop turn. Deadline wins at the boundary so a
                # late completion can never be reported as a success.
                if not active["deadline_sent"] and monotonic() >= active["deadline"]:
                    active["deadline_sent"] = True
                    active["suppressed"] = True
                    timeout_response = _response(
                        active["request"],
                        ok=False,
                        error="worker request deadline exceeded",
                    )
                    await send_response(active["identity"], timeout_response)
                try:
                    response, should_stop = active["future"].result()
                except Exception as exc:  # worker errors stay typed on the wire
                    response, should_stop = _response(active["request"], ok=False, error=str(exc)), False
                if not active["suppressed"]:
                    await send_response(active["identity"], response)
                active = None
                if should_stop:
                    break

            if receive_task not in done:
                continue
            frames = receive_task.result()
            receive_task = asyncio.ensure_future(socket.recv_multipart())
            if len(frames) < 2:
                continue
            identity, body = frames[0], frames[-1]
            try:
                request = msgpack.unpackb(body, raw=False)
            except Exception as exc:
                request = {"request_id": "unknown"}
                response = _response(request, ok=False, error=f"decode request failed: {exc}")
                await send_response(identity, response)
                continue

            op = request.get("op")
            if op == "cancel":
                target = (request.get("payload") or {}).get("request_id")
                matched = active is not None and target == active["request"].get("request_id")
                if matched:
                    active["suppressed"] = True
                response = _response(request, ok=True, payload={"cancelled": bool(matched), "request_id": target})
                await send_response(identity, response)
                continue
            if active is not None and op in {"embed", "warmup"}:
                response = _response(request, ok=False, error="worker busy with another request")
                await send_response(identity, response)
                continue
            if op in {"embed", "warmup"}:
                deadline_ms = request.get("deadline_ms", 120_000)
                try:
                    deadline_ms = max(int(deadline_ms), 1)
                except (TypeError, ValueError):
                    deadline_ms = 120_000
                active = {
                    "identity": identity,
                    "request": request,
                    "future": loop.run_in_executor(executor, _handle, request, nonce),
                    "deadline": monotonic() + deadline_ms / 1000.0,
                    "deadline_sent": False,
                    "suppressed": False,
                }
                continue
            try:
                response, should_stop = _handle(request, nonce)
            except Exception as exc:  # worker errors stay typed on the wire
                response, should_stop = _response(request, ok=False, error=str(exc)), False
            await send_response(identity, response)
            if should_stop:
                break
    finally:
        receive_task.cancel()
        with suppress(asyncio.CancelledError):
            await receive_task
        executor.shutdown(wait=False, cancel_futures=True)
        socket.close(0)
        context.term()
    return 0


def run(endpoint: str, nonce: str) -> int:
    """Serve requests until ``shutdown`` or process termination."""
    if sys.platform == "win32":
        # pyzmq.asyncio integrates through add_reader/add_writer. Python's
        # default Windows Proactor loop does not expose those methods.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(_run_async(endpoint, nonce))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="mmem Phase 1 fixed model worker")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--nonce", default=os.environ.get("MMEM_WORKER_NONCE", ""))
    args = parser.parse_args(argv)
    return run(args.endpoint, args.nonce)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
