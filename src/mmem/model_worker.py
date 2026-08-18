"""ZeroMQ model worker for the Rust runtime.

The Rust host owns this process and the worker owns only tokenizer/model
inference. ``MMEM_WORKER_BACKEND=fixed`` remains available for deterministic
lifecycle tests; production defaults to the pinned OpenVINO dense backend.
The worker never opens the memory store or spawns descendants.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from typing import Any

PROTOCOL_VERSION = 1
DIMENSION = 4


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


def _get_backend() -> Any:
    """Load the real embedder lazily, after the host has completed hello."""
    global _backend
    if _backend is None:
        backend_name = _backend_name()
        if backend_name == "fixed":
            return None
        if backend_name not in {"openvino", "sentence-transformers", "auto", "hash"}:
            raise RuntimeError(f"unsupported MMEM_WORKER_BACKEND: {backend_name}")
        os.environ.setdefault("MMEM_EMBED_BACKEND", backend_name)
        from mmem.embed import get_embedder

        _backend = get_embedder()
    return _backend


def _model_identity(request: dict[str, Any]) -> str:
    backend_name = _backend_name()
    if backend_name == "fixed":
        return "fixed/hash/v1"
    requested = request.get("model_identity")
    if isinstance(requested, str) and requested:
        return requested
    return os.environ.get("MMEM_EMBED_MODEL", "xuanthanh318/bge-m3-int4-asym-g64-openvino")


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


def _handle(request: dict[str, Any], nonce: str) -> tuple[dict[str, Any], bool]:
    if request.get("version") != PROTOCOL_VERSION:
        return _response(request, ok=False, error="worker protocol version mismatch"), False

    op = request.get("op")
    if op == "hello":
        request_nonce = (request.get("payload") or {}).get("nonce")
        if request_nonce != nonce:
            return _response(request, ok=False, error="worker nonce mismatch"), False
        return _response(
            request,
            ok=True,
            payload={
                "service": "mmem-python-worker",
                "capabilities": ["hello", "health", "warmup", "embed", "cancel", "shutdown"],
                "model_identity": _model_identity(request),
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
        if _backend_name() == "fixed":
            vectors = [_vector_for_text(text) for text in texts]
            dimension = DIMENSION
        else:
            backend = _get_backend()
            vectors = backend.embed(texts)
            dimension = int(getattr(backend, "dimension"))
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


def run(endpoint: str, nonce: str) -> int:
    """Serve requests until ``shutdown`` or process termination."""
    try:
        import msgpack  # type: ignore[import-not-found]
        import zmq  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised by deployment
        raise RuntimeError("install the [worker] extras: pyzmq and msgpack") from exc

    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(endpoint)
    try:
        while True:
            frames = socket.recv_multipart()
            if len(frames) < 2:
                continue
            identity, body = frames[0], frames[-1]
            try:
                request = msgpack.unpackb(body, raw=False)
                response, should_stop = _handle(request, nonce)
            except Exception as exc:  # worker errors stay typed on the wire
                request = {"request_id": "unknown"}
                response, should_stop = _response(request, ok=False, error=str(exc)), False
            socket.send_multipart([identity, msgpack.packb(response, use_bin_type=True)])
            if should_stop:
                break
    finally:
        socket.close(0)
        context.term()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="mmem Phase 1 fixed model worker")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--nonce", default=os.environ.get("MMEM_WORKER_NONCE", ""))
    args = parser.parse_args(argv)
    return run(args.endpoint, args.nonce)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
