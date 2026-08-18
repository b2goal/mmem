from __future__ import annotations

import threading

from mmem.config import embed_backend, embed_model, use_openvino
from mmem.embed.base import EmbeddingBackend, HashEmbeddingBackend

_embedder: EmbeddingBackend | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> EmbeddingBackend:
    """Return the process-wide embedder, creating it on first use.

    Thread-safe: the daemon warms the embedder in a background thread while
    serving requests, and the index worker / recall can call this concurrently
    — without the lock two threads could both build the (expensive) OpenVINO
    backend.
    """
    global _embedder
    if _embedder is not None:
        return _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = create_embedder()
    return _embedder


def reset_embedder() -> None:
    global _embedder
    _embedder = None


def _ov_cache_available() -> bool:
    """True when a cached OpenVINO IR export exists for the configured model.

    Lets the `auto` backend prefer the fast quantized OpenVINO path (load ~12s,
    GPU-capable) over the heavy fp32 sentence-transformers load. Honors the
    configured quantization: INT4 if MMEM_OV_INT4, else INT8, else fp32.
    """
    from pathlib import Path

    from mmem.config import (
        embed_model,
        ov_cache_dir,
        ov_int4_enabled,
        ov_int8_enabled,
        safe_component,
    )

    quant = "int4" if ov_int4_enabled() else ("int8" if ov_int8_enabled() else "fp32")
    root = Path(ov_cache_dir()) / safe_component(embed_model()) / quant
    return (root / "model.xml").exists() and (root / "model.bin").exists()


def create_embedder() -> EmbeddingBackend:
    backend = embed_backend()
    if backend == "hash":
        return HashEmbeddingBackend()

    if backend == "sentence-transformers":
        from mmem.embed.sentence_transformers_backend import create_sentence_transformers_backend

        return create_sentence_transformers_backend()

    if backend == "openvino":
        from mmem.embed.sentence_transformers_backend import create_openvino_backend

        # An explicit OpenVINO selection must fail loudly. Falling through to
        # hash here would produce a valid-looking but semantically incompatible
        # dense index while the operator believes BGE-M3 is active.
        return create_openvino_backend()

    if use_openvino():
        try:
            from mmem.embed.sentence_transformers_backend import create_openvino_backend

            return create_openvino_backend()
        except Exception:
            pass

    if backend == "auto":
        if use_openvino():
            try:
                from mmem.embed.sentence_transformers_backend import create_openvino_backend

                return create_openvino_backend()
            except Exception:
                pass
        # Prefer the cached INT8 OpenVINO export (fast, quantized, GPU-capable)
        # before falling back to fp32 sentence-transformers.
        if _ov_cache_available():
            try:
                from mmem.embed.sentence_transformers_backend import create_openvino_backend

                return create_openvino_backend()
            except Exception:
                pass
        try:
            from mmem.embed.sentence_transformers_backend import create_sentence_transformers_backend

            return create_sentence_transformers_backend()
        except Exception:
            return HashEmbeddingBackend()

    return HashEmbeddingBackend()
