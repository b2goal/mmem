from __future__ import annotations

from mmem.config import embed_backend, embed_model, use_openvino
from mmem.embed.base import EmbeddingBackend, HashEmbeddingBackend

_embedder: EmbeddingBackend | None = None


def get_embedder() -> EmbeddingBackend:
    global _embedder
    if _embedder is None:
        _embedder = create_embedder()
    return _embedder


def reset_embedder() -> None:
    global _embedder
    _embedder = None


def create_embedder() -> EmbeddingBackend:
    backend = embed_backend()
    if backend == "hash":
        return HashEmbeddingBackend()

    if backend == "sentence-transformers":
        from mmem.embed.sentence_transformers_backend import create_sentence_transformers_backend

        return create_sentence_transformers_backend()

    if backend == "openvino" or use_openvino():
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
        try:
            from mmem.embed.sentence_transformers_backend import create_sentence_transformers_backend

            return create_sentence_transformers_backend()
        except Exception:
            return HashEmbeddingBackend()

    return HashEmbeddingBackend()
