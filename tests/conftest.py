from __future__ import annotations

import pytest

from mmem.embed import reset_embedder


@pytest.fixture(autouse=True)
def _isolated_embedding_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the cheap deterministic embed backend so the suite never hits HuggingFace.

    The full sentence-transformers stack is only exercised deliberately; tests
    that need dense seeding set MMEM_DENSE_SEED=1 themselves.
    """
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    monkeypatch.setenv("MMEM_EMBED_ENABLED", "1")
    reset_embedder()
