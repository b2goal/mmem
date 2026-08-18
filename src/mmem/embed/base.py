from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
DEFAULT_DIM = 384


class EmbeddingBackend(Protocol):
    name: str
    model: str
    revision: str
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


class HashEmbeddingBackend:
    """Deterministic lightweight embedder for tests and fallback (no ML deps)."""

    name = "hash"
    model = "hash-v1"
    revision = ""
    dimension = DEFAULT_DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_normalize(self._embed_one(text)) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = _tokenize(text)
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            vector[index] += 1.0
        for char in text.lower():
            digest = hashlib.sha256(char.encode("utf-8")).digest()
            index = int.from_bytes(digest[2:6], "big") % self.dimension
            vector[index] += 0.1
        return vector


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=False))
