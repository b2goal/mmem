from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from mmem.models import TraceUnit
from mmem.store import TraceStore


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


@dataclass
class RecallHit:
    unit: TraceUnit
    score: float


def _overlap_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    doc_set = set(doc_tokens)
    return float(sum(1 for token in query_tokens if token in doc_set))


class Bm25Retriever:
    def __init__(self, store: TraceStore) -> None:
        self.store = store

    def recall(
        self,
        query: str,
        *,
        project: str | None = None,
        limit: int = 10,
    ) -> list[RecallHit]:
        units = self.store.load_units(project=project)
        if not units:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        corpus = [_tokenize(unit.content) for unit in units]
        bm25 = BM25Okapi(corpus)
        scores = list(bm25.get_scores(query_tokens))
        if max(scores, default=0.0) <= 0.0:
            scores = [_overlap_score(query_tokens, doc_tokens) for doc_tokens in corpus]

        ranked = sorted(
            zip(units, scores, strict=False),
            key=lambda item: item[1],
            reverse=True,
        )
        hits: list[RecallHit] = []
        for unit, score in ranked[:limit]:
            if score <= 0:
                continue
            hits.append(RecallHit(unit=unit, score=float(score)))
        return hits
