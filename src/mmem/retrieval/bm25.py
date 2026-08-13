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
    # Phase 5B: set when this hit is the live replacement of a superseded unit
    # whose id it carries (chain resolution), rendered as a marker by the
    # formatter so agents know they are reading a substituted fact.
    supersedes: str | None = None
    # Phase 5B: the agent-provided reason the superseded unit was replaced
    # (sidecar invalidated_reason) — shown next to the marker.
    supersedes_reason: str | None = None


def _overlap_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    doc_set = set(doc_tokens)
    return float(sum(1 for token in query_tokens if token in doc_set))


class Bm25Retriever:
    def __init__(self, store: TraceStore) -> None:
        self.store = store
        # BM25Okapi(corpus) construction is O(corpus) and was rebuilt on every
        # recall call. Cache per (project, units-signature): the corpus only
        # changes when a trace file changes, so the index is reusable across
        # queries within the same corpus state. Phase 5B: the sidecar status
        # version is part of the key too — a status change doesn't alter the
        # trace signature but must refresh the units carried in the cache.
        self._index_cache: dict[
            tuple[str | None, tuple[tuple[str, int, int], ...], int],
            tuple[list[TraceUnit], BM25Okapi],
        ] = {}

    def recall(
        self,
        query: str,
        *,
        project: str | None = None,
        limit: int = 10,
    ) -> list[RecallHit]:
        sig = self.store.units_signature(project)
        cache_key = (project, sig, self.store.status_version())
        cached = self._index_cache.get(cache_key)
        if cached is None:
            units = self.store.load_units(project=project)
            if not units:
                return []
            corpus = [_tokenize(unit.content) for unit in units]
            cached = (units, BM25Okapi(corpus))
            self._index_cache[(project, sig)] = cached
        units, bm25 = cached
        if not units:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = list(bm25.get_scores(query_tokens))
        if max(scores, default=0.0) <= 0.0:
            corpus_tokens = [_tokenize(unit.content) for unit in units]
            scores = [_overlap_score(query_tokens, doc_tokens) for doc_tokens in corpus_tokens]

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
