from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from mmem.index import ProjectIndexer
from mmem.retrieval.bm25 import Bm25Retriever, RecallHit
from mmem.retrieval.dual_view import DualViewRetriever
from mmem.retrieval.structured import StructuredRetriever
from mmem.store import TraceStore
from mmem.substrate import GraphStore


@dataclass
class QueryEval:
    query: str
    keywords: list[str]
    phase1_hit: bool
    phase2_hit: bool
    phase3_hit: bool
    phase1_rank: int | None
    phase2_rank: int | None
    phase3_rank: int | None
    phase1_ms: float
    phase2_ms: float
    phase3_ms: float
    phase1_top: str
    phase2_top: str
    phase3_top: str


def _relevant(hit: RecallHit, item: dict) -> bool:
    """Relevance judgment (design flaw #9 fix).

    When the fixture item declares explicit `relevance` rules, a unit is
    relevant iff it satisfies one (all substrings of a `match_all` rule
    present in content) — the precise golden rule. Legacy `keywords`
    (keyword-ANY) is used only for items without rules; it is too loose on its
    own (e.g. "AskQuestion" appears in dozens of units). Golden rules pin the
    exact relevant evidence and work cross-lingually (English query →
    Vietnamese evidence).
    """
    content = hit.unit.content.lower()
    rules = item.get("relevance", [])
    if rules:
        return any(
            all(fragment.lower() in content for fragment in rule.get("match_all", []))
            for rule in rules
            if rule.get("match_all")
        )
    return any(keyword.lower() in content for keyword in item.get("keywords", []))


def _first_relevant_rank(hits: list[RecallHit], item: dict) -> int | None:
    for index, hit in enumerate(hits, start=1):
        if _relevant(hit, item):
            return index
    return None


def _timed_recall(retriever, query: str, *, project: str, limit: int = 5) -> tuple[list[RecallHit], float]:
    start = time.perf_counter()
    hits = retriever.recall(query, project=project, limit=limit)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return hits, elapsed_ms


def _preview(hit: RecallHit | None) -> str:
    if hit is None:
        return ""
    text = hit.unit.content.replace("\n", " ")
    return text[:120]


def run_eval(
    store: TraceStore,
    project: str,
    queries: list[dict],
    *,
    limit: int = 5,
) -> dict:
    graph_store = GraphStore(root=store.root)
    indexer = ProjectIndexer(store=store, graph_store=graph_store)
    if indexer.load_hierarchy(project) is None:
        indexer.rebuild(project)

    phase1 = Bm25Retriever(store)
    phase2 = StructuredRetriever(store, graph_store=graph_store, indexer=indexer)
    phase3 = DualViewRetriever(store, graph_store=graph_store, indexer=indexer)

    rows: list[QueryEval] = []
    for item in queries:
        query = item["query"]
        keywords = item["keywords"]
        hits1, ms1 = _timed_recall(phase1, query, project=project, limit=limit)
        hits2, ms2 = _timed_recall(phase2, query, project=project, limit=limit)
        hits3, ms3 = _timed_recall(phase3, query, project=project, limit=limit)
        rank1 = _first_relevant_rank(hits1, item)
        rank2 = _first_relevant_rank(hits2, item)
        rank3 = _first_relevant_rank(hits3, item)
        rows.append(
            QueryEval(
                query=query,
                keywords=keywords,
                phase1_hit=rank1 is not None and rank1 <= limit,
                phase2_hit=rank2 is not None and rank2 <= limit,
                phase3_hit=rank3 is not None and rank3 <= limit,
                phase1_rank=rank1,
                phase2_rank=rank2,
                phase3_rank=rank3,
                phase1_ms=ms1,
                phase2_ms=ms2,
                phase3_ms=ms3,
                phase1_top=_preview(hits1[0] if hits1 else None),
                phase2_top=_preview(hits2[0] if hits2 else None),
                phase3_top=_preview(hits3[0] if hits3 else None),
            )
        )

    def recall_at_k(values: list[bool]) -> float:
        return 100.0 * sum(1 for value in values if value) / len(values) if values else 0.0

    def mrr(ranks: list[int | None]) -> float:
        scores = [1.0 / rank for rank in ranks if rank is not None]
        return sum(scores) / len(ranks) if ranks else 0.0

    improved = sum(1 for row in rows if row.phase3_hit and not row.phase1_hit)
    regressed = sum(1 for row in rows if row.phase1_hit and not row.phase3_hit)

    return {
        "project": project,
        "queries": len(rows),
        "limit": limit,
        "phase1": {
            "recall_at_k": round(recall_at_k([row.phase1_hit for row in rows]), 1),
            "mrr": round(mrr([row.phase1_rank for row in rows]), 3),
            "latency_ms_p50": round(statistics.median([row.phase1_ms for row in rows]), 2),
        },
        "phase2_structured": {
            "recall_at_k": round(recall_at_k([row.phase2_hit for row in rows]), 1),
            "mrr": round(mrr([row.phase2_rank for row in rows]), 3),
            "latency_ms_p50": round(statistics.median([row.phase2_ms for row in rows]), 2),
        },
        "phase3_dual_view": {
            "recall_at_k": round(recall_at_k([row.phase3_hit for row in rows]), 1),
            "mrr": round(mrr([row.phase3_rank for row in rows]), 3),
            "latency_ms_p50": round(statistics.median([row.phase3_ms for row in rows]), 2),
        },
        "delta": {
            "phase3_vs_phase1_improved": improved,
            "phase3_vs_phase1_regressed": regressed,
            "unchanged_or_both_hit": len(rows) - improved - regressed,
        },
        "details": [
            {
                "query": row.query,
                "keywords": row.keywords,
                "phase1": {
                    "hit": row.phase1_hit,
                    "rank": row.phase1_rank,
                    "ms": round(row.phase1_ms, 2),
                    "top": row.phase1_top,
                },
                "phase2": {
                    "hit": row.phase2_hit,
                    "rank": row.phase2_rank,
                    "ms": round(row.phase2_ms, 2),
                    "top": row.phase2_top,
                },
                "phase3": {
                    "hit": row.phase3_hit,
                    "rank": row.phase3_rank,
                    "ms": round(row.phase3_ms, 2),
                    "top": row.phase3_top,
                },
            }
            for row in rows
        ],
    }


def load_fixture(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))
