from __future__ import annotations

from unittest.mock import patch

import pytest

from mmem.index import ProjectIndexer
from mmem.ingest import observe
from mmem.retrieval import Bm25Retriever
from mmem.retrieval.dual_view import DualViewRetriever
from mmem.retrieval.query_profile import build_query_profile
from mmem.retrieval.routing import route_query
from mmem.retrieval.scoring import fuse_scores, normalize_scores, personalized_pagerank
from mmem.store import TraceStore
from mmem.substrate import GraphStore


def test_bm25_reuses_index_when_trace_and_status_are_unchanged(tmp_path) -> None:
    from rank_bm25 import BM25Okapi

    store = TraceStore(root=tmp_path)
    observe(
        store,
        content="Rust resident snapshot",
        session_id="s1",
        project="demo",
    )
    retriever = Bm25Retriever(store)

    with patch("mmem.retrieval.bm25.BM25Okapi", wraps=BM25Okapi) as build:
        retriever.recall("resident snapshot", project="demo")
        retriever.recall("Rust snapshot", project="demo")

    assert build.call_count == 1


def test_query_profile_extracts_keywords_and_temporal_cues() -> None:
    profile = build_query_profile('When was "PageRank" added on 2026-08-12?')
    assert "pagerank" in profile.keywords
    assert profile.quoted == ["PageRank"]
    assert profile.answer_type == "temporal"
    assert "2026-08-12" in profile.temporal_cues


def test_query_profile_temporal_cues_ignore_plain_numbers() -> None:
    # Bug 4: numbers are not temporal cues — they matched ISO timestamps and
    # gave a +0.35 bonus to nearly every unit.
    profile = build_query_profile("version 3 of auth.py in 2026")
    assert profile.temporal_cues == []
    dated = build_query_profile("on 2026-08-12T14:30:00 what changed")
    assert "2026-08-12T14:30:00" in dated.temporal_cues


def test_query_profile_extracts_code_identifiers() -> None:
    profile = build_query_profile("BM25 memory recall Bm25Retriever auth.py")
    assert "BM25" in profile.identifiers
    assert "Bm25Retriever" in profile.identifiers
    assert "auth.py" in profile.identifiers


def test_route_query_prefers_local_for_temporal_questions() -> None:
    profile = build_query_profile("when was the last session updated?")
    route, rho = route_query(profile)
    assert route == "local"
    assert rho == 0.6


def test_route_query_prefers_local_for_brainstorm_decisions() -> None:
    profile = build_query_profile("brainstorm architecture decisions one by one")
    route, rho = route_query(profile)
    assert route == "local"
    assert rho == 0.6


def test_personalized_pagerank_propagates_activation() -> None:
    adjacency = {
        "a": ["b"],
        "b": ["c"],
    }
    reset = {"a": 1.0}
    scores = personalized_pagerank(adjacency, reset, gamma=0.6, iterations=30)
    assert scores["a"] > scores["b"] > scores["c"]


def test_fuse_scores_prefers_primary_view() -> None:
    primary = {"u1": 10.0, "u2": 1.0}
    secondary = {"u2": 10.0, "u3": 1.0}
    fused = fuse_scores(primary, secondary, rho=0.8)
    assert fused["u1"] > fused["u3"]
    assert fused["u2"] >= fused["u3"]


def test_normalize_scores_handles_flat_values() -> None:
    assert normalize_scores({"a": 2.0, "b": 2.0}) == {"a": 1.0, "b": 1.0}


def test_apply_bm25_floor_keeps_lexical_hits_in_top_k() -> None:
    from mmem.retrieval.calibration import apply_bm25_floor

    scores = {"graph": 1.0, "noise1": 0.9, "noise2": 0.8, "noise3": 0.7, "noise4": 0.6}
    lexical = {"lexical": 5.0}
    boosted = apply_bm25_floor(scores, lexical, limit=3, strong=True)
    ranked = sorted(boosted.items(), key=lambda item: (-item[1], item[0]))[:3]
    assert any(unit_id == "lexical" for unit_id, _ in ranked)


def test_apply_lexical_tiebreak_prefers_stronger_bm25_match() -> None:
    from mmem.retrieval.calibration import apply_lexical_tiebreak

    scores = {"a": 1.0, "b": 1.0}
    lexical = {"a": 2.0, "b": 8.0}
    boosted = apply_lexical_tiebreak(scores, lexical)
    assert boosted["b"] > boosted["a"]


def test_fuse_scores_is_order_independent() -> None:
    primary = {"a": 10.0, "b": 1.0, "c": 5.0}
    secondary = {"b": 10.0, "d": 1.0, "c": 5.0}
    first = fuse_scores(primary, secondary, rho=0.5)
    second = fuse_scores(dict(reversed(list(primary.items()))), secondary, rho=0.5)
    assert first == second


def test_rank_hits_breaks_score_ties_by_unit_id(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    from mmem.models import TraceUnit
    from mmem.retrieval.calibration import rank_hits

    units = {
        "b": TraceUnit(id="b", session_id="s", project="d", timestamp="t", content="b", hook_type="x"),
        "a": TraceUnit(id="a", session_id="s", project="d", timestamp="t", content="a", hook_type="x"),
    }
    hits = rank_hits({"a": 1.0, "b": 1.0}, units, limit=2)
    assert [hit.unit.id for hit in hits] == ["a", "b"]



def test_dual_view_recall_uses_graph_and_hierarchy(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(
        store,
        content="Zero-Mem graph uses PageRank over auth.py entities",
        session_id="s1",
        project="demo",
        hook_type="user_prompt",
    )
    observe(
        store,
        content="OpenVINO embedding path on Intel laptop",
        session_id="s1",
        project="demo",
        hook_type="assistant_response",
    )
    observe(
        store,
        content="README formatting only",
        session_id="s1",
        project="demo",
        hook_type="assistant_response",
    )

    graph_store = GraphStore(root=tmp_path)
    indexer = ProjectIndexer(store=store, graph_store=graph_store)
    indexer.rebuild("demo")

    retriever = DualViewRetriever(store, graph_store=graph_store, indexer=indexer)
    hits = retriever.recall("PageRank graph auth.py", project="demo", limit=3)
    assert hits
    assert any("PageRank" in hit.unit.content for hit in hits)

    explanation = retriever.explain("PageRank graph auth.py", project="demo")
    assert explanation.route in {"relational", "local"}
    assert explanation.fused_top


def test_memory_service_explain_includes_dual_view(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    from mmem.services import MemoryService

    service = MemoryService(TraceStore(root=tmp_path))
    service.observe_trace(
        content="Distributed graph routing with PageRank",
        session_id="s1",
        project="demo",
    )
    service.rebuild_index(project="demo")
    payload = service.explain(query="PageRank routing", project="demo")
    import json

    data = json.loads(payload)
    assert data["routing"] == "dual_view_dense"
    assert "dual_view" in data
    assert data["dual_view"]["route"] in {"relational", "local"}
