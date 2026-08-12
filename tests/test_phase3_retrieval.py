from __future__ import annotations

import pytest

from mmem.index import ProjectIndexer
from mmem.ingest import observe
from mmem.retrieval.dual_view import DualViewRetriever
from mmem.retrieval.query_profile import build_query_profile
from mmem.retrieval.routing import route_query
from mmem.retrieval.scoring import fuse_scores, normalize_scores, personalized_pagerank
from mmem.store import TraceStore
from mmem.substrate import GraphStore


def test_query_profile_extracts_keywords_and_temporal_cues() -> None:
    profile = build_query_profile('When was "PageRank" added on 2026-08-12?')
    assert "pagerank" in profile.keywords
    assert profile.quoted == ["PageRank"]
    assert profile.answer_type == "temporal"
    assert "2026-08-12" in profile.temporal_cues


def test_route_query_prefers_local_for_temporal_questions() -> None:
    profile = build_query_profile("when was the last session updated?")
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
    assert data["routing"] == "dual_view"
    assert "dual_view" in data
    assert data["dual_view"]["route"] in {"relational", "local"}
