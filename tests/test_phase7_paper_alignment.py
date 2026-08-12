from __future__ import annotations

import hashlib
import math
import re

import pytest

from mmem.embed import reset_embedder
from mmem.ingest import observe
from mmem.index import EntityVectorStore, ProjectIndexer
from mmem.retrieval.graph_view import _propagate_entity_activations, score_graph_view
from mmem.retrieval.query_profile import build_query_profile
from mmem.store import TraceStore
from mmem.substrate import GraphStore
from mmem.substrate.graph_store import GraphSnapshot


class FakeEmbedder:
    """Deterministic non-hash embedder: token + char-bigram hashing into 64 dims.

    Lets the Eq. 8/9 dense paths run in tests without ML deps or HuggingFace.
    """

    name = "fake"
    model = "fake-v1"
    dimension = 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            lowered = text.lower()
            for token in re.findall(r"[a-zA-Z0-9_]+", lowered):
                index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:2], "big") % self.dimension
                vector[index] += 1.0
            for bigram in (lowered[index : index + 2] for index in range(len(lowered) - 1)):
                if not bigram.isalnum():
                    continue
                index = int.from_bytes(hashlib.sha256(bigram.encode()).digest()[2:4], "big") % self.dimension
                vector[index] += 0.25
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


@pytest.fixture(autouse=True)
def _reset_embedder() -> None:
    reset_embedder()


@pytest.fixture()
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "auto")
    monkeypatch.setenv("MMEM_DENSE_SEED", "1")
    embedder = FakeEmbedder()
    monkeypatch.setattr("mmem.embed.factory._embedder", embedder)
    return embedder


def test_propagate_entity_activations_single_step() -> None:
    entity_context = {
        "c1": {"ent:e1": 0.6, "ent:e2": 0.4},
        "c2": {"ent:e1": 1.0},
    }
    sentence_similarity = {"c1": 0.8, "c2": 0.1}
    propagated = _propagate_entity_activations(
        {"ent:e1": 1.0},
        entity_context,
        sentence_similarity,
        steps=1,
    )
    # Only e2 co-occurs with the active e1 (in c1, the relevant sentence).
    assert set(propagated) == {"ent:e2"}
    assert propagated["ent:e2"] == pytest.approx(1.0)  # normalized


def test_propagate_entity_activations_zero_steps_is_empty() -> None:
    entity_context = {"c1": {"ent:e1": 1.0, "ent:e2": 1.0}}
    assert (
        _propagate_entity_activations({"ent:e1": 1.0}, entity_context, {"c1": 0.9}, steps=0)
        == {}
    )


def test_propagate_skips_irrelevant_sentences() -> None:
    entity_context = {
        "c1": {"ent:e1": 1.0, "ent:e2": 1.0},
        "c3": {"ent:e1": 1.0, "ent:e3": 1.0},
    }
    sentence_similarity = {"c1": 0.0, "c3": 0.9}
    propagated = _propagate_entity_activations(
        {"ent:e1": 1.0},
        entity_context,
        sentence_similarity,
        steps=1,
    )
    # c1 sim is zero → no propagation through it.
    assert set(propagated) == {"ent:e3"}


def test_entity_vector_store_skips_hash_backend(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    store = EntityVectorStore(root=tmp_path)
    assert store.build("demo", {"ent:openvino": "openvino"}) is None
    assert not store.has_index("demo")


def test_entity_vector_store_build_and_align(tmp_path, monkeypatch, fake_embedder) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = EntityVectorStore(root=tmp_path)
    meta = store.build("demo", {"ent:openvino": "openvino", "ent:git": "git"})
    assert meta is not None
    assert meta.backend == "fake"
    assert store.is_current("demo")

    alignment = store.align_mentions("demo", ["openvino", "cpu"])
    assert set(alignment) == {"ent:openvino"}
    assert alignment["ent:openvino"] > 0


def test_score_graph_view_dense_path_ranks_relevant_sentences() -> None:
    snapshot = GraphSnapshot(
        adjacency={"c1": ["c2"], "c2": ["c1"]},
        entity_context={
            "c1": {"ent:e1": 0.7, "ent:e2": 0.3},
            "c2": {"ent:e1": 1.0},
        },
        entities={"ent:e1": "e1", "ent:e2": "e2"},
    )
    profile = build_query_profile("e1")
    dense = score_graph_view(
        "e1",
        profile,
        snapshot,
        {"c1": "alpha", "c2": "beta"},
        dense_seed={"c1": 0.9, "c2": 0.1},
        entity_alignment={"ent:e1": 0.8},
    )
    lexical = score_graph_view(
        "e1",
        profile,
        snapshot,
        {"c1": "alpha", "c2": "beta"},
    )
    assert set(dense) >= {"c1", "c2"}
    assert set(lexical) >= {"c1", "c2"}
    # Propagation + sentence similarity flip priority toward the relevant c1,
    # which the plain lexical entity-context reset (weight favors c2) misses.
    assert dense["c1"] > dense["c2"]
    assert lexical["c2"] > lexical["c1"]
    assert dense != lexical


def test_filter_and_rank_drops_out_of_date_units_when_cue_present() -> None:
    from mmem.models import TraceUnit
    from mmem.retrieval.calibration import filter_and_rank
    from mmem.retrieval.query_profile import build_query_profile

    units = {
        "u1": TraceUnit(id="u1", session_id="s1", project="p", timestamp="2026-08-12T08:00:00+00:00", content="alpha"),
        "u2": TraceUnit(id="u2", session_id="s1", project="p", timestamp="2026-08-10T08:00:00+00:00", content="alpha"),
    }
    unit_map = {unit_id: unit for unit_id, unit in units.items()}
    unit_timestamp = {unit_id: unit.timestamp for unit_id, unit in units.items()}
    profile = build_query_profile("when did the change happen on 2026-08-12")
    assert profile.answer_type == "temporal"
    assert profile.temporal_cues == ["2026-08-12"]

    result = filter_and_rank(
        {"u1": 1.0, "u2": 0.9},
        profile,
        unit_map,
        unit_timestamp,
    )
    assert set(result) == {"u1"}


def test_filter_and_rank_keeps_all_without_date_cue() -> None:
    from mmem.models import TraceUnit
    from mmem.retrieval.calibration import filter_and_rank
    from mmem.retrieval.query_profile import build_query_profile

    units = {
        "u1": TraceUnit(id="u1", session_id="s1", project="p", timestamp="2026-08-12T08:00:00+00:00", content="alpha"),
        "u2": TraceUnit(id="u2", session_id="s1", project="p", timestamp="2026-08-10T08:00:00+00:00", content="alpha"),
    }
    unit_map = {unit_id: unit for unit_id, unit in units.items()}
    unit_timestamp = {unit_id: unit.timestamp for unit_id, unit in units.items()}
    profile = build_query_profile("alpha recent session")
    result = filter_and_rank({"u1": 1.0, "u2": 0.9}, profile, unit_map, unit_timestamp)
    assert set(result) == {"u1", "u2"}


def test_filter_and_rank_boosts_subject_match() -> None:
    from mmem.models import TraceUnit
    from mmem.retrieval.calibration import filter_and_rank
    from mmem.retrieval.query_profile import build_query_profile

    units = {
        "u1": TraceUnit(id="u1", session_id="s1", project="p", timestamp="2026-08-12T08:00:00+00:00", content="PageRank"),
        "u2": TraceUnit(id="u2", session_id="s1", project="p", timestamp="2026-08-12T09:00:00+00:00", content="PageRank hierarchy blueprint"),
    }
    unit_map = {unit_id: unit for unit_id, unit in units.items()}
    unit_timestamp = {unit_id: unit.timestamp for unit_id, unit in units.items()}
    profile = build_query_profile('PageRank "hierarchy blueprint"')
    result = filter_and_rank(
        {"u1": 1.0, "u2": 1.0},
        profile,
        unit_map,
        unit_timestamp,
        subject_bonus=0.1,
    )
    # u2 matches the subject ("hierarchy blueprint") and is ranked above u1.
    assert result["u2"] > result["u1"]


def test_retrieval_config_from_env(monkeypatch) -> None:
    from mmem.config import RetrievalConfig

    monkeypatch.delenv("MMEM_RHO", raising=False)
    monkeypatch.delenv("MMEM_GAMMA", raising=False)
    monkeypatch.delenv("MMEM_PROPAGATION_STEPS", raising=False)
    monkeypatch.delenv("MMEM_TEMPORAL_FILTER", raising=False)
    assert RetrievalConfig.from_env().rho == 0.3
    assert RetrievalConfig.from_env().gamma == 0.6
    assert RetrievalConfig.from_env().temporal_filter is True

    monkeypatch.setenv("MMEM_RHO", "0.7")
    monkeypatch.setenv("MMEM_GAMMA", "0.5")
    monkeypatch.setenv("MMEM_PROPAGATION_STEPS", "3")
    monkeypatch.setenv("MMEM_LEXICAL_RHO_LOCAL", "0.8")
    monkeypatch.setenv("MMEM_TEMPORAL_FILTER", "0")
    monkeypatch.setenv("MMEM_SUBJECT_BONUS", "0.2")
    config = RetrievalConfig.from_env()
    assert config.rho == 0.7
    assert config.gamma == 0.5
    assert config.propagation_steps == 3
    assert config.lexical_rho_local == 0.8
    assert config.temporal_filter is False
    assert config.subject_bonus == 0.2


def test_dual_view_uses_settings_and_explicit_params_win(tmp_path, monkeypatch) -> None:
    from mmem.config import RetrievalConfig
    from mmem.retrieval.dual_view import DualViewRetriever

    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    settings = RetrievalConfig(rho=0.7, gamma=0.5, propagation_steps=1, lexical_rho_local=0.8)
    retriever = DualViewRetriever(store, settings=settings)
    assert retriever.rho == 0.7
    assert retriever.gamma == 0.5
    assert retriever.propagation_steps == 1
    assert retriever.settings.lexical_rho_local == 0.8

    explicit = DualViewRetriever(store, gamma=0.9, settings=settings)
    assert explicit.gamma == 0.9


def test_calibrate_scores_ignores_metadata_weight_by_default() -> None:
    from mmem.models import TraceUnit
    from mmem.retrieval.calibration import calibrate_scores

    unit_map = {
        "curated": TraceUnit(
            id="curated",
            session_id="s1",
            project="p",
            timestamp="2026-08-12T00:00:00+00:00",
            content="alpha",
            metadata={"weight": 2.0},
        ),
        "plain": TraceUnit(
            id="plain",
            session_id="s1",
            project="p",
            timestamp="2026-08-12T00:00:00+00:00",
            content="beta",
        ),
    }
    # Paper-faithful default: metadata weight does NOT distort ranking.
    assert calibrate_scores({"curated": 1.0, "plain": 0.9}, unit_map) == {
        "curated": 1.0,
        "plain": 0.9,
    }
    # Legacy agentmemory-compat mode restores the ×weight boost.
    boosted = calibrate_scores(
        {"curated": 1.0, "plain": 0.9},
        unit_map,
        use_weight=True,
    )
    assert boosted["curated"] == 2.0
    assert boosted["plain"] == 0.9


def test_dual_view_uses_entity_alignment(tmp_path, monkeypatch, fake_embedder) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(
        store,
        content="OpenVINO CPU embedding path on Intel laptop",
        session_id="s1",
        project="demo",
    )
    observe(store, content="git commit skill documentation only", session_id="s1", project="demo")

    graph_store = GraphStore(root=tmp_path)
    indexer = ProjectIndexer(store=store, graph_store=graph_store)
    stats = indexer.rebuild("demo")
    assert stats.entity_vectors is not None

    from mmem.retrieval.dual_view import DualViewRetriever

    retriever = DualViewRetriever(store, graph_store=graph_store, indexer=indexer)
    alignment = retriever._entity_alignment("openvino cpu", build_query_profile("openvino cpu"), "demo")
    assert alignment

    hits = retriever.recall("openvino cpu", project="demo", limit=3)
    assert hits
    assert any("OpenVINO" in hit.unit.content for hit in hits)
