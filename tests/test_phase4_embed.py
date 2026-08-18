from __future__ import annotations

import json

import pytest

from mmem.config import DEFAULT_EMBED_MODEL_REVISION, dense_seed_in_retrieval, embed_model, embed_model_revision
from mmem.embed import HashEmbeddingBackend, cosine_similarity, reset_embedder
from mmem.embed.factory import create_embedder
from mmem.index import DenseStore, ProjectIndexer
from mmem.ingest import observe
from mmem.retrieval.dense import merge_seed_scores
from mmem.retrieval.dual_view import DualViewRetriever
from mmem.store import TraceStore
from mmem.substrate import GraphStore


@pytest.fixture(autouse=True)
def _reset_embedder() -> None:
    reset_embedder()


def test_embed_model_default_is_pinned_openvino_bge_m3(monkeypatch) -> None:
    monkeypatch.delenv("MMEM_EMBED_MODEL", raising=False)
    monkeypatch.delenv("MMEM_EMBED_MODEL_REVISION", raising=False)
    monkeypatch.delenv("MMEM_OV_MODEL_REVISION", raising=False)
    assert embed_model() == "xuanthanh318/bge-m3-int4-asym-g64-openvino"
    assert embed_model_revision() == DEFAULT_EMBED_MODEL_REVISION


def test_embed_model_override_wins(monkeypatch) -> None:
    monkeypatch.setenv("MMEM_EMBED_MODEL", "intfloat/multilingual-e5-small")
    assert embed_model() == "intfloat/multilingual-e5-small"
    assert embed_model_revision() == ""


def test_embed_model_revision_override_wins(monkeypatch) -> None:
    monkeypatch.setenv("MMEM_EMBED_MODEL", "custom/model")
    monkeypatch.setenv("MMEM_EMBED_MODEL_REVISION", "abc123")
    assert embed_model_revision() == "abc123"


def test_dense_seed_on_for_auto_backend(monkeypatch) -> None:
    # Design flaw #6: "auto" resolves to a real embedder when available, so the
    # dense seed must be enabled by default instead of silently off.
    monkeypatch.delenv("MMEM_DENSE_SEED", raising=False)
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "auto")
    assert dense_seed_in_retrieval() is True
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "sentence-transformers")
    assert dense_seed_in_retrieval() is True


def test_dense_seed_off_for_hash_and_explicit_override(monkeypatch) -> None:
    monkeypatch.delenv("MMEM_DENSE_SEED", raising=False)
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    assert dense_seed_in_retrieval() is False
    monkeypatch.setenv("MMEM_DENSE_SEED", "0")
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "auto")
    assert dense_seed_in_retrieval() is False


def test_hash_embedder_is_deterministic() -> None:
    backend = HashEmbeddingBackend()
    first = backend.embed(["OpenVINO Intel laptop embedding"])
    second = backend.embed(["OpenVINO Intel laptop embedding"])
    assert first == second
    assert len(first[0]) == backend.dimension


def test_cosine_similarity_prefers_related_text() -> None:
    backend = HashEmbeddingBackend()
    query, related, unrelated = backend.embed(
        [
            "OpenVINO Intel laptop embedding",
            "OpenVINO path on Intel CPU laptop",
            "git commit skill documentation",
        ]
    )
    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)


def test_dense_store_build_and_score(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    store = TraceStore(root=tmp_path)
    observe(store, content="OpenVINO Intel laptop embedding path", session_id="s1", project="demo")
    observe(store, content="git commit skill documentation", session_id="s1", project="demo")

    dense = DenseStore(root=tmp_path)
    units = store.load_units(project="demo")
    meta = dense.build("demo", units)
    assert meta.vectors == 2
    assert meta.backend == "hash"
    assert dense.has_index("demo")

    scores = dense.score("OpenVINO Intel", project="demo")
    assert scores
    top_id = max(scores.items(), key=lambda item: item[1])[0]
    unit = next(unit for unit in units if unit.id == top_id)
    assert "OpenVINO" in unit.content


def test_dense_store_score_skips_stale_index(tmp_path, monkeypatch) -> None:
    # A model switch leaves the stored vectors incompatible with the current
    # embedder; scoring must return {} instead of silent ~zero similarities.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    store = TraceStore(root=tmp_path)
    observe(store, content="OpenVINO Intel laptop embedding path", session_id="s1", project="demo")

    dense = DenseStore(root=tmp_path)
    dense.build("demo", store.load_units(project="demo"))
    assert dense.score("OpenVINO Intel", project="demo")

    meta = dense.load_meta("demo")
    assert meta is not None
    meta.model = "other-v1"
    dense._meta_path("demo").write_text(
        json.dumps(meta.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    assert dense.score("OpenVINO Intel", project="demo") == {}


def test_ov_config_knobs(monkeypatch) -> None:
    from mmem.config import ov_cache_dir, ov_int4_enabled, ov_int8_enabled

    monkeypatch.delenv("MMEM_OV_INT8", raising=False)
    assert ov_int8_enabled() is True
    monkeypatch.setenv("MMEM_OV_INT8", "0")
    assert ov_int8_enabled() is False

    # INT4 is the default quant mode; MMEM_OV_INT4=0 opts back to INT8.
    monkeypatch.delenv("MMEM_OV_INT4", raising=False)
    assert ov_int4_enabled() is True
    monkeypatch.setenv("MMEM_OV_INT4", "0")
    assert ov_int4_enabled() is False

    monkeypatch.delenv("MMEM_OV_CACHE", raising=False)
    assert ov_cache_dir() == ".cache/ov"
    monkeypatch.setenv("MMEM_OV_CACHE", "C:/tmp/ov")
    assert ov_cache_dir() == "C:/tmp/ov"


def test_ov_pooling_mode_reads_model_config(tmp_path, monkeypatch) -> None:
    import json

    import huggingface_hub

    from mmem.embed.sentence_transformers_backend import _pooling_mode

    (tmp_path / "1_Pooling").mkdir(parents=True)
    (tmp_path / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda model_name, local_files_only=False: str(tmp_path),
    )
    assert _pooling_mode("fake-model") == "cls"

    (tmp_path / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True}),
        encoding="utf-8",
    )
    assert _pooling_mode("fake-model") == "mean"


def test_ov_device_knob(monkeypatch) -> None:
    from mmem.config import ov_device

    # GPU is the default device; CPU is the safe fallback for long batch runs.
    monkeypatch.delenv("MMEM_OV_DEVICE", raising=False)
    assert ov_device() == "GPU"
    monkeypatch.setenv("MMEM_OV_DEVICE", "GPU")
    assert ov_device() == "GPU"
    monkeypatch.setenv("MMEM_OV_DEVICE", "CPU")
    assert ov_device() == "CPU"
    monkeypatch.setenv("MMEM_OV_DEVICE", "AUTO")
    assert ov_device() == "AUTO"


def test_auto_prefers_cached_openvino_int8(monkeypatch) -> None:
    # With a cached OpenVINO INT8 export, the default `auto` backend must pick
    # it (fast, quantized, GPU-capable) instead of loading fp32
    # sentence-transformers. Model-independent: both backends are mocked.
    import mmem.embed.factory as factory

    monkeypatch.setenv("MMEM_EMBED_BACKEND", "auto")
    monkeypatch.setenv("MMEM_USE_OPENVINO", "0")
    monkeypatch.setattr(factory, "_ov_cache_available", lambda: True)

    sentinel = object()

    def fake_openvino():
        return sentinel

    def fake_st():
        raise AssertionError("auto should prefer the cached OpenVINO export")

    monkeypatch.setattr(
        "mmem.embed.sentence_transformers_backend.create_openvino_backend",
        fake_openvino,
    )
    monkeypatch.setattr(
        "mmem.embed.sentence_transformers_backend.create_sentence_transformers_backend",
        fake_st,
    )
    assert factory.create_embedder() is sentinel


def test_auto_falls_back_without_ov_cache(monkeypatch) -> None:
    import mmem.embed.factory as factory

    monkeypatch.setenv("MMEM_EMBED_BACKEND", "auto")
    monkeypatch.setenv("MMEM_USE_OPENVINO", "0")
    monkeypatch.setattr(factory, "_ov_cache_available", lambda: False)

    sentinel = object()

    def fake_st():
        return sentinel

    monkeypatch.setattr(
        "mmem.embed.sentence_transformers_backend.create_sentence_transformers_backend",
        fake_st,
    )
    assert factory.create_embedder() is sentinel


def test_explicit_openvino_does_not_silently_fall_back_to_hash(monkeypatch) -> None:
    import mmem.embed.sentence_transformers_backend as backend_module

    monkeypatch.setenv("MMEM_EMBED_BACKEND", "openvino")

    def fail_openvino():
        raise RuntimeError("model artifact unavailable")

    monkeypatch.setattr(backend_module, "create_openvino_backend", fail_openvino)
    with pytest.raises(RuntimeError, match="model artifact unavailable"):
        create_embedder()


def test_merge_seed_scores_combines_lexical_and_dense() -> None:
    merged = merge_seed_scores({"a": 1.0}, {"b": 1.0}, weights=[1.0, 1.0])
    assert merged["a"] > 0
    assert merged["b"] > 0


def test_dual_view_uses_dense_index(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    monkeypatch.setenv("MMEM_DENSE_SEED", "1")
    store = TraceStore(root=tmp_path)
    observe(store, content="PageRank dual-view hierarchy retrieval blueprint", session_id="s1", project="demo")
    observe(store, content="Unrelated README formatting only", session_id="s1", project="demo")

    graph_store = GraphStore(root=tmp_path)
    indexer = ProjectIndexer(store=store, graph_store=graph_store)
    indexer.rebuild("demo")

    retriever = DualViewRetriever(store, graph_store=graph_store, indexer=indexer)
    hits = retriever.recall("PageRank hierarchy retrieval", project="demo", limit=3)
    assert hits
    assert any("PageRank" in hit.unit.content for hit in hits)

    explanation = retriever.explain("PageRank hierarchy retrieval", project="demo")
    assert explanation.dense_top


def test_create_embedder_defaults_to_hash_without_ml_deps(monkeypatch) -> None:
    # The suite pins MMEM_EMBED_BACKEND=hash via conftest, but this test checks
    # the fallback: with "auto" and no sentence-transformers available, the
    # factory must return the hash backend. Simulate the missing dependency
    # instead of relying on the host environment.
    import builtins

    monkeypatch.setenv("MMEM_EMBED_BACKEND", "auto")
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "mmem.embed.sentence_transformers_backend":
            raise ImportError("sentence-transformers not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from mmem.embed.factory import create_embedder

    embedder = create_embedder()
    assert embedder.name == "hash"
