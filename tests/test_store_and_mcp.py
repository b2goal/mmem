import json
from pathlib import Path

import pytest

from mmem.ingest import observe
from mmem.retrieval import Bm25Retriever
from mmem.services import MemoryService, TOOL_NAMES
from mmem.store import TraceStore


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TraceStore:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    return TraceStore(root=tmp_path)


def test_trace_store_append_and_list_sessions(store: TraceStore) -> None:
    unit = observe(
        store,
        content="Use JWT for authentication in auth.py",
        session_id="s1",
        project="demo",
    )
    sessions = store.list_sessions(project="demo")
    assert len(sessions) == 1
    assert sessions[0].session_id == "s1"
    assert sessions[0].observation_count == 1
    loaded = store.load_units(project="demo")
    assert len(loaded) == 1
    assert loaded[0].id == unit.id
    assert loaded[0].seq == 0


def test_path_traversal_in_project_and_session_is_neutralized(store: TraceStore) -> None:
    # Bug 1: raw project/session values must never escape the data root.
    observe(
        store,
        content="traversal probe",
        session_id="../../escape",
        project="../../outside",
    )
    # Nothing written outside the data root.
    assert not (store.root.parent / "outside").exists()
    assert not (store.root.parent / "escape.jsonl").exists()
    # The units round-trip under the sanitized names.
    units = store.load_units()
    assert len(units) == 1
    assert units[0].content == "traversal probe"
    assert units[0].project == "outside"  # project_slug sanitizes
    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].project == "outside"
    assert sessions[0].session_id == "../../escape"  # DB keeps the raw key


def test_path_traversal_project_never_writes_outside_root(tmp_path, monkeypatch) -> None:
    from mmem.config import project_slug
    from mmem.index import ProjectIndexer
    from mmem.substrate import GraphStore

    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="PageRank in auth.py", session_id="s1", project="../../outside")
    indexer = ProjectIndexer(store=store, graph_store=GraphStore(root=tmp_path))
    indexer.rebuild("outside")
    assert not (tmp_path.parent / "outside").exists()
    assert (tmp_path / "projects" / "outside" / "hierarchy.json").exists()
    assert project_slug("../../outside") == "outside"


def test_bm25_recall_returns_matching_unit(store: TraceStore) -> None:
    observe(store, content="Use JWT for authentication in auth.py", session_id="s1", project="demo")
    observe(store, content="Updated README formatting only", session_id="s1", project="demo")
    hits = Bm25Retriever(store).recall("JWT auth", project="demo", limit=5)
    assert hits
    assert "JWT" in hits[0].unit.content


def test_mcp_tool_registry_is_deterministic() -> None:
    assert TOOL_NAMES == sorted(TOOL_NAMES)
    assert "memory_recall" in TOOL_NAMES
    assert "zeromem_explain" in TOOL_NAMES


def test_memory_service_round_trip(store: TraceStore) -> None:
    service = MemoryService(store)
    observation_id = service.observe_trace(
        content="Graph routing uses PageRank",
        session_id="s2",
        project="demo",
    )
    assert observation_id

    save_id = service.save_memory(
        content="Prefer OpenVINO on Intel laptops",
        session_id="s2",
        project="demo",
        memory_type="architecture",
    )
    assert save_id

    sessions = json.loads(service.list_sessions(project="demo"))
    assert len(sessions) == 1

    recall_text = service.recall("PageRank routing", project="demo", limit=5)
    assert "PageRank" in recall_text
