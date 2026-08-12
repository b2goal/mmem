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
