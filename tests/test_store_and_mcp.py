import json
from pathlib import Path

import pytest

from mmem.ingest import observe
from mmem.models import TraceUnit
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


def test_project_generation_is_durable_across_store_instances(store: TraceStore) -> None:
    assert store.project_generation("demo") == (("demo", 0),)
    unit = store.append(TraceUnit.create(session_id="s1", project="demo", content="one"))
    first_generation = store.project_generation("demo")
    assert first_generation == (("demo", 1),)
    assert store.project_content_generation("demo") == (("demo", 1),)

    other = TraceStore(root=store.root)
    other.append(TraceUnit.create(session_id="s2", project="demo", content="two"))
    assert store.project_generation("demo") == (("demo", 2),)
    assert store.project_content_generation("demo") == (("demo", 2),)
    other.set_status(unit.id, "demo", "invalid", reason="test generation")
    assert store.project_generation("demo") == (("demo", 3),)
    assert store.project_content_generation("demo") == (("demo", 2),)


def test_session_less_append_never_surfaces_as_session(store: TraceStore) -> None:
    """Units appended without a session (session_id="") land in the per-project
    no-session file, keep a working seq, and are hidden from list_sessions."""
    a = observe(store, content="session-less unit one", session_id="", project="demo")
    b = observe(store, content="session-less unit two", session_id="", project="demo")
    assert (store.root / "projects" / "demo" / "traces" / "no-session.jsonl").exists()

    loaded = [u for u in store.load_units(project="demo") if u.session_id == ""]
    assert {u.id for u in loaded} == {a.id, b.id}
    assert [u.seq for u in loaded] == [0, 1], "seq must keep incrementing per project"

    sessions = store.list_sessions(project="demo")
    assert sessions == [], "session-less bookkeeping row must not surface"


def test_append_patches_units_cache_without_reparse(store: TraceStore, monkeypatch) -> None:
    # Phase 5B perf: after the first load populates the cache, an append must
    # patch the cache instead of forcing load_units to re-parse the corpus.
    store.append(TraceUnit.create(session_id="s1", project="demo", content="first"))
    store.load_units(project="demo")

    def boom(*args, **kwargs):
        raise AssertionError("load_units re-parsed trace files after append")

    monkeypatch.setattr(TraceUnit, "from_dict", staticmethod(boom))

    store.append(TraceUnit.create(session_id="s1", project="demo", content="second"))
    units = store.load_units(project="demo")
    assert [u.content for u in units] == ["first", "second"]


def test_units_cache_keeps_file_sorted_order_across_new_sessions(store: TraceStore) -> None:
    # A new session file that sorts BEFORE existing ones must still be returned
    # in file-sorted order (not blindly appended at the end of the list).
    store.append(TraceUnit.create(session_id="z-session", project="demo", content="z"))
    store.load_units(project="demo")
    store.append(TraceUnit.create(session_id="a-session", project="demo", content="a"))
    assert [u.content for u in store.load_units(project="demo")] == ["a", "z"]


def test_units_cache_reparses_on_external_file_change(store: TraceStore, tmp_path) -> None:
    # Another process appends straight to the trace file (bypassing this
    # store's API): the cached signature no longer matches, so load_units must
    # fall back to a full re-parse and see the external unit — never a stale
    # or poisoned cache.
    store.append(TraceUnit.create(session_id="s1", project="demo", content="first"))
    store.load_units(project="demo")
    trace = tmp_path / "projects" / "demo" / "traces" / "s1.jsonl"
    with trace.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                TraceUnit.create(session_id="s1", project="demo", content="external").to_dict(),
                ensure_ascii=False,
            )
            + "\n"
        )
    assert [u.content for u in store.load_units(project="demo")] == ["first", "external"]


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


def test_observe_trace_auto_maintains_index(tmp_path, monkeypatch) -> None:
    # Item 2: observing must keep graph/hierarchy/dense fresh so dual-view
    # retrieval never silently falls back to BM25.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    service = MemoryService(TraceStore(root=tmp_path))
    service.observe_trace(
        content="Zero-Mem PageRank graph in auth.py",
        session_id="s1",
        project="demo",
    )
    assert (tmp_path / "projects" / "demo" / "hierarchy.json").exists()
    payload = json.loads(service.explain(query="PageRank", project="demo"))
    assert payload["indexed"] is True
    assert payload["stale"] is False
    assert payload["indexed_units"] == payload["units"] == 1


def test_observe_trace_auto_index_can_be_disabled(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_AUTO_INDEX", "0")
    service = MemoryService(TraceStore(root=tmp_path))
    service.observe_trace(content="hello world", session_id="s1", project="demo")
    assert not (tmp_path / "projects" / "demo" / "hierarchy.json").exists()


def test_index_lands_under_store_root_not_data_dir(tmp_path, monkeypatch) -> None:
    # Item 2/3 (split-brain): ProjectIndexer must share the store's root, so
    # graph.db and hierarchy.json live in the same directory even when
    # MMEM_DATA_DIR differs from the injected store root.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path / "env-data"))
    store = TraceStore(root=tmp_path)
    service = MemoryService(store)
    service.observe_trace(content="PageRank in auth.py", session_id="s1", project="demo")
    assert (tmp_path / "projects" / "demo" / "hierarchy.json").exists()
    assert (tmp_path / "graph.db").exists()
    assert not (tmp_path / "env-data" / "projects" / "demo" / "hierarchy.json").exists()


def test_mcp_create_server_injects_service() -> None:
    from mmem.mcp.server import create_server

    calls: list[str] = []

    class FakeService:
        def observe_trace(self, **kwargs: object) -> str:
            calls.append("observe")
            return "obs-1"

        def recall(self, query: str, **kwargs: object) -> str:
            calls.append("recall")
            return query

    server = create_server(FakeService())  # type: ignore[arg-type]
    tool_names = [tool.name for tool in server._tool_manager.list_tools()]
    assert "memory_observe" in tool_names
    assert "memory_recall" in tool_names
    assert "zeromem_explain" in tool_names
    assert calls == []  # no module-level service was constructed at import


def test_mcp_write_tools_persist_observe_and_curated_save(store: TraceStore) -> None:
    server = _make_mcp_server(store)

    observed = json.loads(
        _call_tool_text(
            server,
            "memory_observe",
            {
                "content": "Cursor hook observed a successful pytest run",
                "project": "demo",
                "session_id": "mcp-session",
                "hook_type": "post_tool_use",
                "metadata_json": json.dumps({"tool_name": "Shell", "exit_code": 0}),
            },
        )
    )
    saved = json.loads(
        _call_tool_text(
            server,
            "memory_save",
            {
                "content": "Use MCP memory_save for curated architectural decisions",
                "project": "demo",
                "session_id": "mcp-session",
                "type": "architecture",
                "concepts": "mcp, hooks",
            },
        )
    )

    assert observed["observation_id"]
    assert saved["observation_id"]
    units = {unit.id: unit for unit in store.load_units(project="demo")}
    assert units[observed["observation_id"]].hook_type == "post_tool_use"
    assert units[saved["observation_id"]].source_type == "curated"
    assert units[saved["observation_id"]].metadata["memory_type"] == "architecture"


def test_mcp_tool_schemas_are_object_roots_and_deterministic(store: TraceStore) -> None:
    server = _make_mcp_server(store)
    tools = server._tool_manager.list_tools()
    names = [tool.name for tool in tools]
    assert names == sorted(names)
    assert all(tool.parameters.get("type") == "object" for tool in tools)


# ---------------- JIT curation prompt (replaces curate-on-recall skill) ----------------

def _call_tool_text(server, name: str, arguments: dict) -> str:
    """Invoke an MCP tool through the real call path and return its text."""
    import asyncio

    result = asyncio.run(server.call_tool(name, arguments))
    return result.content[0].text


def _make_mcp_server(store: TraceStore):
    from mmem.mcp.server import create_server

    return create_server(MemoryService(store))


def test_mcp_recall_jit_prompt_attached_when_hits_exist(store: TraceStore) -> None:
    service = MemoryService(store)
    service.observe_trace(content="JWT auth rotates keys in auth.py", session_id="s1",
                          project="demo")
    server = _make_mcp_server(store)

    text = _call_tool_text(server, "memory_recall", {"query": "JWT auth", "project": "demo"})
    assert "JWT auth rotates keys" in text  # evidence intact
    assert "<action_instructions>" in text
    assert "memory_invalidate" in text
    assert "memory_save" in text
    assert "Read-only task" in text  # read-only agents must flag curation-worthy ids to the parent
    assert text.index("JWT auth rotates keys") < text.index("<action_instructions>")  # data first, instruction after


def test_mcp_recall_jit_prompt_absent_on_empty_result(store: TraceStore) -> None:
    server = _make_mcp_server(store)
    text = _call_tool_text(server, "memory_recall", {"query": "nothing here", "project": "demo"})
    assert text == "No matching observations found."
    assert "<action_instructions>" not in text


def test_mcp_smart_search_jit_prompt_attached_when_hits_exist(store: TraceStore) -> None:
    service = MemoryService(store)
    service.observe_trace(content="API endpoint login rate limit 429", session_id="s1",
                          project="demo")
    server = _make_mcp_server(store)

    text = _call_tool_text(server, "memory_smart_search",
                           {"query": "rate limit", "project": "demo"})
    assert "API endpoint login rate limit" in text
    assert "<action_instructions>" in text


def test_mcp_recall_jit_prompt_covers_all_formats_with_hits(store: TraceStore) -> None:
    service = MemoryService(store)
    service.observe_trace(content="deploy pipeline green on main", session_id="s1",
                          project="demo")
    server = _make_mcp_server(store)

    for fmt in ("full", "compact", "narrative"):
        text = _call_tool_text(server, "memory_recall",
                               {"query": "deploy", "project": "demo", "format": fmt})
        assert "deploy pipeline green" in text, fmt
        assert "<action_instructions>" in text, fmt
