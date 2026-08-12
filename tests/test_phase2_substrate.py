from datetime import datetime, timedelta, timezone

from mmem.hierarchy import build_hierarchy
from mmem.index import ProjectIndexer
from mmem.ingest import observe
from mmem.models import TraceUnit
from mmem.store import TraceStore
from mmem.substrate import GraphStore, extract_entities


def _unit(
    *,
    unit_id: str,
    session_id: str,
    project: str,
    timestamp: str,
    content: str,
    hook_type: str,
) -> TraceUnit:
    return TraceUnit(
        id=unit_id,
        session_id=session_id,
        project=project,
        timestamp=timestamp,
        content=content,
        hook_type=hook_type,
    )


def test_extract_entities_fallback_finds_file_and_acronym() -> None:
    entities = extract_entities("Use JWT in auth.py for OpenVINO path", use_spacy=False)
    assert "JWT" in entities
    assert any("auth.py" in entity for entity in entities)


def test_build_hierarchy_groups_turns_and_episodes(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    base = datetime(2026, 8, 12, 10, 0, tzinfo=timezone.utc)
    units = [
        _unit(
            unit_id="u1",
            session_id="s1",
            project="demo",
            timestamp=base.isoformat(),
            content="start task",
            hook_type="user_prompt",
        ),
        _unit(
            unit_id="u2",
            session_id="s1",
            project="demo",
            timestamp=(base + timedelta(minutes=1)).isoformat(),
            content='{"tool_name":"Read"}',
            hook_type="tool_use",
        ),
        _unit(
            unit_id="u3",
            session_id="s1",
            project="demo",
            timestamp=(base + timedelta(minutes=40)).isoformat(),
            content="next task after gap",
            hook_type="user_prompt",
        ),
    ]
    hierarchy = build_hierarchy(units)
    assert len(hierarchy.turns) == 2
    assert hierarchy.turns[0].unit_ids == ["u1", "u2"]
    assert len(hierarchy.episodes) == 2
    assert hierarchy.local_spans[hierarchy.turns[0].id] == ["u1", "u2", "u3"]


def test_project_indexer_builds_graph_and_hierarchy_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="Zero-Mem uses PageRank in auth.py", session_id="s1", project="demo", hook_type="user_prompt")
    observe(store, content="OpenVINO embedding on Intel laptop", session_id="s1", project="demo", hook_type="assistant_response")

    indexer = ProjectIndexer(store=store, graph_store=GraphStore(root=tmp_path))
    stats = indexer.rebuild("demo")
    assert stats.units == 2
    assert stats.graph.entities >= 1
    assert stats.turns >= 1
    assert (tmp_path / "projects" / "demo" / "hierarchy.json").exists()

    explain = indexer.explain("demo", query="PageRank")
    assert explain["indexed"] is True
    assert explain["graph"]["entities"] >= 1
    assert explain["hierarchy"]["turns"] >= 1
