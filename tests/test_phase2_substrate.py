import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from mmem.hierarchy import build_hierarchy
from mmem.index import ProjectIndexer
from mmem.ingest import observe
from mmem.models import TraceUnit
from mmem.store import TraceStore
from mmem.substrate import GraphStore, extract_entities
from mmem.substrate.ner import ner_mode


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


def test_ner_mode_defaults_to_hybrid_and_validates_env(monkeypatch) -> None:
    monkeypatch.delenv("MMEM_NER", raising=False)
    assert ner_mode() == "hybrid"
    monkeypatch.setenv("MMEM_NER", "regex")
    assert ner_mode() == "regex"
    monkeypatch.setenv("MMEM_NER", "bogus")
    assert ner_mode() == "hybrid"


def test_hybrid_mode_keeps_regex_entities_regardless_of_spacy() -> None:
    # The regex half of the union is deterministic and model-independent, so
    # hybrid must always surface identifiers even when no spaCy model exists.
    entities = extract_entities("Use JWT in auth.py for OpenVINO path", mode="hybrid")
    assert "JWT" in entities
    assert any("auth.py" in entity for entity in entities)
    assert any("OpenVINO" in entity for entity in entities)


def test_spacy_mode_falls_back_to_regex_when_no_entities(monkeypatch) -> None:
    import mmem.substrate.ner as ner_module

    monkeypatch.setattr(ner_module, "_spacy_entities", lambda text: [])
    entities = extract_entities("Use JWT in auth.py for OpenVINO path", mode="spacy")
    assert "JWT" in entities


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


def test_cross_project_rebuild_does_not_collide_entity_ids(tmp_path, monkeypatch) -> None:
    # Bug: entity ids were name-derived (`ent:{normalized}`) with a global PK,
    # so rebuilding a second project that shares entity names with an already
    # indexed one raised "UNIQUE constraint failed: entities.id" (e.g. clims
    # vs mmem both extracting bash-command fragments). Ids must be
    # project-scoped: `ent:{project}:{normalized}`.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    shared = "CLIMS migration plan uses PageRank in auth.py"
    observe(store, content=shared, session_id="s1", project="alpha", hook_type="user_prompt")
    observe(store, content=shared, session_id="s1", project="beta", hook_type="user_prompt")

    graph = GraphStore(root=tmp_path)
    alpha_units = store.load_units(project="alpha")
    beta_units = store.load_units(project="beta")

    stats_alpha = graph.build_from_units("alpha", alpha_units)  # must not raise
    stats_beta = graph.build_from_units("beta", beta_units)  # must not raise (was: IntegrityError)

    assert stats_alpha.entities >= 1
    assert stats_beta.entities >= 1

    # Each project keeps its own entities; ids are project-scoped.
    alpha_snapshot = graph.load_snapshot("alpha")
    beta_snapshot = graph.load_snapshot("beta")
    alpha_names = set(alpha_snapshot.entities.values())
    beta_names = set(beta_snapshot.entities.values())
    assert alpha_names == beta_names  # same entity names extracted from identical content
    assert all(entity_id.startswith("ent:alpha:") for entity_id in alpha_snapshot.entities)
    assert all(entity_id.startswith("ent:beta:") for entity_id in beta_snapshot.entities)
    assert set(alpha_snapshot.entities).isdisjoint(set(beta_snapshot.entities))

    # Incremental append after a foreign project indexed the same names must
    # also be idempotent and collision-free.
    stats_append = graph.append_units("alpha", alpha_units, known_context_ids=set(alpha_snapshot.adjacency.keys()))
    assert stats_append.entities >= 1


def test_append_units_patches_live_snapshot_without_reload(tmp_path, monkeypatch) -> None:
    # Phase 5B perf: after append_units(), load_snapshot must return the same
    # in-memory object (patched) — no full graph re-read from sqlite — and the
    # patched snapshot must agree with what a fresh process would read.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="Zero-Mem uses PageRank in auth.py", session_id="s1", project="demo", hook_type="user_prompt")
    graph = GraphStore(root=tmp_path)
    graph.build_from_units("demo", store.load_units(project="demo"))
    snap_before = graph.load_snapshot("demo")  # establishes the live snapshot
    known = set(snap_before.entity_context)

    observe(store, content="GammaDelta propagates through graph.py", session_id="s1", project="demo", hook_type="assistant_response")
    graph.append_units("demo", store.load_units(project="demo"), known_context_ids=known)

    snap_after = graph.load_snapshot("demo")
    assert snap_after is snap_before, "append_units must patch, not reload, the snapshot"
    units = store.load_units(project="demo")
    assert any("gammadelta" in entity_id for entity_id in snap_after.entities)
    assert units[-1].id in snap_after.entity_context
    assert units[-1].id in snap_after.adjacency.get(units[-2].id, [])

    # A fresh process (new GraphStore) reads the same state from sqlite.
    fresh = GraphStore(root=tmp_path)
    fresh_snap = fresh.load_snapshot("demo")
    assert fresh_snap.entities == snap_after.entities
    assert set(fresh_snap.entity_context) == set(snap_after.entity_context)
    assert fresh_snap.adjacency == snap_after.adjacency


def test_build_from_units_invalidates_live_snapshot(tmp_path, monkeypatch) -> None:
    # A full rebuild changes the graph wholesale; the next load_snapshot must
    # re-read from sqlite instead of returning a stale patched copy.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="AlphaBeta in module_a.py", session_id="s1", project="demo", hook_type="user_prompt")
    graph = GraphStore(root=tmp_path)
    graph.build_from_units("demo", store.load_units(project="demo"))
    first = graph.load_snapshot("demo")

    store.append(TraceUnit.create(session_id="s1", project="demo", content="GammaDelta replaced module_a.py"))
    graph.append_units("demo", store.load_units(project="demo"), known_context_ids=set(first.entity_context))
    patched = graph.load_snapshot("demo")
    assert patched is first

    graph.build_from_units("demo", store.load_units(project="demo"))
    rebuilt = graph.load_snapshot("demo")
    assert rebuilt is not first, "full rebuild must invalidate the patched snapshot"
    assert rebuilt is not patched
    # The rebuild re-reads the whole corpus: the new unit's entity is there and
    # a fresh process sees the identical state from sqlite.
    assert any("gammadelta" in entity_id for entity_id in rebuilt.entities)
    fresh = GraphStore(root=tmp_path)
    assert fresh.load_snapshot("demo").entities == rebuilt.entities


def test_graph_excludes_tool_envelopes_and_session_events(tmp_path, monkeypatch) -> None:
    # Tool-call envelopes ("[bash] args=...", "[bash] FAILED args=...") and
    # session bookkeeping are noise for the graph: no NER, no context nodes,
    # and adjacency skips them (conversation turns stay connected).
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="Zero-Mem PageRank in auth.py", session_id="s1", project="demo", hook_type="user_prompt")
    observe(store, content='[bash] args={"command": "taskkill //pid 12345"}', session_id="s1", project="demo")
    observe(store, content="PageRank refinement in graph.py", session_id="s1", project="demo", hook_type="assistant_response")
    observe(store, content="[bash] FAILED args={\"command\": \"rm -rf /tmp/x\"}", session_id="s1", project="demo")
    observe(store, content="[reasonix session start]", session_id="s1", project="demo")

    graph = GraphStore(root=tmp_path)
    graph.build_from_units("demo", store.load_units(project="demo"))
    snap = graph.load_snapshot("demo")
    units = store.load_units(project="demo")
    conv = [u for u in units if not u.content.startswith("[")]
    noise = [u for u in units if u.content.startswith("[")]
    assert len(conv) == 2 and len(noise) == 3

    # conversation-only contexts; no entities born from envelope/session text
    assert {u.id for u in conv} == set(snap.entity_context)
    for u in noise:
        assert u.id not in snap.entity_context
        assert u.id not in snap.adjacency
    assert not any("taskkill" in eid or "pid12345" in eid or "rm -rf" in eid for eid in snap.entities)
    # adjacency connects the two conversation turns directly (envelope skipped)
    assert conv[1].id in snap.adjacency.get(conv[0].id, [])


def test_graph_filter_append_units_matches_build(tmp_path, monkeypatch) -> None:
    # Incremental append_units applies the same filter as build_from_units and
    # stays byte-identical to what a fresh process reads from sqlite.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="OpenVINO uses PageRank in auth.py", session_id="s1", project="demo", hook_type="user_prompt")
    graph = GraphStore(root=tmp_path)
    graph.build_from_units("demo", store.load_units(project="demo"))
    snap = graph.load_snapshot("demo")
    known = set(snap.entity_context)

    observe(store, content='[edit_file] args={"path": "D:/x.py"}', session_id="s1", project="demo")
    observe(store, content="GammaDelta inference on GPU", session_id="s1", project="demo", hook_type="assistant_response")
    graph.append_units("demo", store.load_units(project="demo"), known_context_ids=known)

    snap2 = graph.load_snapshot("demo")
    units = store.load_units(project="demo")
    conv = [u for u in units if not u.content.startswith("[")]
    env = [u for u in units if u.content.startswith("[")]
    assert {u.id for u in conv} == set(snap2.entity_context)
    assert env[0].id not in snap2.entity_context
    assert any("gammadelta" in eid for eid in snap2.entities)
    assert conv[-1].id in snap2.adjacency.get(conv[-2].id, [])

    fresh = GraphStore(root=tmp_path)
    fresh_snap = fresh.load_snapshot("demo")
    assert fresh_snap.entities == snap2.entities
    assert fresh_snap.entity_context == snap2.entity_context
    assert fresh_snap.adjacency == snap2.adjacency


def test_envelope_between_known_units_stays_incremental(tmp_path, monkeypatch) -> None:
    # Regression: with the graph filter, envelopes never join known_contexts,
    # so a stale envelope sorting between known conversation units used to trip
    # the mid-session check -> full graph rebuild on EVERY update (~5s/batch).
    # Envelopes are not graph units, so they must be skipped by that check.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    indexer = ProjectIndexer(store=store, graph_store=GraphStore(root=tmp_path))
    observe(store, content="OpenVINO uses PageRank in auth.py", session_id="s1", project="demo", hook_type="user_prompt")
    indexer.update("demo", keep_dense_backend=True)

    observe(store, content='[bash] args={"command": "cd /tmp && ls"}', session_id="s1", project="demo")
    observe(store, content="GammaDelta refined in graph.py", session_id="s1", project="demo", hook_type="assistant_response")

    def boom(*args, **kwargs):
        raise AssertionError("update() fell back to a full graph rebuild")

    monkeypatch.setattr(GraphStore, "build_from_units", boom)
    indexer.update("demo", keep_dense_backend=True)

    snap = indexer.graph_store.load_snapshot("demo")
    units = store.load_units(project="demo")
    conv = [u for u in units if not u.content.startswith("[")]
    assert {u.id for u in conv} == set(snap.entity_context)
    assert conv[-1].id in snap.adjacency.get(conv[-2].id, [])


def test_same_timestamp_units_keep_insertion_order_not_uuid_order(tmp_path, monkeypatch) -> None:    # Bug 3: units with identical timestamps (transcript imports) were sorted by
    # uuid4 hex, scrambling turn/episode/adjacency order. The per-session
    # ordinal must win.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    stamp = "2026-08-12T10:00:00+00:00"
    ids = ["zzz", "aaa", "mmm"]  # ids deliberately sort opposite to insertion
    for unit_id, content in zip(ids, ["first prompt", "second prompt", "third prompt"], strict=False):
        store.append(
            _unit(
                unit_id=unit_id,
                session_id="s1",
                project="demo",
                timestamp=stamp,
                content=content,
                hook_type="user_prompt",
            )
        )

    loaded = store.load_units(project="demo")
    assert [unit.seq for unit in loaded] == [0, 1, 2]

    hierarchy = build_hierarchy(loaded)
    assert [turn.unit_ids for turn in hierarchy.turns] == [["zzz"], ["aaa"], ["mmm"]]

    graph = GraphStore(root=tmp_path)
    graph.build_from_units("demo", loaded)
    snapshot = graph.load_snapshot("demo")
    assert snapshot.adjacency["zzz"] == ["aaa"]
    assert snapshot.adjacency["aaa"] == ["mmm"]


def test_load_units_backfills_seq_from_line_order_for_legacy_records(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    stamp = "2026-08-12T10:00:00+00:00"
    lines = [
        {
            "id": uuid4().hex,
            "session_id": "s1",
            "project": "demo",
            "timestamp": stamp,
            "content": f"msg {index}",
            "hook_type": "observation",
            "source_type": "observation",
            "metadata": {},
        }
        for index in range(3)
    ]
    trace_dir = tmp_path / "projects" / "demo" / "traces"
    trace_dir.mkdir(parents=True)
    (trace_dir / "s1.jsonl").write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n",
        encoding="utf-8",
    )

    loaded = store.load_units(project="demo")
    assert [unit.seq for unit in loaded] == [0, 1, 2]
    assert [unit.content for unit in loaded] == ["msg 0", "msg 1", "msg 2"]
