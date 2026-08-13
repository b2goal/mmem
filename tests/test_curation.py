"""Phase 5B — agent-in-the-loop curation tests.

Covers the status sidecar, invalidate/reactivate, superseded chain resolution
(cycle-safe, invalid-wins), the narrow meta-observation filter, backward
compat with legacy JSONL, and stats exposure.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmem.ingest import observe
from mmem.retrieval import DualViewRetriever
from mmem.services import MemoryService, TOOL_NAMES
from mmem.store import TraceStore


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TraceStore:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    monkeypatch.setenv("MMEM_DENSE_SEED", "0")
    return TraceStore(root=tmp_path)


@pytest.fixture
def service(store: TraceStore) -> MemoryService:
    return MemoryService(store)


@pytest.fixture
def retriever(store: TraceStore) -> DualViewRetriever:
    return DualViewRetriever(store)


# ---------------- sidecar ----------------

def test_jsonl_never_contains_status_fields(store: TraceStore) -> None:
    observe(store, content="alpha unit", session_id="s1", project="demo")
    store.set_status("any-id", "demo", "invalid", reason="x")
    raw = (store.root / "projects" / "demo" / "traces" / "s1.jsonl").read_text(encoding="utf-8")
    assert "status" not in raw and "superseded_by" not in raw


def test_set_status_requires_reason_off_active(store: TraceStore) -> None:
    with pytest.raises(ValueError):
        store.set_status("x", "demo", "invalid", reason="")
    with pytest.raises(ValueError):
        store.set_status("x", "demo", "bogus", reason="r")


def test_load_units_merges_sidecar_status(store: TraceStore) -> None:
    a = observe(store, content="old fact", session_id="s1", project="demo").id
    b = observe(store, content="new fact", session_id="s1", project="demo").id
    store.set_status(a, "demo", "superseded", superseded_by=b, reason="replaced",
                     invalidated_by="tester")
    m = {u.id: u for u in store.load_units(project="demo")}
    assert m[a].status == "superseded" and m[a].superseded_by == b
    assert m[a].invalidated_by == "tester"
    assert m[b].status == "active"


def test_reactivate_preserves_audit_note(store: TraceStore) -> None:
    a = observe(store, content="fact", session_id="s1", project="demo").id
    store.set_status(a, "demo", "invalid", reason="garbage", invalidated_by="alice")
    store.reactivate(a, reason="false alarm", invalidated_by="bob")
    status = store.get_status(a)
    assert status["status"] == "active"
    assert status["superseded_by"] is None
    assert "REACTIVATED" in status["invalidated_reason"]
    assert "garbage" in status["invalidated_reason"]


def test_legacy_jsonl_without_status_loads_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate a pre-5B trace file: no status keys in the JSON.
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="legacy unit", session_id="legacy", project="demo")
    units = store.load_units(project="demo")
    assert units and units[0].status == "active"
    assert units[0].superseded_by is None


def test_status_counts_and_inactive_ids(store: TraceStore) -> None:
    a = observe(store, content="u1", session_id="s1", project="demo").id
    b = observe(store, content="u2", session_id="s1", project="demo").id
    c = observe(store, content="u3", session_id="s1", project="demo").id
    store.set_status(a, "demo", "invalid", reason="noise")
    store.set_status(b, "demo", "superseded", superseded_by=c, reason="replaced")
    assert store.status_counts("demo") == {"active": 0, "superseded": 1, "invalid": 1}
    assert store.inactive_ids("demo") == {a, b}
    assert store.inactive_ids("other") == set()


# ---------------- invalidate / reactivate via service ----------------

def test_invalidate_hides_unit_and_include_invalid_restores(service: MemoryService,
                                                            retriever: DualViewRetriever) -> None:
    a = observe(service.store, content="the api key is hunter2 secret",
                session_id="s1", project="demo").id
    observe(service.store, content="the color of the sky is blue", session_id="s1", project="demo")
    assert any(h.unit.id == a for h in retriever.recall("api key hunter2", project="demo"))
    service.invalidate(observation_id=a, reason="key rotated")
    assert not any(h.unit.id == a for h in retriever.recall("api key hunter2", project="demo"))
    assert any(h.unit.id == a for h in retriever.recall("api key hunter2", project="demo",
                                                        include_invalid=True))


def test_reactivate_restores_unit(service: MemoryService, retriever: DualViewRetriever) -> None:
    a = observe(service.store, content="banana yellow fruit", session_id="s1", project="demo").id
    service.invalidate(observation_id=a, reason="noise")
    service.reactivate(observation_id=a, reason="false alarm")
    assert any(h.unit.id == a for h in retriever.recall("banana fruit", project="demo"))


def test_invalidate_requires_reason_and_known_id(service: MemoryService) -> None:
    with pytest.raises(ValueError):
        service.invalidate(observation_id="nope", reason="")
    with pytest.raises(ValueError):
        service.invalidate(observation_id="nope", reason="reason present but id unknown")


# ---------------- superseded chain resolution ----------------

def test_supersedes_chain_resolves_with_marker(service: MemoryService,
                                               retriever: DualViewRetriever) -> None:
    a = observe(service.store, content="current auth method is JWT oldway",
                session_id="s1", project="demo").id
    b = service.save_memory(content="current auth method is OAuth2 newway",
                            session_id="s1", project="demo", supersedes=a)
    c = service.save_memory(content="current auth method is SAML newest",
                            session_id="s1", project="demo", supersedes=b)
    hits = retriever.recall("JWT oldway", project="demo")
    assert len(hits) == 1
    assert hits[0].unit.id == c
    assert hits[0].supersedes == a


def test_direct_match_on_live_unit_has_no_marker(service: MemoryService,
                                                 retriever: DualViewRetriever) -> None:
    a = observe(service.store, content="current auth method is JWT oldway",
                session_id="s1", project="demo").id
    c = service.save_memory(content="current auth method is SAML newest",
                            session_id="s1", project="demo", supersedes=a)
    hits = retriever.recall("auth method", project="demo")
    assert any(h.unit.id == c and h.supersedes is None for h in hits)


def test_superseded_cycle_returns_empty(service: MemoryService, retriever: DualViewRetriever) -> None:
    a = observe(service.store, content="cycle probe alpha token", session_id="s1", project="demo").id
    b = observe(service.store, content="cycle probe beta token", session_id="s1", project="demo").id
    service.invalidate(observation_id=a, reason="cycle", superseded_by=b)
    service.invalidate(observation_id=b, reason="cycle", superseded_by=a)
    assert retriever.recall("cycle probe alpha token", project="demo") == []


def test_invalid_wins_over_chain(service: MemoryService, retriever: DualViewRetriever) -> None:
    a = observe(service.store, content="windows driver status gpu ok", session_id="s1", project="demo").id
    b = observe(service.store, content="windows driver status gpu broken", session_id="s1", project="demo").id
    service.invalidate(observation_id=a, reason="old", superseded_by=b)
    service.invalidate(observation_id=b, reason="also wrong")
    assert retriever.recall("windows driver status gpu", project="demo") == []


def test_supersedes_reason_stored_and_shown_in_marker(service: MemoryService,
                                                      retriever: DualViewRetriever) -> None:
    a = observe(service.store, content="old plan: use JWT for auth", session_id="s1",
                project="demo").id
    b = service.save_memory(content="new plan: use OAuth2 for auth", session_id="s1",
                            project="demo", supersedes=a,
                            supersedes_reason="JWT deprecated, OAuth2 adopted")
    assert service.store.get_status(a)["invalidated_reason"] == "JWT deprecated, OAuth2 adopted"
    hits = retriever.recall("old JWT", project="demo")
    assert len(hits) == 1 and hits[0].unit.id == b and hits[0].supersedes == a
    assert hits[0].supersedes_reason == "JWT deprecated, OAuth2 adopted"
    # formatter surfaces the reason in the marker
    from mmem.formatting import format_recall_hits

    text = format_recall_hits(hits, format="compact")
    assert "JWT deprecated" in text and "superseded:" in text


def test_supersedes_reason_fallback_auto(service: MemoryService) -> None:
    a = observe(service.store, content="old milestone fact", session_id="s1",
                project="demo").id
    b = service.save_memory(content="new milestone fact", session_id="s1",
                            project="demo", supersedes=a)
    reason = service.store.get_status(a)["invalidated_reason"]
    assert reason == f"superseded by newer save {b}"


def test_narrative_format_includes_observation_id(store: TraceStore) -> None:
    u = observe(store, content="narrative probe unit", session_id="s1", project="demo")
    from mmem.formatting import format_recall_hits
    from mmem.retrieval import RecallHit

    text = format_recall_hits([RecallHit(unit=u, score=1.0)], format="narrative")
    assert f"observation_id: {u.id}" in text  # agents can curate without re-recall


def test_superseded_dominance_resolves_with_marker(service: MemoryService,
                                                   retriever: DualViewRetriever) -> None:
    # Query lexically matches the SUPERSEDED unit strongly and only a weak
    # active one -> chain resolves to the replacement with marker + reason.
    a = service.observe_trace(content="the old api endpoint is /v1/login",
                              session_id="s1", project="demo")
    b = service.save_memory(content="authentication now uses OAuth2 tokens",
                            session_id="s1", project="demo", supersedes=a,
                            supersedes_reason="v1 deprecated, OAuth2 adopted")
    service.observe_trace(content="api reference card", session_id="s1", project="demo")
    hits = retriever.recall("old api endpoint login", project="demo")
    assert len(hits) == 1 and hits[0].unit.id == b and hits[0].supersedes == a
    assert hits[0].supersedes_reason == "v1 deprecated, OAuth2 adopted"


def test_superseded_dominance_not_enough_keeps_normal_ranking(service: MemoryService,
                                                              retriever: DualViewRetriever) -> None:
    # Query matches an ACTIVE unit better than the superseded one -> normal
    # ranking (no marker), superseded stays hidden.
    a = service.observe_trace(content="the old api endpoint is /v1/login",
                              session_id="s1", project="demo")
    service.save_memory(content="authentication now uses OAuth2 tokens",
                        session_id="s1", project="demo", supersedes=a)
    d = service.observe_trace(content="api reference card", session_id="s1", project="demo")
    hits = retriever.recall("api reference", project="demo")
    assert any(h.unit.id == d for h in hits)
    assert all(h.supersedes is None for h in hits)


def test_smart_search_expand_ids_honours_status(service: MemoryService) -> None:
    a = observe(service.store, content="status of service alpha", session_id="s1", project="demo").id
    b = service.save_memory(content="status of service alpha v2", session_id="s1",
                            project="demo", supersedes=a)
    hits = json.loads(service.smart_search("nothing relevant", project="demo", expand_ids=a))
    assert b in [h["observation_id"] for h in hits]
    bad = observe(service.store, content="junk unit", session_id="s1", project="demo").id
    service.invalidate(observation_id=bad, reason="junk")
    with pytest.raises(ValueError):
        service.smart_search("x", project="demo", expand_ids=bad)


# ---------------- meta-observation filter ----------------

def test_meta_filter_hides_memory_tool_envelope_only(service: MemoryService,
                                                     retriever: DualViewRetriever) -> None:
    meta = observe(service.store, content='[memory_smart_search] args={"query": "latest status"}',
                   session_id="s1", project="demo", metadata={"source": "reasonix-hook"}).id
    bash = observe(service.store, content='[bash] args={"command": "git log"} fixed the build',
                   session_id="s1", project="demo", metadata={"source": "reasonix-hook"}).id
    assert not any(h.unit.id == meta
                   for h in retriever.recall("memory_smart_search latest status", project="demo"))
    assert any(h.unit.id == bash
               for h in retriever.recall("bash git log fixed build", project="demo"))
    assert any(h.unit.id == meta
               for h in retriever.recall("memory_smart_search latest status", project="demo",
                                         include_meta=True))


def test_mcp_tool_names_include_curation_tools() -> None:
    assert "memory_invalidate" in TOOL_NAMES
    assert "memory_reactivate" in TOOL_NAMES
    assert TOOL_NAMES == sorted(TOOL_NAMES)


# ---------------- stats ----------------

def test_explain_exposes_status_counts(service: MemoryService) -> None:
    observe(service.store, content="unit one", session_id="s1", project="demo")
    bad = observe(service.store, content="unit two", session_id="s1", project="demo").id
    service.invalidate(observation_id=bad, reason="noise")
    payload = json.loads(service.explain(query="unit", project="demo"))
    assert payload["status"] == {"active": 1, "superseded": 0, "invalid": 1}
    assert payload["invalid_ratio"] == pytest.approx(0.5)
