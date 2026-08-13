"""Daemon server tests (Phase 5A): in-process daemon on an ephemeral port with
the hash embedder (no model load) so CI stays fast. Exercises the HTTP surface,
auth, the IndexQueue worker, and the count-based reconcile.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from mmem import client
from mmem.server import Daemon


@pytest.fixture()
def daemon_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    monkeypatch.setenv("MMEM_DENSE_SEED", "0")
    monkeypatch.delenv("MMEM_DAEMON_TOKEN", raising=False)
    daemon = Daemon(port=0, idle_minutes=0)
    thread = threading.Thread(target=daemon.start, daemon=True)
    thread.start()
    # Wait for the EPHEMERAL daemon (port from the locator), not the default
    # daemon_port(): with MMEM_DAEMON_PORT unset a health() poll on 3122 could
    # return a real daemon and let tests fire before this in-process daemon is
    # actually serving (intermittent 401/connection races).
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            loc = json.loads((tmp_path / "daemon.json").read_text(encoding="utf-8"))
        except Exception:
            loc = None
        if loc and client.health(int(loc["port"]), timeout=1.0) is not None:
            break
        time.sleep(0.1)
    assert loc and client.health(int(loc["port"]), timeout=1.0) is not None, "daemon did not come up"
    yield daemon
    daemon.request_shutdown()
    thread.join(timeout=10)


def test_daemon_observe_recall_smart_search(daemon_env) -> None:
    pid = client.observe(
        content="daemon test unit: banana yellow fruit",
        session_id="daemon-test", project="demo",
    )["observation_id"]
    assert isinstance(pid, str) and len(pid) > 8

    hits = client.smart_search("banana fruit", limit=3, project="demo")["result"]
    assert "banana" in hits.lower()

    rec = client.recall("banana", limit=3, project="demo", token_budget=400)["result"]
    assert "banana" in rec.lower()
    assert len(rec) <= 1600  # token_budget trim applied

    stats = client.stats()
    assert stats["service"] == client.SERVICE
    assert stats["total_units"] >= 1
    assert stats["queue_depth"] == 0  # worker drained


def test_daemon_auth_rejects_bad_token(daemon_env) -> None:
    with pytest.raises(client.DaemonError) as exc:
        client._http(daemon_env.port, "POST", "/observe",
                     token="wrong", payload={"content": "x", "session_id": "s", "project": "p"})
    assert "401" in str(exc.value)


def test_daemon_health_service_marker(daemon_env) -> None:
    h = client.health()
    assert h is not None
    assert h["service"] == "mmem-daemon"
    assert "version" in h and "port" in h


def test_daemon_turn_dedup(daemon_env) -> None:
    """Stop+StopFailure fire twice for the same turn with identical text -> one unit.
    Same text in a later turn -> kept. Turn-less events (PostToolUse) -> kept."""
    meta_sf = {"event": "StopFailure", "cwd": r"D:\source\mmem", "turn": 7}
    meta_st = {"event": "Stop", "cwd": r"D:\source\mmem", "turn": 7}
    id1 = client.observe(content="dedup same turn reply", session_id="dedup-t",
                         project="demo", hook_type="assistant_response", metadata=meta_sf)["observation_id"]
    id2 = client.observe(content="dedup same turn reply", session_id="dedup-t",
                         project="demo", hook_type="assistant_response", metadata=meta_st)["observation_id"]
    assert id1 == id2, "same turn + same content must collapse to one unit"

    id3 = client.observe(content="dedup same turn reply", session_id="dedup-t",
                         project="demo", hook_type="assistant_response",
                         metadata={"event": "Stop", "turn": 8})["observation_id"]
    assert id3 != id1, "same content in a later turn must be kept"

    id4 = client.observe(content="[bash] rerun", session_id="dedup-t",
                         project="demo", hook_type="observation",
                         metadata={"event": "PostToolUse"})["observation_id"]
    id5 = client.observe(content="[bash] rerun", session_id="dedup-t",
                         project="demo", hook_type="observation",
                         metadata={"event": "PostToolUse"})["observation_id"]
    assert id4 != id5, "turn-less repeated tool calls must be kept"

    from mmem.store import TraceStore

    import os as _os

    store = TraceStore(root=Path(_os.environ["MMEM_DATA_DIR"]))
    units = [u for u in store.load_units(project="demo") if u.session_id == "dedup-t"]
    assert len(units) == 4  # 1 (turn 7) + 1 (turn 8) + 2 tool calls


def test_reconcile_enqueues_project_with_missing_index(tmp_path, monkeypatch) -> None:
    """Count-based reconcile: a project with traces but no dense index is skipped
    (nothing persistent to reconcile); with dense_meta and fewer indexed ids it
    is enqueued."""
    from mmem.server import Daemon as D

    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    projects = tmp_path / "projects"
    pdir = projects / "demo"
    (pdir / "traces").mkdir(parents=True)
    (pdir / "traces" / "s.jsonl").write_text(
        '{"id":"u1","session_id":"s","project":"demo","timestamp":"t","content":"x","hook_type":"o"}\n'
        '{"id":"u2","session_id":"s","project":"demo","timestamp":"t","content":"y","hook_type":"o"}\n',
        encoding="utf-8",
    )
    d = D(port=0, idle_minutes=0)
    d.reconcile_startup()
    assert d.queue.qsize() == 0  # no dense_meta -> skip

    # add dense_meta + 1 indexed id -> 2 stored > 1 indexed -> enqueue
    (pdir / "dense_meta.json").write_text('{"model":"hash"}', encoding="utf-8")
    (pdir / "dense_unit_ids.json").write_text('["u1"]', encoding="utf-8")
    d.reconcile_startup()
    assert d.queue.qsize() >= 1


# ---------------- Phase 5B: curation over the HTTP surface ----------------

def test_daemon_invalidate_reactivate_roundtrip(daemon_env) -> None:
    uid = client.observe(content="daemon curatable unit: quux foobar", session_id="curate",
                         project="demo")["observation_id"]
    rec = client.recall("quux foobar", limit=5, project="demo")["result"]
    assert "quux" in rec.lower()

    with pytest.raises(client.DaemonError):  # reason required
        client.invalidate(observation_id=uid, reason="")

    client.invalidate(observation_id=uid, reason="test garbage")
    rec = client.recall("quux foobar", limit=5, project="demo")["result"]
    assert "quux" not in rec.lower()
    # include_invalid flag surfaces it again (debug/audit)
    rec = client.recall("quux foobar", limit=5, project="demo", include_invalid=True)["result"]
    assert "quux" in rec.lower()

    client.reactivate(observation_id=uid, reason="false alarm")
    rec = client.recall("quux foobar", limit=5, project="demo")["result"]
    assert "quux" in rec.lower()


def test_daemon_save_supersedes_resolves_chain(daemon_env) -> None:
    a = client.observe(content="daemon chain fact: widget type is legacy", session_id="curate",
                       project="demo")["observation_id"]
    c = client.save(content="daemon chain fact: widget type is modern",
                    session_id="curate", project="demo", supersedes=a)["observation_id"]
    # wait for the index worker so the dual-view path (not just BM25) is exercised
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        s = client.stats()
        if s.get("queue_depth", 1) == 0:
            break
        time.sleep(0.2)
    rec = client.recall("legacy", limit=5, project="demo", format="full")["result"]
    hits = json.loads(rec)
    assert any(h["observation_id"] == c and h.get("supersedes") == a for h in hits), rec


def test_daemon_stats_report_status_counts(daemon_env) -> None:
    uid = client.observe(content="stats probe unit: zzzz yyyy", session_id="curate",
                         project="demo")["observation_id"]
    client.invalidate(observation_id=uid, reason="stats probe")
    s = client.stats()
    demo = s["projects"]["demo"]
    assert demo["status"]["invalid"] == 1
    assert s["status_counts"]["invalid"] >= 1
    assert "invalid_ratio" in s


def test_reconcile_ignores_inactive_units(tmp_path, monkeypatch) -> None:
    """Phase 5B: reconcile must not treat inactive (invalidated/superseded)
    units as missing index work — expected = ACTIVE units vs ACTIVE dense ids."""
    from mmem.server import Daemon as D

    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    projects = tmp_path / "projects"
    pdir = projects / "demo"
    (pdir / "traces").mkdir(parents=True)
    # 2 traces, one of them invalidated via the sidecar
    (pdir / "traces" / "s.jsonl").write_text(
        '{"id":"u1","session_id":"s","project":"demo","timestamp":"t","content":"x","hook_type":"o"}\n'
        '{"id":"u2","session_id":"s","project":"demo","timestamp":"t","content":"y","hook_type":"o"}\n',
        encoding="utf-8",
    )
    (pdir / "dense_meta.json").write_text('{"model":"hash"}', encoding="utf-8")
    # dense holds u1 (active) + u2 (inactive, v1 keeps the vector)
    (pdir / "dense_unit_ids.json").write_text('["u1","u2"]', encoding="utf-8")
    d = D(port=0, idle_minutes=0)
    d.service.store.set_status("u2", "demo", "invalid", reason="test garbage")
    d.reconcile_startup()
    assert d.queue.qsize() == 0  # active=1, active_in_dense=1 -> nothing to do

    # a genuinely missing active unit must still be enqueued
    (pdir / "dense_unit_ids.json").write_text('["u2"]', encoding="utf-8")
    d.reconcile_startup()
    assert d.queue.qsize() >= 1
