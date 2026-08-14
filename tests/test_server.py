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


def test_observe_without_session_is_honest(daemon_env) -> None:
    """A caller with no session identity (hook bridge) omits session_id; the
    daemon stores the unit without a session — no fabricated value, no fake
    session row, no misleading provenance."""
    pid = client.observe(content="session-less hook unit banana", project="demo",
                         metadata={"turn": 5})["observation_id"]
    assert isinstance(pid, str) and len(pid) > 8

    from mmem.store import TraceStore

    import os as _os

    store = TraceStore(root=Path(_os.environ["MMEM_DATA_DIR"]))
    units = store.load_units(project="demo")
    assert any(u.id == pid and u.session_id == "" for u in units), "unit must be stored session-less"
    assert (Path(_os.environ["MMEM_DATA_DIR"]) / "projects" / "demo" / "traces" / "no-session.jsonl").exists()

    # The internal seq-counting row (session_id='') must never surface as a session.
    sessions = store.list_sessions(project="demo")
    assert all(s.session_id != "" for s in sessions)

    # Dedup scope includes project: identical content at the same turn in a
    # DIFFERENT project must not be collapsed (old key without project would).
    id2 = client.observe(content="session-less hook unit banana", project="other",
                         metadata={"turn": 5})["observation_id"]
    assert id2 != pid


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


def test_health_answers_during_embedder_warmup(tmp_path, monkeypatch) -> None:
    """Regression: /health must respond as soon as the port binds, while the
    embedder is still warming in the background. Before the fix the daemon
    warmed in the main thread *before* serve_forever(), so clients saw a
    bound-but-silent port and killed-and-respawned the daemon (warm-up loop)."""
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_EMBED_BACKEND", "hash")
    monkeypatch.setenv("MMEM_DENSE_SEED", "0")
    monkeypatch.delenv("MMEM_DAEMON_TOKEN", raising=False)

    # Simulate a slow embedder so the warm window is observable.
    import mmem.embed.factory as ef

    slow_created = {"n": 0}
    orig_create = ef.create_embedder

    def slow_create():
        slow_created["n"] += 1
        time.sleep(0.8)  # warm takes ~0.8s; health must answer during it
        return orig_create()

    monkeypatch.setattr(ef, "create_embedder", slow_create)
    monkeypatch.setattr(ef, "_embedder", None)

    daemon = Daemon(port=0, idle_minutes=0)
    thread = threading.Thread(target=daemon.start, daemon=True)
    thread.start()
    try:
        # Wait for locator (written right after bind, before warm completes)
        loc = None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                loc = json.loads((tmp_path / "daemon.json").read_text(encoding="utf-8"))
            except Exception:
                loc = None
            if loc:
                break
            time.sleep(0.05)
        assert loc is not None, "locator not written"

        # health must answer while the (slow) embedder is still warming
        h = None
        for _ in range(20):
            h = client.health(int(loc["port"]), timeout=1.0)
            if h is not None:
                break
            time.sleep(0.05)
        assert h is not None, "/health did not answer during embedder warm-up"
        assert h["service"] == "mmem-daemon"
        assert slow_created["n"] >= 1, "slow embedder was actually used"
    finally:
        daemon.request_shutdown()
        thread.join(timeout=10)


def test_pid_alive(tmp_path) -> None:
    assert client._pid_alive(0) is False
    assert client._pid_alive(-1) is False
    assert client._pid_alive(2 ** 31) is False  # implausibly large pid
    import os

    assert client._pid_alive(os.getpid()) is True


def test_ensure_waits_for_warming_daemon(tmp_path, monkeypatch) -> None:
    """ensure() must wait for (not kill) a daemon whose process is alive but
    still warming — killing it is the respawn-loop root cause."""
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_DAEMON_PORT", "3122")
    client._write_locator(3122, "tok-warm")
    killed = {"n": 0}
    monkeypatch.setattr(client, "_kill_pid", lambda pid: killed.__setitem__("n", killed["n"] + 1))
    spawned = {"n": 0}
    monkeypatch.setattr(client, "spawn_daemon", lambda: spawned.__setitem__("n", spawned["n"] + 1))
    calls = {"n": 0}

    def warm_health(port, timeout=3.0):
        calls["n"] += 1
        if calls["n"] < 4:  # first few probes miss (warming), then healthy
            return None
        return {"service": client.SERVICE, "port": port}

    monkeypatch.setattr(client, "health", warm_health)
    port, token = client.ensure(timeout=10)
    assert killed["n"] == 0, "warming daemon must not be killed"
    assert spawned["n"] == 0, "warming daemon must not be respawned"
    assert port == 3122 and token == "tok-warm"


def test_ensure_kills_only_dead_daemon(tmp_path, monkeypatch) -> None:
    """A locator whose pid is dead must lead to exactly one respawn."""
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_DAEMON_PORT", "3122")
    client._write_locator(3122, "tok-stale")
    monkeypatch.setattr(client, "_pid_alive", lambda pid: False)  # pid gone
    killed = {"n": 0}
    monkeypatch.setattr(client, "_kill_pid", lambda pid: killed.__setitem__("n", killed["n"] + 1))
    spawned = {"n": 0}

    def fake_spawn():
        spawned["n"] += 1
        client._write_locator(3122, "tok-fresh")

    monkeypatch.setattr(client, "spawn_daemon", fake_spawn)

    def fresh_health(port, timeout=3.0):
        if spawned["n"] >= 1:
            return {"service": client.SERVICE, "port": port}
        return None

    monkeypatch.setattr(client, "health", fresh_health)
    port, token = client.ensure(timeout=10)
    assert spawned["n"] == 1, "dead-pid daemon must be spawned exactly once"
    assert killed["n"] == 1
    assert port == 3122 and token == "tok-fresh"
