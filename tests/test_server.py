"""Daemon server tests (Phase 5A): in-process daemon on an ephemeral port with
the hash embedder (no model load) so CI stays fast. Exercises the HTTP surface,
auth, the IndexQueue worker, and the count-based reconcile.
"""
from __future__ import annotations

import json
import os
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


def test_main_reuses_live_daemon(daemon_env, capsys) -> None:
    """Regression: a second daemon start must reuse the live one, NOT bind and
    overwrite the locator with its own token. On Windows SO_REUSEADDR lets a
    second bind to the same port succeed -> two daemons, split traffic, 401s."""
    from mmem import server as server_mod

    loc_path = Path(os.environ["MMEM_DATA_DIR"]) / "daemon.json"
    before = json.loads(loc_path.read_text(encoding="utf-8"))
    rc = server_mod.main(["--port", str(daemon_env.port)])
    assert rc == 0
    after = json.loads(loc_path.read_text(encoding="utf-8"))
    assert after["pid"] == before["pid"], "locator pid must not change"
    assert after["token"] == before["token"], "locator token must not be overwritten"
    assert "already running" in capsys.readouterr().err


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


# ---------------------------------------------------------------------------
# Hook dead-letter queue + bounded startup (Phase 5A regression)
# ---------------------------------------------------------------------------


def test_observe_start_timeout_fails_fast_when_daemon_down(tmp_path, monkeypatch) -> None:
    """Regression: the hook bridge must not block the agent loop for the full
    30s ensure() wait when the daemon is down (killed on session switch).
    `start_timeout` bounds the startup wait; observe raises quickly."""
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MMEM_DAEMON_PORT", "3199")
    monkeypatch.delenv("MMEM_DAEMON_TOKEN", raising=False)
    # No locator + pid check always False -> ensure() tries to spawn; make the
    # spawn succeed instantly but never become healthy so we can measure the
    # bound without a real daemon.
    monkeypatch.setattr(client, "_pid_alive", lambda pid: False)
    spawned = {"n": 0}

    def fake_spawn():
        spawned["n"] += 1
        client._write_locator(3199, "tok-fresh")

    monkeypatch.setattr(client, "spawn_daemon", fake_spawn)
    monkeypatch.setattr(client, "health", lambda port, timeout=3.0: None)

    t0 = time.monotonic()
    with pytest.raises(client.DaemonError):
        client.observe(content="x", project="p", start_timeout=0.5)
    elapsed = time.monotonic() - t0
    assert spawned["n"] == 1
    assert elapsed < 5.0, f"observe blocked {elapsed:.1f}s — start_timeout not honored"


def test_dlq_append_and_drain_roundtrip(tmp_path) -> None:
    """Queued records are replayed through observe_fn once the daemon is back;
    successful replays leave the queue empty."""
    from mmem import hook_dlq

    root = tmp_path
    hook_dlq.append(root, {"content": "a", "project": "p", "hook_type": "observation"})
    hook_dlq.append(root, {"content": "b", "project": "p", "hook_type": "observation"})
    assert hook_dlq.dlq_path(root).exists()

    seen = []

    def fake_observe(**kwargs):
        seen.append(kwargs["content"])

    assert hook_dlq.drain(root, fake_observe) == 2
    assert seen == ["a", "b"]
    assert not hook_dlq.dlq_path(root).exists()


def test_dlq_keeps_failures_for_next_drain(tmp_path) -> None:
    """A record that still fails (daemon still down) stays queued; the next
    drain retries only the survivors."""
    from mmem import hook_dlq

    root = tmp_path
    hook_dlq.append(root, {"content": "good", "project": "p"})
    hook_dlq.append(root, {"content": "bad", "project": "p"})

    def flaky(**kwargs):
        if kwargs["content"] == "bad":
            raise RuntimeError("daemon down")

    assert hook_dlq.drain(root, flaky) == 1
    # bad stays queued
    lines = hook_dlq.dlq_path(root).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "bad" in lines[0]

    seen = []

    def ok(**kwargs):
        seen.append(kwargs["content"])

    assert hook_dlq.drain(root, ok) == 1
    assert seen == ["bad"]
    assert not hook_dlq.dlq_path(root).exists()


def test_dlq_corrupt_line_dropped_not_fatal(tmp_path) -> None:
    """A corrupt JSON line must not kill the drain; valid records still replay."""
    from mmem import hook_dlq

    root = tmp_path
    path = hook_dlq.dlq_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not-json\n" + '{"content": "ok", "project": "p"}\n', encoding="utf-8")

    seen = []
    assert hook_dlq.drain(root, lambda **kw: seen.append(kw["content"])) == 1
    assert seen == ["ok"]


def test_dlq_lock_contention_drops_append(tmp_path) -> None:
    """When another process holds the lock, append must return False (caller
    must not claim success), never block or raise."""
    from mmem import hook_dlq

    root = tmp_path
    # Hold the lock ourselves (simulate a concurrent drainer).
    assert hook_dlq._acquire_lock(root, timeout=1.0) is True
    try:
        assert hook_dlq.append(root, {"content": "x", "project": "p"}) is False
        assert not hook_dlq.dlq_path(root).exists()
    finally:
        hook_dlq._release_lock(root)
    # After release the same append succeeds.
    assert hook_dlq.append(root, {"content": "x", "project": "p"}) is True


def test_dlq_stale_lock_broken_only_when_owner_dead(tmp_path) -> None:
    """A lock whose owner is alive must not be stolen; a dead owner's lock is
    broken so the queue stays usable."""
    from mmem import hook_dlq

    root = tmp_path
    lock = hook_dlq._lock_path(root)
    lock.parent.mkdir(parents=True, exist_ok=True)

    # Owner = this process (alive) -> cannot acquire.
    lock.write_text(str(os.getpid()), encoding="utf-8")
    assert hook_dlq._acquire_lock(root, timeout=0.3) is False

    # Owner = an impossible pid -> broken and acquired.
    lock.write_text("999999999", encoding="utf-8")
    assert hook_dlq._acquire_lock(root, timeout=1.0) is True
    hook_dlq._release_lock(root)


def test_dlq_drain_stops_after_first_failure_and_keeps_rest(tmp_path) -> None:
    """If the daemon dies mid-drain, the drain stops (respecting its role as a
    bounded op), keeps the failing record AND all remaining ones queued."""
    from mmem import hook_dlq

    root = tmp_path
    for i in range(4):
        hook_dlq.append(root, {"content": f"c{i}", "project": "p"})

    calls = []
    attempt = {"n": 0}

    def flaky(**kwargs):
        calls.append(kwargs["content"])
        attempt["n"] += 1
        if attempt["n"] == 2:  # daemon dies on the 2nd replay
            raise RuntimeError("daemon down")

    assert hook_dlq.drain(root, flaky, timeout=5.0) == 1
    assert calls == ["c0", "c1"]  # stopped after the failure
    kept = hook_dlq.dlq_path(root).read_text(encoding="utf-8").splitlines()
    assert len(kept) == 3  # c1 (failed) + c2 + c3 stay queued
    for i, line in enumerate(kept):
        assert f"c{i+1}" in line


def test_dlq_drops_record_after_max_attempts(tmp_path) -> None:
    """A record that always fails must not wedge the queue forever: after
    _MAX_DLQ_ATTEMPTS failed replays it is dropped."""
    from mmem import hook_dlq

    root = tmp_path
    hook_dlq.append(root, {"content": "doomed", "project": "p"})

    def always_fail(**kwargs):
        raise RuntimeError("daemon down")

    for _ in range(hook_dlq._MAX_DLQ_ATTEMPTS):
        assert hook_dlq.drain(root, always_fail, timeout=5.0) == 0
        assert hook_dlq.dlq_path(root).exists()

    # The next drain finds the record past the cap and drops it.
    assert hook_dlq.drain(root, always_fail, timeout=5.0) == 0
    assert not hook_dlq.dlq_path(root).exists()


def test_dlq_append_succeeds_during_drain_replay(tmp_path) -> None:
    """Regression: drain must NOT hold the lock while replaying (each replay
    can take seconds). A concurrent hook process failing an observe must still
    be able to append during that window — otherwise events are silently
    dropped in exactly the multi-session scenario the DLQ exists for."""
    from mmem import hook_dlq

    root = tmp_path
    hook_dlq.append(root, {"content": "first", "project": "p"})

    appended_during_replay = {"ok": False}

    def slow_observe(**kwargs):
        # Simulate a long daemon call; meanwhile another "hook process"
        # appends to the queue.
        appended_during_replay["ok"] = hook_dlq.append(
            root, {"content": "second", "project": "p"}
        )

    assert hook_dlq.drain(root, slow_observe, timeout=5.0) == 1
    assert appended_during_replay["ok"] is True, (
        "append during drain replay was dropped — drain holds the lock"
    )
    # The concurrent append must survive the drain's rewrite.
    kept = hook_dlq.dlq_path(root).read_text(encoding="utf-8").splitlines()
    assert len(kept) == 1 and "second" in kept[0]
