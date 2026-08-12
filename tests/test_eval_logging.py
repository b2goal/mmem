from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmem.eval.run_log import (
    compare_to_baseline,
    enrich_result,
    eval_runs_dir,
    load_latest_run,
    save_eval_run,
    write_baseline,
)
from mmem.ingest import observe
from mmem.store import TraceStore


def test_save_eval_run_writes_timestamped_latest_and_jsonl(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    result = enrich_result(
        {
            "project": "demo",
            "limit": 5,
            "phase3_dual_view": {"recall_at_k": 100.0, "mrr": 1.0, "latency_ms_p50": 12.0},
            "delta": {},
            "details": [],
        },
        fixture=Path("tests/fixtures/eval_queries_tiny.json"),
        project="demo",
        limit=5,
    )

    output_dir = eval_runs_dir(tmp_path)
    saved = save_eval_run(result, output_dir=output_dir)
    assert saved.exists()
    assert (output_dir / "latest.json").exists()
    assert (output_dir / "runs.jsonl").exists()

    latest = load_latest_run(output_dir)
    assert latest is not None
    assert latest["meta"]["project"] == "demo"
    assert latest["phase3_dual_view"]["recall_at_k"] == 100.0


def test_compare_to_baseline_detects_metric_and_query_regression() -> None:
    baseline = {
        "primary_phase": "phase3_dual_view",
        "metrics": {"phase3_dual_view": {"recall_at_k": 90.0, "mrr": 0.8}},
        "per_query": [{"query": "alpha", "phase3_hit": True}],
    }
    current = {
        "phase3_dual_view": {"recall_at_k": 80.0, "mrr": 0.7},
        "details": [{"query": "alpha", "phase3": {"hit": False}}],
    }
    report = compare_to_baseline(current, baseline)
    assert report.passed is False
    assert any(item.kind == "metric" for item in report.regressions)
    assert any(item.kind == "query" for item in report.regressions)


def test_compare_to_baseline_flags_latency_regression_as_failed() -> None:
    baseline = {
        "primary_phase": "phase3_dual_view",
        "metrics": {"phase3_dual_view": {"recall_at_k": 100.0, "mrr": 1.0, "latency_ms_p50": 10.0}},
        "per_query": [],
    }
    current = {
        "phase3_dual_view": {"recall_at_k": 100.0, "mrr": 1.0, "latency_ms_p50": 30.0},
        "details": [],
    }
    report = compare_to_baseline(current, baseline)
    # Bug 2: latency regression was appended but passed stayed True.
    assert report.passed is False
    assert any(item.kind == "latency" for item in report.regressions)


def test_compare_to_baseline_allows_known_miss_to_improve() -> None:
    baseline = {
        "primary_phase": "phase3_dual_view",
        "metrics": {"phase3_dual_view": {"recall_at_k": 50.0, "mrr": 0.5}},
        "per_query": [{"query": "alpha", "phase3_hit": False}],
    }
    current = {
        "phase3_dual_view": {"recall_at_k": 100.0, "mrr": 1.0},
        "details": [{"query": "alpha", "phase3": {"hit": True}}],
    }
    report = compare_to_baseline(current, baseline)
    assert report.passed is True
    assert report.improvements


def test_write_baseline_round_trip(tmp_path) -> None:
    enriched = enrich_result(
        {
            "project": "demo",
            "limit": 3,
            "phase3_dual_view": {"recall_at_k": 100.0, "mrr": 1.0, "latency_ms_p50": 9.0},
            "details": [{"query": "q1", "phase3": {"hit": True, "rank": 1}}],
        },
        fixture=Path("fixture.json"),
        project="demo",
        limit=3,
    )
    path = write_baseline(enriched, tmp_path / "baseline.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["metrics"]["phase3_dual_view"]["recall_at_k"] == 100.0
    assert payload["per_query"][0]["query"] == "q1"


def test_relevance_judge_match_all_rule_beats_loose_keyword_any() -> None:
    from mmem.eval.benchmark import _first_relevant_rank, _relevant
    from mmem.models import TraceUnit
    from mmem.retrieval.bm25 import RecallHit

    item = {
        "query": "brainstorm architecture decisions one by one",
        "keywords": ["AskQuestion", "quyết định", "kiến trúc"],
        "relevance": [{"match_all": ["quyết định", "kiến trúc"]}],
    }
    golden = RecallHit(
        unit=TraceUnit(
            id="a",
            session_id="s",
            project="p",
            timestamp="2026-08-12T00:00:00+00:00",
            content='{"tool_name": "AskQuestion", "tool_input": {"title": "Quyết định kiến trúc #1"}}',
        ),
        score=1.0,
    )
    loose = RecallHit(
        unit=TraceUnit(
            id="b",
            session_id="s",
            project="p",
            timestamp="2026-08-12T00:00:00+00:00",
            content="some AskQuestion call without the decision title",
        ),
        score=0.9,
    )
    assert _relevant(golden, item) is True
    # Keyword-ANY would have matched "AskQuestion"; the golden rule must not.
    assert _relevant(loose, item) is False
    assert _first_relevant_rank([loose, golden], item) == 2


def test_relevance_judge_falls_back_to_keywords() -> None:
    from mmem.eval.benchmark import _relevant
    from mmem.models import TraceUnit
    from mmem.retrieval.bm25 import RecallHit

    item = {"query": "OpenVINO Intel laptop embedding", "keywords": ["OpenVINO", "Intel", "bge"]}
    hit = RecallHit(
        unit=TraceUnit(
            id="a",
            session_id="s",
            project="p",
            timestamp="2026-08-12T00:00:00+00:00",
            content="OpenVINO path on Intel CPU laptop",
        ),
        score=1.0,
    )
    assert _relevant(hit, item) is True


def test_run_eval_integration_with_tiny_fixture(tmp_path, monkeypatch) -> None:
    from mmem.eval import run_eval

    monkeypatch.setenv("MMEM_DATA_DIR", str(tmp_path))
    store = TraceStore(root=tmp_path)
    observe(store, content="PageRank graph routing in auth.py", session_id="s1", project="demo")
    observe(store, content="OpenVINO Intel laptop embedding path", session_id="s1", project="demo")

    fixture = Path(__file__).parent / "fixtures" / "eval_queries_tiny.json"
    result = run_eval(store, "demo", json.loads(fixture.read_text(encoding="utf-8")), limit=3)
    assert result["queries"] == 2
    assert result["phase3_dual_view"]["recall_at_k"] >= 0.0
