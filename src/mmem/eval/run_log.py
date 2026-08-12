from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mmem.config import data_dir

BASELINE_VERSION = 1
PRIMARY_PHASE = "phase3_dual_view"


def eval_runs_dir(root: Path | None = None) -> Path:
    path = (root or data_dir()) / "dev" / "eval-runs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git_commit() -> str | None:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return output.strip() or None


def enrich_result(
    result: dict[str, Any],
    *,
    fixture: Path,
    project: str,
    limit: int,
) -> dict[str, Any]:
    from mmem.config import embed_backend
    from mmem.substrate.ner import ner_mode

    return {
        "meta": {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_commit(),
            "fixture": str(fixture),
            "project": project,
            "limit": limit,
            "backend": embed_backend(),
            "ner": ner_mode(),
        },
        **result,
    }


def save_eval_run(
    result: dict[str, Any],
    *,
    output_dir: Path | None = None,
    label: str = "",
) -> Path:
    directory = output_dir or eval_runs_dir()
    directory.mkdir(parents=True, exist_ok=True)
    project = result.get("project", "default")
    suffix = f"_{label}" if label else ""
    filename = f"{_utc_stamp()}_{project}{suffix}.json"
    path = directory / filename
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    latest = directory / "latest.json"
    latest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    jsonl_path = directory / "runs.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as handle:
        summary = {
            "saved_at": result.get("meta", {}).get("saved_at"),
            "git_commit": result.get("meta", {}).get("git_commit"),
            "project": project,
            "file": path.name,
            "phase3": result.get(PRIMARY_PHASE, {}),
            "delta": result.get("delta", {}),
        }
        handle.write(json.dumps(summary, ensure_ascii=False) + "\n")

    return path


def baseline_from_result(result: dict[str, Any]) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    for row in result.get("details", []):
        phase3 = row.get("phase3", {})
        per_query.append(
            {
                "query": row["query"],
                "phase3_hit": phase3.get("hit"),
                "phase3_rank": phase3.get("rank"),
            }
        )

    return {
        "version": BASELINE_VERSION,
        "project": result.get("project"),
        "limit": result.get("limit"),
        "fixture": result.get("meta", {}).get("fixture"),
        "primary_phase": PRIMARY_PHASE,
        "config": {
            "backend": result.get("meta", {}).get("backend"),
            "ner": result.get("meta", {}).get("ner"),
        },
        "metrics": {
            PRIMARY_PHASE: dict(result.get(PRIMARY_PHASE, {})),
        },
        "per_query": per_query,
    }


def load_baseline(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_baseline(result: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = baseline_from_result(result)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


@dataclass
class RegressionItem:
    kind: str
    message: str


@dataclass
class RegressionReport:
    passed: bool
    regressions: list[RegressionItem] = field(default_factory=list)
    improvements: list[RegressionItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "regressions": [asdict(item) for item in self.regressions],
            "improvements": [asdict(item) for item in self.improvements],
        }


def compare_to_baseline(result: dict[str, Any], baseline: dict[str, Any]) -> RegressionReport:
    report = RegressionReport(passed=True)
    phase = baseline.get("primary_phase", PRIMARY_PHASE)

    baseline_metrics = baseline.get("metrics", {}).get(phase, {})
    current_metrics = result.get(phase, {})

    for key in ("recall_at_k", "mrr"):
        baseline_value = baseline_metrics.get(key)
        current_value = current_metrics.get(key)
        if baseline_value is None or current_value is None:
            continue
        if current_value < baseline_value:
            report.passed = False
            report.regressions.append(
                RegressionItem(
                    kind="metric",
                    message=f"{phase}.{key} regressed: {current_value} < {baseline_value}",
                )
            )
        elif current_value > baseline_value:
            report.improvements.append(
                RegressionItem(
                    kind="metric",
                    message=f"{phase}.{key} improved: {current_value} > {baseline_value}",
                )
            )

    baseline_latency = baseline_metrics.get("latency_ms_p50")
    current_latency = current_metrics.get("latency_ms_p50")
    if baseline_latency is not None and current_latency is not None:
        if current_latency > baseline_latency * 1.5:
            report.passed = False
            report.regressions.append(
                RegressionItem(
                    kind="latency",
                    message=(
                        f"{phase}.latency_ms_p50 slowed: {current_latency}ms > "
                        f"1.5x baseline {baseline_latency}ms"
                    ),
                )
            )

    baseline_by_query = {row["query"]: row for row in baseline.get("per_query", [])}
    for row in result.get("details", []):
        query = row["query"]
        baseline_row = baseline_by_query.get(query)
        if baseline_row is None:
            continue
        current_hit = row.get("phase3", {}).get("hit")
        baseline_hit = baseline_row.get("phase3_hit")
        if baseline_hit is True and current_hit is not True:
            report.passed = False
            report.regressions.append(
                RegressionItem(
                    kind="query",
                    message=f"query regressed (lost hit): {query!r}",
                )
            )
        elif baseline_hit is not True and current_hit is True:
            report.improvements.append(
                RegressionItem(
                    kind="query",
                    message=f"query improved (new hit): {query!r}",
                )
            )

    return report


def load_latest_run(output_dir: Path | None = None) -> dict[str, Any] | None:
    latest = (output_dir or eval_runs_dir()) / "latest.json"
    if not latest.exists():
        return None
    return json.loads(latest.read_text(encoding="utf-8"))
