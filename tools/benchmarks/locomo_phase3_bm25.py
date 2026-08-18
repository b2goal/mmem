"""Reproducible native resident-BM25 LoCoMo benchmark.

The corpus is seeded directly into an isolated TraceStore so benchmark setup
does not dominate the measurement. All timed queries go through the native MCP
stdio surface. The emitted JSON contains the source/binary/dataset manifest,
per-query timings and metrics, and an optional no-regression gate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from datasets import Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mmem.models import TraceUnit  # noqa: E402
from mmem.store import TraceStore  # noqa: E402

CACHE = ROOT / ".cache" / "datasets" / "mteb___lo_co_mo"
DATASET_FINGERPRINT = "02e2c3dea15d9fdfd1cd7a0f65f5f8ae2ed4c1ac"
SUBSETS = ["single_hop", "multi_hop", "temporal_reasoning", "open_domain", "adversarial"]
MCP_ENV_KEYS = [
    "MMEM_DATA_DIR",
    "MMEM_HOME",
    "MMEM_RUNTIME_WORKER_BACKEND",
    "MMEM_HOST_IDLE_TTL_SECS",
    "MMEM_MODEL_IDLE_TTL_SECS",
]


def load_arrow(kind: str, subset: str) -> Dataset:
    path = CACHE / f"{subset}-{kind}" / "0.0.0" / DATASET_FINGERPRINT / "lo_co_mo-test.arrow"
    if not path.is_file():
        raise FileNotFoundError(f"missing LoCoMo Arrow file: {path}")
    return Dataset.from_file(str(path))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_files() -> list[dict[str, Any]]:
    files = [CACHE / "single_hop-corpus" / "0.0.0" / DATASET_FINGERPRINT / "lo_co_mo-test.arrow"]
    for subset in SUBSETS:
        for kind in ("queries", "qrels"):
            files.append(CACHE / f"{subset}-{kind}" / "0.0.0" / DATASET_FINGERPRINT / "lo_co_mo-test.arrow")
    return [
        {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in files
    ]


def first_json(text: str) -> Any:
    """Read the result before the MCP JIT curation envelope."""
    value, _ = json.JSONDecoder().raw_decode(text.lstrip())
    return value


def ndcg(ranking: list[str], relevant: set[str]) -> float:
    dcg = sum(1.0 / __import__("math").log2(rank + 2) for rank, doc in enumerate(ranking) if doc in relevant)
    ideal = sum(1.0 / __import__("math").log2(rank + 2) for rank in range(min(10, len(relevant))))
    return dcg / ideal if ideal else 0.0


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
        return result.stdout.strip()

    status = run("status", "--short")
    return {
        "commit": run("rev-parse", "HEAD"),
        "working_tree_dirty": bool(status),
        "status_short": status.splitlines(),
    }


def dependency_versions() -> dict[str, str]:
    packages = ["datasets", "mteb", "numpy", "pyzmq", "rank-bm25"]
    result: dict[str, str] = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not-installed"
    return result


def build_binary(binary: Path) -> str:
    subprocess.run(
        ["cargo", "build", "--locked", "--manifest-path", str(ROOT / "native" / "Cargo.toml")],
        cwd=ROOT,
        check=True,
    )
    if not binary.is_file():
        raise RuntimeError(f"cargo build completed but required binary is missing: {binary}")
    return sha256_file(binary)


def read_payload(response: dict[str, Any]) -> Any:
    result = response.get("result", {})
    if result.get("isError"):
        raise RuntimeError(response)
    content = result.get("content", [])
    if not content:
        raise RuntimeError(f"MCP response has no content: {response}")
    text = content[0].get("text", "")
    return first_json(text) if text != "No matching observations found." else []


def compare_baseline(current: dict[str, Any], baseline_path: Path) -> dict[str, Any]:
    if not baseline_path.is_file():
        raise FileNotFoundError(f"baseline is required for the no-regression gate: {baseline_path}")
    baseline_doc = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline = baseline_doc.get("result", baseline_doc)
    failures: list[str] = []
    if current["query_count"] != baseline["query_count"]:
        failures.append(f"query_count {current['query_count']} != {baseline['query_count']}")
    for subset, expected in baseline["quality"].items():
        actual = current["quality"].get(subset)
        if actual is None:
            failures.append(f"missing quality subset {subset}")
            continue
        for metric in ("ndcg", "recall10", "mrr", "hit10"):
            if abs(actual[metric] - expected[metric]) > 0.005:
                failures.append(f"{subset}.{metric} changed by more than 0.005")
    current_latency = current["latency_ms"]
    baseline_latency = baseline["latency_ms"]
    for metric, factor in (("p50", 1.25), ("p95", 1.25), ("mean", 1.25)):
        if current_latency[metric] > baseline_latency[metric] * factor:
            failures.append(f"{metric} latency exceeds {factor:.2f}x baseline")
    if current["first_recall_after_spawn_ms"] > baseline["first_recall_after_spawn_ms"] * 1.50:
        failures.append("first recall exceeds 1.50x baseline")
    return {
        "passed": not failures,
        "quality_tolerance": 0.005,
        "latency_limits": {"p50": 1.25, "p95": 1.25, "mean": 1.25, "first_recall": 1.50},
        "failures": failures,
    }


def run_benchmark(output: Path, baseline: Path | None) -> tuple[dict[str, Any], int]:
    corpus = load_arrow("corpus", "single_hop")
    docs = [f"{row['title']}\n{row['text']}" for row in corpus]
    doc_ids = list(corpus["id"])
    corpus_ids = set(doc_ids)
    qrels: dict[str, set[str]] = {}
    queries: list[tuple[str, str, str]] = []
    excluded: list[dict[str, Any]] = []
    subset_counts: dict[str, int] = {}
    for subset in SUBSETS:
        query_ds = load_arrow("queries", subset)
        qrel_ds = load_arrow("qrels", subset)
        for query_id, doc_id, score in zip(qrel_ds["query-id"], qrel_ds["corpus-id"], qrel_ds["score"], strict=True):
            if score > 0:
                qrels.setdefault(query_id, set()).add(doc_id)
        for query_id, text in zip(query_ds["id"], query_ds["text"], strict=True):
            relevant = qrels.get(query_id, set()) & corpus_ids
            if not relevant:
                excluded.append({
                    "subset": subset,
                    "query_id": query_id,
                    "reason": "no positive qrel document exists in the single_hop corpus",
                    "positive_qrels_outside_corpus": sorted(qrels.get(query_id, set()) - corpus_ids),
                })
                continue
            queries.append((subset, query_id, text))
            subset_counts[subset] = subset_counts.get(subset, 0) + 1

    binary = ROOT / "native" / "target" / "debug" / "mmem.exe"
    binary_sha256 = build_binary(binary)
    output = output.resolve()
    work_root = ROOT / ".temp"
    work_root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="locomo-phase3-data-", dir=work_root))
    home = Path(tempfile.mkdtemp(prefix="locomo-phase3-home-", dir=work_root))
    env = os.environ.copy()
    env.update({
        "MMEM_DATA_DIR": str(root),
        "MMEM_HOME": str(home),
        "MMEM_RUNTIME_WORKER_BACKEND": "fixed",
        "MMEM_PYTHON": sys.executable,
        "MMEM_HOST_IDLE_TTL_SECS": "600",
        "MMEM_MODEL_IDLE_TTL_SECS": "600",
    })
    proc: subprocess.Popen[str] | None = None
    try:
        observation_ids: dict[str, str] = {}
        store = TraceStore(root=root)
        seed_start = time.perf_counter()
        for doc_id, content in zip(doc_ids, docs, strict=True):
            unit = store.append(TraceUnit.create(session_id="corpus", project="locomo", content=content))
            observation_ids[doc_id] = unit.id
        seed_ms = (time.perf_counter() - seed_start) * 1000

        proc = subprocess.Popen(
            [str(binary), "mcp"],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def call(request_id: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            if proc is None or proc.stdin is None or proc.stdout is None:
                raise RuntimeError("native MCP process is not available")
            proc.stdin.write(json.dumps({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                stderr = proc.stderr.read() if proc.stderr is not None else ""
                raise RuntimeError(f"native MCP exited before response: {stderr}")
            response = json.loads(line)
            if response.get("id") != request_id:
                raise RuntimeError(f"unexpected MCP response id: {response}")
            return response

        request_id = 1
        first_start = time.perf_counter()
        read_payload(call(request_id, "memory_recall", {
            "query": queries[0][2], "project": "locomo", "dense": False, "limit": 10,
        }))
        first_ms = (time.perf_counter() - first_start) * 1000
        request_id += 1

        timings: list[float] = []
        metrics = {
            subset: {"n": 0, "ndcg": 0.0, "recall10": 0.0, "mrr": 0.0, "hit10": 0.0}
            for subset in SUBSETS
        }
        per_query: list[dict[str, Any]] = []
        for subset, query_id, text in queries:
            start = time.perf_counter()
            hits = read_payload(call(request_id, "memory_recall", {
                "query": text, "project": "locomo", "dense": False, "limit": 10,
            }))
            elapsed_ms = (time.perf_counter() - start) * 1000
            timings.append(elapsed_ms)
            ranking = [hit["observation_id"] for hit in hits]
            relevant = {observation_ids[doc_id] for doc_id in qrels[query_id] if doc_id in observation_ids}
            reciprocal_rank = next((1.0 / (rank + 1) for rank, doc in enumerate(ranking) if doc in relevant), 0.0)
            row = {
                "subset": subset,
                "query_id": query_id,
                "latency_ms": elapsed_ms,
                "ndcg": ndcg(ranking, relevant),
                "recall10": len(set(ranking) & relevant) / len(relevant),
                "mrr": reciprocal_rank,
                "hit10": float(bool(set(ranking) & relevant)),
            }
            per_query.append(row)
            stats = metrics[subset]
            stats["n"] += 1
            for metric in ("ndcg", "recall10", "mrr", "hit10"):
                stats[metric] += row[metric]
            request_id += 1

        timings.sort()
        result: dict[str, Any] = {
            "query_count": len(queries),
            "subset_counts": subset_counts,
            "excluded_queries": excluded,
            "seed_ms_excluded_from_recall": seed_ms,
            "first_recall_after_spawn_ms": first_ms,
            "latency_ms": {
                "p50": timings[len(timings) // 2],
                "p95": timings[int(len(timings) * 0.95)],
                "mean": statistics.fmean(timings),
            },
            "quality": {
                subset: {key: value / stats["n"] for key, value in stats.items() if key != "n"}
                for subset, stats in metrics.items()
            },
            "per_query": per_query,
        }
        gate = compare_baseline(result, baseline) if baseline is not None else None
        manifest = {
            "schema_version": 1,
            "benchmark": "locomo-phase3-native-resident-bm25",
            "source": git_info(),
            "binary": {"path": str(binary.relative_to(ROOT)), "sha256": binary_sha256},
            "toolchain": {
                "python": sys.version,
                "rustc": subprocess.run(["rustc", "-Vv"], check=True, capture_output=True, text=True).stdout,
                "cargo": subprocess.run(["cargo", "-V"], check=True, capture_output=True, text=True).stdout.strip(),
            },
            "dependencies": dependency_versions(),
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
            },
            "command": [sys.executable, str(Path(__file__).relative_to(ROOT)), "--output", str(output)],
            "environment": {key: env.get(key, "") for key in MCP_ENV_KEYS},
            "dataset": {
                "source": "MTEB LoCoMo test split",
                "cache_fingerprint": DATASET_FINGERPRINT,
                "corpus": "single_hop",
                "corpus_documents": len(doc_ids),
                "files": dataset_files(),
                "query_filter": "positive qrel document must exist in the shared single_hop corpus",
            },
            "measurement": {
                "seed": "direct TraceStore append into an isolated SQLite/JSONL root; excluded from recall timings",
                "first_recall": "request write through native MCP stdio until response; native process is spawned before timer",
                "warm_queries": "same native MCP process, one request per query, after first recall; p50/p95/mean use response wall time",
                "dense": False,
                "limit": 10,
            },
        }
        document = {"manifest": manifest, "result": result, "gate": gate}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return document, 0 if gate is None or gate["passed"] else 1
    finally:
        if proc is not None:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=15)
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(home, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    document, status = run_benchmark(args.output, args.baseline)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "query_count": document["result"]["query_count"],
        "first_recall_after_spawn_ms": document["result"]["first_recall_after_spawn_ms"],
        "latency_ms": document["result"]["latency_ms"],
        "gate": document["gate"],
    }, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
