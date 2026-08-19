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
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from datasets import Dataset
from rank_bm25 import BM25Okapi
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mmem.models import TraceUnit  # noqa: E402
from mmem.store import TraceStore  # noqa: E402

CACHE = ROOT / ".cache" / "datasets" / "mteb___lo_co_mo"
DATASET_FINGERPRINT = "02e2c3dea15d9fdfd1cd7a0f65f5f8ae2ed4c1ac"
SUBSETS = ["single_hop", "multi_hop", "temporal_reasoning", "open_domain", "adversarial"]
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
MCP_ENV_KEYS = [
    "MMEM_DATA_DIR",
    "MMEM_HOME",
    "MMEM_RUNTIME_WORKER_BACKEND",
    "MMEM_NATIVE_DENSE_STORAGE",
    "MMEM_NATIVE_DENSE_KERNEL",
    "MMEM_NATIVE_DENSE_CANDIDATES",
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
    dcg = sum(1.0 / math.log2(rank + 2) for rank, doc in enumerate(ranking) if doc in relevant)
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(10, len(relevant))))
    return dcg / ideal if ideal else 0.0


def tokens(text: str) -> list[str]:
    return [item.lower() for item in TOKEN_RE.findall(text)]


def _quality_row(ranking: list[str], relevant: set[str]) -> dict[str, float]:
    hits = set(ranking) & relevant
    return {
        "ndcg": ndcg(ranking, relevant),
        "recall10": len(hits) / len(relevant),
        "mrr": next((1.0 / (rank + 1) for rank, doc in enumerate(ranking) if doc in relevant), 0.0),
        "hit10": float(bool(hits)),
    }


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    minimum = float(scores.min())
    maximum = float(scores.max())
    if maximum <= minimum:
        return np.ones_like(scores)
    return (scores - minimum) / (maximum - minimum)


def run_python_bm25_dense(
    docs: list[str], doc_ids: list[str], queries: list[tuple[str, str, str]], qrels: dict[str, set[str]]
) -> dict[str, Any]:
    from mmem.embed import get_embedder

    start = time.perf_counter()
    embedder = get_embedder()
    doc_matrix = np.asarray(embedder.embed(docs), dtype=np.float32)
    build_ms = (time.perf_counter() - start) * 1000
    bm25 = BM25Okapi([tokens(doc) for doc in docs])
    metrics = {subset: {"n": 0, "ndcg": 0.0, "recall10": 0.0, "mrr": 0.0, "hit10": 0.0} for subset in SUBSETS}
    timings: list[float] = []
    per_query: list[dict[str, Any]] = []
    for subset, query_id, text in queries:
        started = time.perf_counter()
        query_vector = np.asarray(embedder.embed([text])[0], dtype=np.float32)
        lexical = np.asarray(bm25.get_scores(tokens(text)), dtype=np.float32)
        dense = doc_matrix @ query_vector
        fused = 0.55 * _normalize_scores(lexical) + 0.45 * _normalize_scores(dense)
        order = np.argsort(-fused, kind="stable")
        ranking = [doc_ids[index] for index in order if fused[index] > 0][:10]
        elapsed_ms = (time.perf_counter() - started) * 1000
        timings.append(elapsed_ms)
        row = {"subset": subset, "query_id": query_id, "latency_ms": elapsed_ms}
        row.update(_quality_row(ranking, qrels[query_id]))
        per_query.append(row)
        stats = metrics[subset]
        stats["n"] += 1
        for metric in ("ndcg", "recall10", "mrr", "hit10"):
            stats[metric] += row[metric]
    timings.sort()
    return {
        "embedder": {"model": embedder.model, "backend": embedder.name, "dimension": embedder.dimension},
        "build_ms": build_ms,
        "latency_ms": {"p50": timings[len(timings) // 2], "p95": timings[int(len(timings) * 0.95)], "mean": statistics.fmean(timings)},
        "quality": {subset: {key: value / stats["n"] for key, value in stats.items() if key != "n"} for subset, stats in metrics.items()},
        "per_query": per_query,
        "dense_matrix_bytes": int(doc_matrix.nbytes),
    }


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
    profile = os.environ.get("MMEM_NATIVE_PROFILE", "release").strip().lower()
    if profile not in {"debug", "release"}:
        raise ValueError("MMEM_NATIVE_PROFILE must be debug or release")
    command = ["cargo", "build", "--locked", "--manifest-path", str(ROOT / "native" / "Cargo.toml")]
    if profile == "release":
        command.insert(2, "--release")
    target_dir = os.environ.get("MMEM_NATIVE_TARGET_DIR")
    if target_dir:
        command.extend(["--target-dir", target_dir])
    subprocess.run(command, cwd=ROOT, check=True)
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


def compare_dense_format_baseline(current: dict[str, Any], baseline_path: Path) -> dict[str, Any]:
    """Gate mmap against a matched same-harness heap run.

    This deliberately separates the storage-format gate from the Python
    cutover comparison.  The heap run has the same corpus, query order,
    binary, worker backend, and process lifecycle, so the result is an
    attributable pre-mmap comparator rather than a historical measurement.
    """
    if not baseline_path.is_file():
        raise FileNotFoundError(f"dense format baseline is required: {baseline_path}")
    baseline_doc = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline = baseline_doc.get("result", baseline_doc)
    failures: list[str] = []
    if current["query_count"] != baseline["query_count"]:
        failures.append("query_count does not match the matched heap run")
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
            failures.append(f"{metric} latency exceeds {factor:.2f}x matched heap baseline")
    for field, factor in (("first_recall_after_spawn_ms", 1.25), ("fresh_process_reload_ms", 1.25)):
        current_value = current.get(field)
        baseline_value = baseline.get(field)
        if current_value is not None and baseline_value is not None and current_value > baseline_value * factor:
            failures.append(f"{field} exceeds {factor:.2f}x matched heap baseline")

    current_memory = current["memory"]
    baseline_memory = baseline["memory"]
    if current_memory["peak_working_set_bytes"] > baseline_memory["peak_working_set_bytes"] * 1.10:
        failures.append("summed process-tree working set exceeds 1.10x matched heap baseline")
    current_private = current_memory.get("peak_private_bytes", current_memory["private_bytes"])
    baseline_private = baseline_memory.get("peak_private_bytes", baseline_memory["private_bytes"])
    if current_private > baseline_private * 1.10:
        failures.append("summed process-tree private bytes exceeds 1.10x matched heap baseline")

    current_storage = current["storage"]
    baseline_storage = baseline["storage"]
    if current_storage["vector_payload_bytes"] != baseline_storage["vector_payload_bytes"]:
        failures.append("mmap and heap vector artifact sizes differ")
    if current_storage["id_payload_bytes"] != baseline_storage["id_payload_bytes"]:
        failures.append("mmap and heap ID artifact sizes differ")

    improvements = {
        "fresh_process_reload": (
            current.get("fresh_process_reload_ms") is not None
            and baseline.get("fresh_process_reload_ms") is not None
            and current["fresh_process_reload_ms"] < baseline["fresh_process_reload_ms"]
        ),
        "summed_working_set": current_memory["peak_working_set_bytes"] < baseline_memory["peak_working_set_bytes"],
        "summed_private_bytes": current_private < baseline_private,
    }
    if not any(improvements.values()):
        failures.append("mmap shows no cold-load or summed-RSS improvement over matched heap baseline")
    return {
        "kind": "mmap-format",
        "passed": not failures,
        "quality_tolerance": 0.005,
        "latency_limits": {"p50": 1.25, "p95": 1.25, "mean": 1.25, "first_recall": 1.25, "reload": 1.25},
        "memory_limit": 1.10,
        "improvements": improvements,
        "baseline": str(baseline_path),
        "failures": failures,
    }


def compare_dense_cutover(current: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    for subset, expected in reference["quality"].items():
        actual = current["quality"].get(subset)
        if actual is None:
            failures.append(f"missing native quality subset {subset}")
            continue
        for metric in ("ndcg", "recall10", "mrr", "hit10"):
            if abs(actual[metric] - expected[metric]) > 0.005:
                failures.append(f"{subset}.{metric} differs by more than 0.005")
    return {
        "kind": "python-cutover",
        "passed": not failures,
        "quality_tolerance": 0.005,
        "native_latency_ms": current["latency_ms"],
        "python_latency_ms": reference["latency_ms"],
        "failures": failures,
    }


def process_memory(pid: int) -> dict[str, int] | None:
    if os.name != "nt":
        return None
    import ctypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    handle = ctypes.windll.kernel32.OpenProcess(0x0410, False, pid)
    if not handle:
        return None
    try:
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return {
            "working_set_bytes": int(counters.WorkingSetSize),
            "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
            "private_bytes": int(counters.PrivateUsage),
        }
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def process_tree_pids(roots: list[int]) -> list[int]:
    if os.name != "nt":
        return roots
    import ctypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_ulong),
            ("cntUsage", ctypes.c_ulong),
            ("th32ProcessID", ctypes.c_ulong),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", ctypes.c_ulong),
            ("cntThreads", ctypes.c_ulong),
            ("th32ParentProcessID", ctypes.c_ulong),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.c_ulong),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    snapshot = ctypes.windll.kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snapshot == -1:
        return roots
    try:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(entry)
        parents: dict[int, int] = {}
        if ctypes.windll.kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            while True:
                parents[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                if not ctypes.windll.kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                    break
        result = set(roots)
        changed = True
        while changed:
            changed = False
            for pid, parent in parents.items():
                if parent in result and pid not in result:
                    result.add(pid)
                    changed = True
        return sorted(result)
    finally:
        ctypes.windll.kernel32.CloseHandle(snapshot)


def native_memory_snapshot(home: Path, proc: subprocess.Popen[str]) -> dict[str, Any]:
    pids = [proc.pid]
    locator_path = home / "run" / "endpoint.json"
    try:
        locator = json.loads(locator_path.read_text(encoding="utf-8"))
        pids.append(int(locator["pid"]))
    except (OSError, KeyError, TypeError, ValueError):
        pass
    pids = process_tree_pids(list(dict.fromkeys(pids)))
    samples = [memory for pid in dict.fromkeys(pids) if (memory := process_memory(pid)) is not None]
    return {
        "processes": samples,
        "working_set_bytes": sum(item["working_set_bytes"] for item in samples),
        "private_bytes": sum(item["private_bytes"] for item in samples),
        "process_peak_working_set_bytes": sum(
            item["peak_working_set_bytes"] for item in samples
        ),
    }


def dense_storage_stats(root: Path) -> dict[str, int]:
    project = root / "projects" / "locomo"
    files = [path for path in project.glob("rust_dense_*") if path.is_file()]
    vector_bytes = sum(path.stat().st_size for path in files if path.name.startswith("rust_dense_vectors"))
    ids_bytes = sum(path.stat().st_size for path in files if path.name.startswith("rust_dense_ids"))
    return {
        "artifact_files": len(files),
        "artifact_bytes": sum(path.stat().st_size for path in files),
        "vector_payload_bytes": vector_bytes,
        "id_payload_bytes": ids_bytes,
        "manifest_count": len(list(project.glob("rust_dense_index.g*.m*.a*.json"))),
    }


def summarize_timing(path: Path) -> dict[str, Any]:
    records_by_stage: dict[str, list[float]] = {}
    if not path.is_file():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        stage = record.get("stage")
        elapsed = record.get("elapsed_ms")
        if isinstance(stage, str) and isinstance(elapsed, (int, float)):
            records_by_stage.setdefault(stage, []).append(float(elapsed))
    summary: dict[str, Any] = {}
    for stage, values in records_by_stage.items():
        values.sort()
        summary[stage] = {
            "count": len(values),
            "p50_ms": values[len(values) // 2],
            "p95_ms": values[int(len(values) * 0.95)],
            "mean_ms": statistics.fmean(values),
        }
    return summary


def run_benchmark(
    output: Path,
    baseline: Path | None,
    *,
    dense: bool = False,
    backend: str = "fixed",
    python_reference: bool = False,
    storage: str = "mmap",
    timing: bool = False,
) -> tuple[dict[str, Any], int]:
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

    target_dir = Path(os.environ.get("MMEM_NATIVE_TARGET_DIR", str(ROOT / "native" / "target")))
    profile = os.environ.get("MMEM_NATIVE_PROFILE", "release").strip().lower()
    binary = target_dir / profile / "mmem.exe"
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
        "MMEM_RUNTIME_WORKER_BACKEND": backend,
        "MMEM_NATIVE_DENSE_STORAGE": storage,
        "MMEM_PYTHON": sys.executable,
        "MMEM_HOST_IDLE_TTL_SECS": "600",
        "MMEM_MODEL_IDLE_TTL_SECS": "600",
    })
    timing_path = home / "runtime-timing.jsonl"
    if timing:
        env["MMEM_RUNTIME_TIMING_FILE"] = str(timing_path)
    proc: subprocess.Popen[str] | None = None
    try:
        observation_ids: dict[str, str] = {}
        store = TraceStore(root=root)
        seed_start = time.perf_counter()
        for doc_id, content in zip(doc_ids, docs, strict=True):
            unit = store.append(TraceUnit.create(session_id="corpus", project="locomo", content=content))
            observation_ids[doc_id] = unit.id
        seed_ms = (time.perf_counter() - seed_start) * 1000

        def spawn_process() -> subprocess.Popen[str]:
            return subprocess.Popen(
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

        proc = spawn_process()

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
            "query": queries[0][2], "project": "locomo", "dense": dense, "limit": 10,
        }))
        first_ms = (time.perf_counter() - first_start) * 1000
        request_id += 1
        memory_samples = [native_memory_snapshot(home, proc)]
        fresh_reload_ms = None
        if dense:
            if proc.stdin is not None:
                proc.stdin.close()
            subprocess.run(
                [str(binary), "--home", str(home), "stop"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            proc.terminate()
            proc.wait(timeout=15)
            reload_start = time.perf_counter()
            proc = spawn_process()
            read_payload(call(request_id, "memory_recall", {
                "query": queries[0][2], "project": "locomo", "dense": True, "limit": 10,
            }))
            fresh_reload_ms = (time.perf_counter() - reload_start) * 1000
            request_id += 1
            memory_samples.append(native_memory_snapshot(home, proc))

        timings: list[float] = []
        metrics = {
            subset: {"n": 0, "ndcg": 0.0, "recall10": 0.0, "mrr": 0.0, "hit10": 0.0}
            for subset in SUBSETS
        }
        per_query: list[dict[str, Any]] = []
        for subset, query_id, text in queries:
            start = time.perf_counter()
            hits = read_payload(call(request_id, "memory_recall", {
                "query": text, "project": "locomo", "dense": dense, "limit": 10,
            }))
            elapsed_ms = (time.perf_counter() - start) * 1000
            timings.append(elapsed_ms)
            memory_samples.append(native_memory_snapshot(home, proc))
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
        storage_stats = dense_storage_stats(root)
        result: dict[str, Any] = {
            "query_count": len(queries),
            "subset_counts": subset_counts,
            "excluded_queries": excluded,
            "seed_ms_excluded_from_recall": seed_ms,
            "first_recall_after_spawn_ms": first_ms,
            "fresh_process_reload_ms": fresh_reload_ms,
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
            "storage": storage_stats,
            "memory": {
                "samples": len(memory_samples),
                "peak_working_set_bytes": max(
                    (sample["working_set_bytes"] for sample in memory_samples), default=0
                ),
                "private_bytes": max((sample["private_bytes"] for sample in memory_samples), default=0),
                "peak_private_bytes": max(
                    (sample["private_bytes"] for sample in memory_samples), default=0
                ),
                "mapped_file_bytes": storage_stats["vector_payload_bytes"],
                "mapped_file_residency_bytes": None,
                "accounting": "peak of summed current working/private bytes across the native process tree",
            },
            "timing_enabled": timing,
            "stage_timing": summarize_timing(timing_path) if timing else {},
        }
        if python_reference:
            result["python_bm25_dense"] = run_python_bm25_dense(docs, doc_ids, queries, qrels)
            result["cutover_gate"] = compare_dense_cutover(result, result["python_bm25_dense"])
        gate = None
        if baseline is not None:
            gate = (
                compare_dense_format_baseline(result, baseline)
                if dense
                else compare_baseline(result, baseline)
            )
        command = [
            sys.executable,
            str(Path(__file__).relative_to(ROOT)),
            "--output",
            str(output),
        ]
        if baseline is not None:
            command.extend(["--baseline", str(baseline)])
        if dense:
            command.extend(["--dense", "--backend", backend, "--storage", storage])
            if python_reference:
                command.append("--python-reference")
        if timing:
            command.append("--timing")
        manifest = {
            "schema_version": 1,
            "benchmark": "locomo-phase4-native-bm25-dense" if dense else "locomo-phase3-native-resident-bm25",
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
            "command": command,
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
                "fresh_process_reload": "stop the first host, spawn a fresh native MCP/host process, then time one dense recall against the published mmap artifact",
                "warm_queries": "same native MCP process, one request per query, after first recall; p50/p95/mean use response wall time",
                "stage_timing": "disabled by default; enabled with --timing and written by Rust host and Python worker",
                "dense": dense,
                "worker_backend": backend,
                "python_reference": python_reference,
                "storage": storage,
                "memory": "sum current working/private bytes across all process-tree members per sample; mapped_file_bytes is on-disk artifact bytes, not resident pages",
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
            subprocess.run(
                [str(binary), "--home", str(home), "stop"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            proc.terminate()
            proc.wait(timeout=15)
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(home, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--backend", default="fixed")
    parser.add_argument("--python-reference", action="store_true")
    parser.add_argument("--storage", choices=("mmap", "heap"), default="mmap")
    parser.add_argument("--timing", action="store_true", help="persist per-stage timing records")
    args = parser.parse_args()
    document, status = run_benchmark(
        args.output,
        args.baseline,
        dense=args.dense,
        backend=args.backend,
        python_reference=args.python_reference,
        storage=args.storage,
        timing=args.timing,
    )
    print(json.dumps({
        "output": str(args.output.resolve()),
        "query_count": document["result"]["query_count"],
        "first_recall_after_spawn_ms": document["result"]["first_recall_after_spawn_ms"],
        "fresh_process_reload_ms": document["result"].get("fresh_process_reload_ms"),
        "latency_ms": document["result"]["latency_ms"],
        "gate": document["gate"],
    }, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
