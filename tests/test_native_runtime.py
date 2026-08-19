"""Parity/contract smoke tests for the optional native runtime binary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mmem.services import TOOL_NAMES
from mmem.index.dense_store import DenseStore


ROOT = Path(__file__).resolve().parents[1]
NATIVE_BINARY = ROOT / "native" / "target" / "debug" / "mmem.exe"


def _run_native(
    args: list[str],
    *,
    data_dir: Path,
    input_text: str,
    timeout: float = 30.0,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    if not NATIVE_BINARY.exists():
        pytest.skip("native runtime binary is not built")
    env = os.environ.copy()
    env.update(
        {
            "MMEM_DATA_DIR": str(data_dir),
            "MMEM_PYTHON": sys.executable,
            "MMEM_RUNTIME_WORKER_BACKEND": "fixed",
            "MMEM_HOST_IDLE_TTL_SECS": "1",
            "MMEM_MODEL_IDLE_TTL_SECS": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [str(NATIVE_BINARY), *args],
        cwd=ROOT,
        input=input_text,
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def test_native_mcp_contract_and_write_retrieval(tmp_path: Path) -> None:
    home = tmp_path / "runtime"
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2026-07-28"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_observe",
                "arguments": {"content": "native Rust parity trace", "project": "mmem"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": {"query": "Rust parity", "project": "mmem", "dense": False},
            },
        },
    ]
    request_text = "\n".join(json.dumps(request) for request in requests) + "\n"
    result = _run_native(["--home", str(home), "mcp"], data_dir=tmp_path / "data", input_text=request_text)
    assert result.returncode == 0, result.stderr
    responses = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    tools = responses[1]["result"]["tools"]
    assert responses[0]["result"]["protocolVersion"] == "2026-07-28"
    assert "project-scoped evidence memory" in responses[0]["result"]["instructions"]
    assert [tool["name"] for tool in tools] == TOOL_NAMES
    assert all(tool["inputSchema"]["type"] == "object" for tool in tools)
    assert all(tool["title"] == tool["name"] for tool in tools)
    observe_schema = next(tool["inputSchema"] for tool in tools if tool["name"] == "memory_observe")
    assert observe_schema["required"] == ["content", "project"]
    assert observe_schema["properties"]["session_id"]["default"] == ""
    explain_schema = next(tool["inputSchema"] for tool in tools if tool["name"] == "zeromem_explain")
    assert "required" not in explain_schema
    assert responses[2]["result"]["isError"] is False
    assert "native Rust parity trace" in responses[3]["result"]["content"][0]["text"]


def test_native_mcp_readiness_cache_recovers_after_host_restart(tmp_path: Path) -> None:
    if not NATIVE_BINARY.exists():
        pytest.skip("native runtime binary is not built")
    home = tmp_path / "runtime"
    data_dir = tmp_path / "data"
    timing_file = tmp_path / "timing.jsonl"
    env = os.environ.copy()
    env.update(
        {
            "MMEM_DATA_DIR": str(data_dir),
            "MMEM_PYTHON": sys.executable,
            "MMEM_RUNTIME_WORKER_BACKEND": "fixed",
            "MMEM_RUNTIME_TIMING_FILE": str(timing_file),
            "MMEM_HOST_IDLE_TTL_SECS": "600",
            "MMEM_MODEL_IDLE_TTL_SECS": "600",
        }
    )
    process = subprocess.Popen(
        [str(NATIVE_BINARY), "--home", str(home), "mcp"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )

    def call(request_id: int, content: str) -> dict:
        assert process.stdin is not None
        assert process.stdout is not None
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {
                "name": "memory_observe",
                "arguments": {"content": content, "project": "mmem"},
            },
        }
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        assert line, "native MCP must answer each request"
        return json.loads(line)

    try:
        first = call(1, "readiness cache before restart")
        assert first["result"]["isError"] is False

        stopped = subprocess.run(
            [str(NATIVE_BINARY), "--home", str(home), "stop"],
            cwd=ROOT,
            input="",
            text=True,
            capture_output=True,
            env=env,
            timeout=10,
            check=False,
        )
        assert stopped.returncode == 0, stopped.stderr

        second = call(2, "readiness cache after restart")
        assert second["result"]["isError"] is False
        stopped_again = subprocess.run(
            [str(NATIVE_BINARY), "--home", str(home), "stop"],
            cwd=ROOT,
            input="",
            text=True,
            capture_output=True,
            env=env,
            timeout=10,
            check=False,
        )
        assert stopped_again.returncode == 0, stopped_again.stderr
    finally:
        if process.stdin is not None:
            process.stdin.close()
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)

    records = [json.loads(line) for line in timing_file.read_text(encoding="utf-8").splitlines()]
    health_requests = [
        record
        for record in records
        if record.get("stage") == "host.request" and record.get("op") == "health"
    ]
    assert len(health_requests) == 2, "one health probe per host generation"


def test_native_mcp_rejects_unsupported_protocol_version(tmp_path: Path) -> None:
    home = tmp_path / "runtime"
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "1900-01-01"},
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    result = _run_native(
        ["--home", str(home), "mcp"],
        data_dir=tmp_path / "data",
        input_text="\n".join(json.dumps(request) for request in requests) + "\n",
    )
    assert result.returncode == 0, result.stderr
    responses = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    assert responses[0]["error"]["code"] == -32022
    assert responses[0]["error"]["data"] == {
        "supported": ["2026-07-28", "2025-11-25", "2025-06-18"],
        "requested": "1900-01-01",
    }
    assert len(responses[1]["result"]["tools"]) == len(TOOL_NAMES)


def test_native_mcp_returns_parse_error_without_polluting_stdout(tmp_path: Path) -> None:
    home = tmp_path / "runtime"
    result = _run_native(
        ["--home", str(home), "mcp"],
        data_dir=tmp_path / "data",
        input_text="not-json\n",
    )
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert response["error"]["code"] == -32700
    assert result.stderr == ""

def test_native_hook_is_fail_open_and_persists_observation(tmp_path: Path) -> None:
    home = tmp_path / "runtime"
    payload = {
        "event": "postToolUse",
        "session_id": "native-hook-test",
        "tool_name": "Shell",
        "tool_input": {"command": "cargo test"},
        "tool_output": "passed",
        "cwd": str(ROOT),
    }
    result = _run_native(
        ["--home", str(home), "hook"],
        data_dir=tmp_path / "data",
        input_text=json.dumps(payload),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {}
    traces = list((tmp_path / "data" / "projects").rglob("*.jsonl"))
    assert len(traces) == 1
    record = json.loads(traces[0].read_text(encoding="utf-8").splitlines()[0])
    assert record["hook_type"] == "post_tool_use"
    assert record["metadata"]["tool_name"] == "Shell"


@pytest.mark.parametrize("tool_name", ["memory_recall", "memory_save", "zeromem_explain"])
def test_native_hook_ignores_internal_memory_tools(tmp_path: Path, tool_name: str) -> None:
    home = tmp_path / "runtime"
    payload = {
        "hook_event_name": "PostToolUse",
        "session_id": "native-hook-internal-tool",
        "tool_name": tool_name,
        "tool_input": {"query": "internal"},
        "tool_output": "ignored",
        "cwd": str(ROOT),
    }
    result = _run_native(
        ["--home", str(home), "hook"],
        data_dir=tmp_path / "data",
        input_text=json.dumps(payload),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {}
    assert not list((tmp_path / "data" / "projects").rglob("*.jsonl"))


def test_native_hook_dlq_can_be_drained(tmp_path: Path) -> None:
    home = tmp_path / "runtime"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    queued = {
        "project": "mmem",
        "session_id": "dlq-session",
        "hook_type": "post_tool_use",
        "source_type": "observation",
        "metadata": {"source": "dlq-test"},
        "content": "queued hook record",
    }
    (data_dir / "hook-dlq.jsonl").write_text(json.dumps(queued) + "\n", encoding="utf-8")
    pending = dict(queued, content="queued pending hook record")
    (data_dir / "hook-dlq.pending.12345.jsonl").write_text(
        json.dumps(pending) + "\n", encoding="utf-8"
    )
    recovery = dict(queued, content="recovered partial hook record")
    (data_dir / "hook-dlq.recovery.part").write_text(
        json.dumps(recovery) + "\n", encoding="utf-8"
    )
    result = _run_native(
        ["--home", str(home), "hook", "--drain"],
        data_dir=data_dir,
        input_text="",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"drained": 3, "remaining": 0}
    assert not (data_dir / "hook-dlq.jsonl").exists()
    assert not (data_dir / "hook-dlq.pending.12345.jsonl").exists()
    assert not (data_dir / "hook-dlq.recovery.part").exists()


def test_native_dense_recall_builds_versioned_index(tmp_path: Path) -> None:
    home = tmp_path / "runtime"
    data_dir = tmp_path / "data"
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_observe",
                "arguments": {"content": "fixed dense lifecycle evidence", "project": "mmem", "session_id": "dense-test"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": {"query": "dense lifecycle", "project": "mmem"},
            },
        },
    ]
    result = _run_native(
        ["--home", str(home), "mcp"],
        data_dir=data_dir,
        input_text="\n".join(json.dumps(request) for request in requests) + "\n",
    )
    assert result.returncode == 0, result.stderr
    responses = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    assert responses[1]["result"]["isError"] is False
    indexes = sorted((data_dir / "projects" / "mmem").glob("rust_dense_index.g*.m*.json"))
    assert indexes, "dense recall must publish a generation/contract artifact"
    index = indexes[-1]
    metadata = json.loads(index.read_text(encoding="utf-8"))
    assert metadata["version"] == 2
    assert metadata["model_identity"] == "fixed/hash/v1"
    assert metadata["normalization"] == "l2"
    vector_path = index.parent / metadata["vectors_file"]
    ids_path = index.parent / metadata["ids_file"]
    assert vector_path.suffix == ".bin"
    assert ids_path.suffix == ".bin"
    assert vector_path.read_bytes()[:8] == b"MMEMVEC1"
    assert ids_path.read_bytes()[:8] == b"MMEMIDS1"
    assert vector_path.stat().st_size == metadata["vectors_bytes"]
    assert ids_path.stat().st_size == metadata["ids_bytes"]
    python_manifest, ids, matrix = DenseStore(root=data_dir).read_native_artifact("mmem", index)
    assert python_manifest["vectors_file"] == metadata["vectors_file"]
    assert len(ids) == 1
    assert matrix.shape == (1, metadata["dimension"])
    assert float(matrix[0] @ matrix[0]) == pytest.approx(1.0, abs=1e-5)


def test_native_reads_python_written_shared_dense_artifact(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    DenseStore(root=data_dir).write_native_artifact(
        "mmem",
        model_identity="python-fixture/v1",
        dimension=2,
        content_generation=[["mmem", 1]],
        unit_ids=["python-a", "python-b"],
        vectors=[[1.0, 0.0], [0.0, 1.0]],
    )
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "zeromem_explain",
            "arguments": {"project": "mmem", "query": "shared fixture"},
        },
    }
    result = _run_native(
        ["--home", str(tmp_path / "runtime"), "mcp"],
        data_dir=data_dir,
        input_text=json.dumps(request) + "\n",
    )
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout.strip())
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload["dense_indexed"] == 2


def test_python_rejects_corrupt_shared_dense_checksum(tmp_path: Path) -> None:
    store = DenseStore(root=tmp_path / "data")
    manifest = store.write_native_artifact(
        "mmem",
        model_identity="python-fixture/v1",
        dimension=2,
        content_generation=[["mmem", 1]],
        unit_ids=["python-a"],
        vectors=[[1.0, 0.0]],
    )
    vector_path = manifest.parent / json.loads(manifest.read_text(encoding="utf-8"))["vectors_file"]
    corrupted = bytearray(vector_path.read_bytes())
    corrupted[-1] ^= 0x01
    vector_path.write_bytes(corrupted)
    with pytest.raises(ValueError, match="checksum"):
        store.read_native_artifact("mmem", manifest)


def test_python_pruning_does_not_follow_manifest_path_outside_project(tmp_path: Path) -> None:
    store = DenseStore(root=tmp_path / "data")
    kwargs = {
        "project": "mmem",
        "model_identity": "python-fixture/v1",
        "dimension": 2,
        "unit_ids": ["python-a"],
        "vectors": [[1.0, 0.0]],
    }
    first = store.write_native_artifact(content_generation=[["mmem", 1]], **kwargs)
    store.write_native_artifact(content_generation=[["mmem", 2]], **kwargs)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"must survive")
    first_data = json.loads(first.read_text(encoding="utf-8"))
    first_data["vectors_file"] = str(outside)
    first.write_text(json.dumps(first_data), encoding="utf-8")

    store.write_native_artifact(content_generation=[["mmem", 3]], **kwargs)

    assert outside.read_bytes() == b"must survive"
