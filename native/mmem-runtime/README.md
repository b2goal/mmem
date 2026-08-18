# mmem native runtime

This crate is the Windows-first Rust host for the Rust + ZeroMQ migration in
`docs/RUST-ZEROMQ-ARCHITECTURE.md`. It keeps the Python process responsible
only for tokenizer/model inference:

```text
MCP stdio / hook -> Rust shim -> Rust host -> ZeroMQ DEALER/ROUTER -> Python worker
                                      └── JSONL + SQLite store/index/retrieval
```

The host is resident on demand, has independent host/model idle TTLs, and
owns the Python worker with a Windows Job Object. If the host is terminated,
the Job Object closes and kills the worker tree. No OS service or startup
registration is used.

## Build and test

```text
cargo check --manifest-path native/Cargo.toml
cargo test --manifest-path native/Cargo.toml
cargo build --manifest-path native/Cargo.toml --release
```

The Python environment used by the host needs the worker extras:

```text
pip install -e ".[worker,openvino]"
```

## Lifecycle smoke test

Use the project-local data directory and select `fixed` only for a fast
lifecycle test:

```text
$env:MMEM_DATA_DIR = "$pwd/.temp/native-data"
$env:MMEM_RUNTIME_WORKER_BACKEND = "fixed"
cargo run --manifest-path native/Cargo.toml -- --home .temp/native-home doctor
cargo run --manifest-path native/Cargo.toml -- --home .temp/native-home embed hello
cargo run --manifest-path native/Cargo.toml -- --home .temp/native-home doctor
cargo run --manifest-path native/Cargo.toml -- --home .temp/native-home stop
```

For the real pinned dense model:

```text
$env:MMEM_PYTHON = "$pwd/.venv/Scripts/python.exe"
$env:MMEM_RUNTIME_WORKER_BACKEND = "openvino"
$env:MMEM_EMBED_BACKEND = "openvino"
$env:MMEM_OV_DEVICE = "GPU"
cargo run --manifest-path native/Cargo.toml -- --home .temp/native-home embed "OpenVINO smoke"
```

`openvino` is the host default when no backend selector is supplied. Direct
Python worker tests omit the selector and therefore use the deterministic
fixed backend.

## Native MCP and hooks

The native adapter keeps the existing tool names, schemas, JSON-RPC response
shape, JIT curation prompt, and hook event mapping:

```text
cargo run --manifest-path native/Cargo.toml -- --home .temp/native-home mcp
echo '{"event":"postToolUse","tool_name":"Shell"}' | cargo run --manifest-path native/Cargo.toml -- --home .temp/native-home hook
```

`tools/list` never starts the model. `memory_observe` and hooks only append to
the store; dense indexing is lazy on retrieval/rebuild. Hook failures are
fail-open and append to `<MMEM_DATA_DIR>/hook-dlq.jsonl` when the host cannot
be reached.

The project keeps Python `.cursor/mcp.json` and the Node hook bridge as the
default rollback path until native parity is accepted. Point a local Cursor
configuration at `native/target/release/mmem.exe mcp` and use the equivalent
`mmem hook` command only after building the release binary.
