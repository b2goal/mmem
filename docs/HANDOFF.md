# mmem Project Handoff

**Updated:** 2026-08-18
**Branch:** `codex/refactor-prep`
**HEAD:** `535accd` (`fix(hooks): publish DLQ survivors before cleanup`)

This is the current handoff for the Rust + ZeroMQ + Python worker migration.
Read it together with
[`docs/RUST-ZEROMQ-ARCHITECTURE.md`](RUST-ZEROMQ-ARCHITECTURE.md).

## Current decision

The native runtime is an **opt-in experimental/migration baseline**. Python
remains the default and rollback/oracle path. Do not switch the normal Cursor
configuration to Rust by default yet.

The same Epicurus reviewer completed a delta-only review loop and returned
**PASS / GO** for this scoped baseline. Python `DualViewRetriever` graph and
hierarchy parity is explicitly a future migration gate, not a blocker for the
current opt-in slice.

## Implemented

- Rust host with local control protocol and lifecycle leases.
- ZeroMQ DEALER/ROUTER bridge to `mmem.model_worker`.
- Worker identity handshake, deadline propagation, cancellation, and model
  identity validation.
- Windows worker ownership with a suspended child, Job Object attachment, and
  resume after ownership is established.
- Native MCP JSON-RPC server with protocol negotiation, tool titles, schemas,
  required/default parity, validation, and deterministic tool ordering.
- Native fail-open hooks with `memory_observe` forwarding and a durable DLQ.
- DLQ locking, concurrent drain serialization, unique atomic pending files,
  crash recovery for `.part` files, and durable survivor publication before
  source cleanup.
- Native JSONL/SQLite store, BM25 retrieval, and optional OpenVINO dense
  indexing.
- Dense index metadata validation for model identity, dimension, version, and
  L2 normalization.
- Default dense model:
  `xuanthanh318/bge-m3-int4-asym-g64-openvino` with the pinned revision in
  `src/mmem/config.py`.

## Important scope boundaries

1. Python is still the production/default implementation and oracle.
2. Native retrieval currently uses a separate Rust dense-index format and does
   not yet port the full Python graph/hierarchy `DualViewRetriever` path.
3. A crash after a successful hook replay can cause duplicate replay, but the
   DLQ transaction is designed to avoid record loss; idempotency is a future
   hardening item.
4. Build the release binary before using the native Cursor configuration.
5. Keep a rollback path to `.cursor/mcp.json` and `.cursor/hooks.json`.

## Verification status

Last verified successfully:

```text
Python pytest                         145 passed
Rust cargo fmt --check                passed
Rust cargo test                       1/1 passed
Rust release build                    passed
Python pip check                      No broken requirements
OpenVINO CPU release smoke            passed
```

The OpenVINO smoke used the Rust release host, ZeroMQ, the Python worker, and
the default BGE-M3 OpenVINO model. No `mmem.exe` process remained afterward.

Run the gates from the repository root in PowerShell:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& C:\Users\thanh\.cargo\bin\cargo.exe fmt --manifest-path native\Cargo.toml -- --check
& C:\Users\thanh\.cargo\bin\cargo.exe test --manifest-path native\Cargo.toml
& C:\Users\thanh\.cargo\bin\cargo.exe build --manifest-path native\Cargo.toml --release
& .\.venv\Scripts\python.exe -m pip check
```

## Relevant commits

- `bad195d` — dense index identity/normalization and BM25/fusion alignment.
- `5b6b4e2` — MCP protocol validation and initial DLQ drain.
- `bb50da4` — worker cancellation and Windows Job Object lifecycle race fix.
- `5fe8da8` — MCP schema parity and lossless DLQ locking baseline.
- `7fbd1a7` — serialized DLQ drains.
- `21f639c` — crash recovery queues and survivor preservation.
- `4fdfc9e` — atomic DLQ lock-owner publication.
- `535accd` — durable survivor publication before DLQ cleanup.

## Next work

1. Add fault-injection/concurrency tests around DLQ crash boundaries.
2. Port or explicitly bridge native graph/hierarchy retrieval to the Python
   oracle before any default cutover.
3. Define compatibility/version migration between Rust and Python dense-index
   formats.
4. Add a canary/rollback switch and document native runtime rollout for
   Cursor.
5. Continue MCP hook/observe data curation and later add durable MCP save-hook
   workflows where explicitly requested.

## Working-tree safety

At handoff time, the only intentional working-tree entries are:

```text
A  docs/RUST-ZEROMQ-ARCHITECTURE.md   # user-owned RFC, staged; do not reset
?? .agents/                           # user-owned local agent configuration
```

Preserve both entries. Do not use a broad reset or checkout operation.
