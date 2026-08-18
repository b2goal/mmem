# mmem runtime lifecycle proof

This crate is the non-production Phase 1 proof from
`docs/RUST-ZEROMQ-ARCHITECTURE.md`. It keeps the existing Python daemon and
MCP implementation untouched while proving the new ownership boundary:

```text
Rust shim -> Rust host -> ZeroMQ DEALER/ROUTER -> Python fixed worker
```

The worker is started only for the first `embed` request. The host owns the
worker child, lease/idle state, locator publication, and shutdown. The worker
does not open the mmem store or spawn descendants.

## Local smoke test

The Rust toolchain and a vendored libzmq build are required:

```text
cargo run --manifest-path native/mmem-runtime/Cargo.toml -- doctor --home .temp/runtime
cargo run --manifest-path native/mmem-runtime/Cargo.toml -- embed --home .temp/runtime hello
cargo run --manifest-path native/mmem-runtime/Cargo.toml -- doctor --home .temp/runtime
cargo run --manifest-path native/mmem-runtime/Cargo.toml -- stop --home .temp/runtime
```

Install the worker-only Python extras in the environment used by the host:

```text
pip install -e ".[worker]"
```

This proof deliberately does not implement MCP forwarding, store ownership,
Windows Job Objects, artifact spooling, or production packaging. Those are
later migration phases and remain behind the Python oracle until parity tests
exist.

