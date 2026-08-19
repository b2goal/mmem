use crate::paths::{locator_path, lock_path, run_dir};
use crate::store::{trim_token_budget, NativeStore};
use crate::timing;
use crate::worker::WorkerClient;
use polling::{Event, Events, Poller};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

const CONTROL_PROTOCOL_VERSION: u8 = 1;

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Locator {
    pub version: u8,
    pub endpoint: String,
    pub pid: u32,
    pub instance_id: String,
    pub started_at: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ControlRequest {
    pub version: u8,
    pub request_id: String,
    pub op: String,
    pub payload: Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ControlResponse {
    pub version: u8,
    pub request_id: String,
    pub ok: bool,
    pub payload: Value,
    pub error: Option<String>,
}

pub struct HostState {
    pub started: Instant,
    pub last_activity: Instant,
    pub last_model_activity: Option<Instant>,
    pub active_leases: HashMap<String, Instant>,
    pub in_flight: bool,
    pub stopping: bool,
    pub host_idle_ttl: Duration,
    pub model_idle_ttl: Duration,
    pub lease_ttl: Duration,
    pub worker: Option<WorkerClient>,
    pub store: NativeStore,
    pub instance_id: String,
}

pub fn control_request(op: &str, payload: Value) -> ControlRequest {
    ControlRequest {
        version: CONTROL_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        op: op.to_owned(),
        payload,
    }
}

pub fn send(home: &Path, request: ControlRequest) -> Result<ControlResponse, String> {
    let locator = read_locator(home)?.ok_or_else(|| "mmem host is not running".to_owned())?;
    send_to_locator(&locator, &request)
}

pub fn send_to_locator(
    locator: &Locator,
    request: &ControlRequest,
) -> Result<ControlResponse, String> {
    let mut stream = TcpStream::connect(&locator.endpoint)
        .map_err(|err| format!("connect mmem host {}: {err}", locator.endpoint))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(125)))
        .map_err(|err| format!("set host read timeout: {err}"))?;
    let encoded =
        serde_json::to_vec(request).map_err(|err| format!("encode control request: {err}"))?;
    stream
        .write_all(&encoded)
        .and_then(|_| stream.shutdown(Shutdown::Write))
        .map_err(|err| format!("send control request: {err}"))?;
    let mut body = Vec::new();
    stream
        .read_to_end(&mut body)
        .map_err(|err| format!("read host response: {err}"))?;
    serde_json::from_slice(&body).map_err(|err| format!("decode host response: {err}"))
}

pub fn ensure(home: &Path, timeout: Duration) -> Result<Locator, String> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(locator) = read_locator(home)? {
            if let Ok(response) = send(home, control_request("health", json!({}))) {
                if valid_health(&locator, &response) {
                    return Ok(locator);
                }
            }
            let _ = remove_locator_if(&locator_path(home), &locator.instance_id);
        }

        if try_acquire_lock(home)? {
            let executable =
                std::env::current_exe().map_err(|err| format!("find mmem runtime: {err}"))?;
            if let Err(err) = CommandExt::spawn_host(&executable, home) {
                let _ = remove_lock(home);
                return Err(err);
            }
        }

        while Instant::now() < deadline {
            if let Some(locator) = read_locator(home)? {
                if let Ok(response) = send(home, control_request("health", json!({}))) {
                    if valid_health(&locator, &response) {
                        return Ok(locator);
                    }
                }
            }
            // Waiting for a newly spawned host is a lifecycle backoff, not a
            // request-path poll. Park the thread without scheduling a wakeup
            // tick in the resident host loop.
            thread::park_timeout(Duration::from_millis(50));
        }
        return Err("mmem host did not become ready before timeout".to_owned());
    }
}

pub fn run(
    home: &Path,
    host_idle_ttl: Duration,
    model_idle_ttl: Duration,
    python: &str,
) -> Result<(), String> {
    let store = NativeStore::from_env()?;
    fs::create_dir_all(run_dir(home)).map_err(|err| format!("create runtime directory: {err}"))?;
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).map_err(|err| format!("bind host endpoint: {err}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|err| format!("set host listener mode: {err}"))?;
    let poller = Poller::new().map_err(|err| format!("create host readiness poller: {err}"))?;
    const LISTENER_KEY: usize = 1;
    unsafe {
        poller
            .add(&listener, Event::readable(LISTENER_KEY))
            .map_err(|err| format!("register host listener: {err}"))?;
    }
    let mut events = Events::new();
    let endpoint = listener
        .local_addr()
        .map_err(|err| format!("read host endpoint: {err}"))?;
    let locator = Locator {
        version: CONTROL_PROTOCOL_VERSION,
        endpoint: endpoint.to_string(),
        pid: std::process::id(),
        instance_id: Uuid::new_v4().to_string(),
        started_at: unix_seconds(),
    };
    write_locator(home, &locator)?;
    // The lock remains held until the endpoint is published. This closes the
    // race where a second shim could spawn another host between process spawn
    // and locator publication.
    remove_lock(home)?;

    let mut state = HostState {
        started: Instant::now(),
        last_activity: Instant::now(),
        last_model_activity: None,
        active_leases: HashMap::new(),
        in_flight: false,
        stopping: false,
        host_idle_ttl,
        model_idle_ttl,
        lease_ttl: env_duration_secs("MMEM_LEASE_TTL_SECS", 30),
        worker: None,
        store,
        instance_id: locator.instance_id.clone(),
    };

    loop {
        expire_leases(&mut state);
        maybe_unload_worker(&mut state);
        if state.stopping || host_expired(&state) {
            shutdown_worker(&mut state);
            break;
        }

        events.clear();
        poller
            .wait(&mut events, next_maintenance_timeout(&state))
            .map_err(|err| format!("wait for host readiness: {err}"))?;

        for event in events.iter() {
            if event.key != LISTENER_KEY || !event.readable {
                continue;
            }
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream
                            .set_nonblocking(false)
                            .map_err(|err| format!("set control stream blocking mode: {err}"))?;
                        let response = handle_connection(&mut stream, &mut state, python);
                        let encoded = serde_json::to_vec(&response)
                            .map_err(|err| format!("encode host response: {err}"))?;
                        let _ = stream.write_all(&encoded);
                        let _ = stream.shutdown(Shutdown::Both);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(err) => return Err(format!("accept host request: {err}")),
                }
            }
        }
        poller
            .modify(&listener, Event::readable(LISTENER_KEY))
            .map_err(|err| format!("re-arm host listener: {err}"))?;
    }

    poller
        .delete(&listener)
        .map_err(|err| format!("unregister host listener: {err}"))?;
    remove_locator_if(&locator_path(home), &locator.instance_id)?;
    Ok(())
}

fn handle_connection(
    stream: &mut TcpStream,
    state: &mut HostState,
    python: &str,
) -> ControlResponse {
    let mut body = Vec::new();
    let request_id = match stream.read_to_end(&mut body) {
        Ok(_) => "unknown".to_owned(),
        Err(err) => {
            return error_response("unknown".to_owned(), format!("read control request: {err}"))
        }
    };
    let request: ControlRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => return error_response(request_id, format!("invalid control request: {err}")),
    };
    if request.version != CONTROL_PROTOCOL_VERSION {
        return error_response(
            request.request_id,
            "control protocol version mismatch".to_owned(),
        );
    }
    expire_leases(state);
    state.last_activity = Instant::now();
    let operation = request.op.clone();
    let started = Instant::now();
    let response = match request.op.as_str() {
        "health" => ok_response(request.request_id, health_payload(state)),
        "lease_acquire" => {
            let lease_id = string_or(&request.payload, "lease_id", &Uuid::new_v4().to_string());
            state
                .active_leases
                .insert(lease_id.clone(), Instant::now() + state.lease_ttl);
            ok_response(
                request.request_id,
                json!({
                    "lease_id": lease_id,
                    "lease_ttl_ms": state.lease_ttl.as_millis(),
                    "health": health_payload(state),
                }),
            )
        }
        "lease_release" => {
            if let Some(lease_id) = request.payload.get("lease_id").and_then(Value::as_str) {
                state.active_leases.remove(lease_id);
            } else if let Some(lease_id) = state.active_leases.keys().next().cloned() {
                // Backwards compatibility for old shims. New callers always
                // release by token so an unrelated lease cannot be removed.
                state.active_leases.remove(&lease_id);
            }
            ok_response(request.request_id, health_payload(state))
        }
        "stop" => {
            state.stopping = true;
            ok_response(request.request_id, json!({"stopping": true}))
        }
        "embed" => embed(request.request_id, request.payload, state, python),
        "memory_observe" => memory_observe(request.request_id, request.payload, state),
        "memory_save" => memory_save(request.request_id, request.payload, state),
        "memory_invalidate" => memory_invalidate(request.request_id, request.payload, state),
        "memory_reactivate" => memory_reactivate(request.request_id, request.payload, state),
        "memory_sessions" => memory_sessions(request.request_id, request.payload, state),
        "memory_recall" => memory_recall(request.request_id, request.payload, state, python),
        "memory_smart_search" => {
            memory_smart_search(request.request_id, request.payload, state, python)
        }
        "zeromem_explain" => zeromem_explain(request.request_id, request.payload, state),
        "index_rebuild" => index_rebuild(request.request_id, request.payload, state, python),
        _ => error_response(
            request.request_id,
            format!("unknown host operation: {}", request.op),
        ),
    };
    timing::log(
        "host.request",
        started,
        json!({
            "op": operation,
            "request_bytes": body.len(),
            "ok": response.ok,
        }),
    );
    response
}

fn embed(
    request_id: String,
    payload: Value,
    state: &mut HostState,
    python: &str,
) -> ControlResponse {
    let texts = payload.get("texts").and_then(Value::as_array).map(|items| {
        items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect::<Vec<_>>()
    });
    let Some(texts) = texts else {
        return error_response(request_id, "embed payload requires texts[]".to_owned());
    };

    state.in_flight = true;
    let result = ensure_worker(state, python);
    let response = match result {
        Ok(()) => match state.worker.as_mut().expect("worker exists").embed(texts) {
            Ok(response) if response.ok => ok_response(request_id, response.payload),
            Ok(response) => error_response(
                request_id,
                response
                    .error
                    .unwrap_or_else(|| "worker embed failed".to_owned()),
            ),
            Err(err) => {
                shutdown_worker(state);
                error_response(request_id, err)
            }
        },
        Err(err) => error_response(request_id, err),
    };
    state.in_flight = false;
    response
}

fn ensure_worker(state: &mut HostState, python: &str) -> Result<(), String> {
    if state.worker.is_none() {
        let model_identity = runtime_model_identity();
        state.worker = Some(WorkerClient::spawn(
            python,
            &model_identity,
            Duration::from_secs(120),
        )?);
    }
    state.last_model_activity = Some(Instant::now());
    Ok(())
}

fn memory_observe(request_id: String, payload: Value, state: &mut HostState) -> ControlResponse {
    let result = state.store.observe(
        string_field(&payload, "content"),
        string_field(&payload, "session_id"),
        string_field(&payload, "project"),
        string_or(&payload, "hook_type", "observation"),
        string_or(&payload, "source_type", "observation"),
        payload
            .get("metadata")
            .cloned()
            .unwrap_or_else(|| json!({})),
    );
    match result {
        Ok(observation_id) => ok_response(request_id, json!({"observation_id": observation_id})),
        Err(err) => error_response(request_id, err),
    }
}

fn memory_save(request_id: String, payload: Value, state: &mut HostState) -> ControlResponse {
    let result = state.store.save(
        string_field(&payload, "content"),
        string_or(&payload, "session_id", "manual"),
        string_field(&payload, "project"),
        string_or(&payload, "memory_type", "fact"),
        string_field(&payload, "concepts"),
        string_field(&payload, "files"),
        string_field(&payload, "supersedes"),
        string_field(&payload, "supersedes_reason"),
    );
    match result {
        Ok(observation_id) => ok_response(request_id, json!({"observation_id": observation_id})),
        Err(err) => error_response(request_id, err),
    }
}

fn memory_invalidate(request_id: String, payload: Value, state: &mut HostState) -> ControlResponse {
    let result = state.store.invalidate(
        &string_field(&payload, "observation_id"),
        &string_field(&payload, "reason"),
        &string_field(&payload, "superseded_by"),
        &string_or(&payload, "session_id", "manual"),
    );
    match result {
        Ok(()) => ok_response(request_id, json!({"ok": true})),
        Err(err) => error_response(request_id, err),
    }
}

fn memory_reactivate(request_id: String, payload: Value, state: &mut HostState) -> ControlResponse {
    let result = state.store.reactivate(
        &string_field(&payload, "observation_id"),
        &string_or(&payload, "session_id", "manual"),
        &string_or(&payload, "reason", "reactivated by agent"),
    );
    match result {
        Ok(()) => ok_response(request_id, json!({"ok": true})),
        Err(err) => error_response(request_id, err),
    }
}

fn memory_sessions(request_id: String, payload: Value, state: &mut HostState) -> ControlResponse {
    match state.store.sessions(&string_field(&payload, "project")) {
        Ok(result) => ok_response(request_id, json!({"result": result})),
        Err(err) => error_response(request_id, err),
    }
}

fn memory_recall(
    request_id: String,
    payload: Value,
    state: &mut HostState,
    python: &str,
) -> ControlResponse {
    let project = string_field(&payload, "project");
    let use_dense = payload
        .get("dense")
        .and_then(Value::as_bool)
        .unwrap_or(true)
        && !project.is_empty();
    let handler_started = Instant::now();
    state.in_flight = true;
    let result = if use_dense {
        ensure_worker(state, python).and_then(|()| {
            state.store.recall(
                &string_field(&payload, "query"),
                &project,
                usize_field(&payload, "limit", 10),
                &string_or(&payload, "format", "full"),
                bool_field(&payload, "include_invalid"),
                bool_field(&payload, "include_meta"),
                state.worker.as_mut(),
            )
        })
    } else {
        state.store.recall(
            &string_field(&payload, "query"),
            &project,
            usize_field(&payload, "limit", 10),
            &string_or(&payload, "format", "full"),
            bool_field(&payload, "include_invalid"),
            bool_field(&payload, "include_meta"),
            None,
        )
    };
    state.in_flight = false;
    timing::log(
        "host.memory_recall",
        handler_started,
        json!({
            "project": project,
            "dense": use_dense,
            "ok": result.is_ok(),
        }),
    );
    if use_dense {
        state.last_model_activity = Some(Instant::now());
    }
    match result {
        Ok(result) => ok_response(
            request_id,
            json!({"result": trim_token_budget(result, i64_field(&payload, "token_budget", 0))}),
        ),
        Err(err) => error_response(request_id, err),
    }
}

fn memory_smart_search(
    request_id: String,
    payload: Value,
    state: &mut HostState,
    python: &str,
) -> ControlResponse {
    let project = string_field(&payload, "project");
    let use_dense = payload
        .get("dense")
        .and_then(Value::as_bool)
        .unwrap_or(true)
        && !project.is_empty();
    let handler_started = Instant::now();
    state.in_flight = true;
    let result = if use_dense {
        ensure_worker(state, python).and_then(|()| {
            state.store.smart_search(
                &string_field(&payload, "query"),
                &project,
                usize_field(&payload, "limit", 10),
                &string_field(&payload, "expand_ids"),
                &string_or(&payload, "format", "full"),
                bool_field(&payload, "include_invalid"),
                bool_field(&payload, "include_meta"),
                state.worker.as_mut(),
            )
        })
    } else {
        state.store.smart_search(
            &string_field(&payload, "query"),
            &project,
            usize_field(&payload, "limit", 10),
            &string_field(&payload, "expand_ids"),
            &string_or(&payload, "format", "full"),
            bool_field(&payload, "include_invalid"),
            bool_field(&payload, "include_meta"),
            None,
        )
    };
    state.in_flight = false;
    timing::log(
        "host.memory_smart_search",
        handler_started,
        json!({
            "project": project,
            "dense": use_dense,
            "ok": result.is_ok(),
        }),
    );
    if use_dense {
        state.last_model_activity = Some(Instant::now());
    }
    match result {
        Ok(result) => ok_response(
            request_id,
            json!({"result": trim_token_budget(result, i64_field(&payload, "token_budget", 0))}),
        ),
        Err(err) => error_response(request_id, err),
    }
}

fn zeromem_explain(request_id: String, payload: Value, state: &mut HostState) -> ControlResponse {
    match state.store.explain(
        &string_field(&payload, "project"),
        &string_field(&payload, "query"),
    ) {
        Ok(result) => ok_response(request_id, json!({"result": result})),
        Err(err) => error_response(request_id, err),
    }
}

fn index_rebuild(
    request_id: String,
    payload: Value,
    state: &mut HostState,
    python: &str,
) -> ControlResponse {
    let project = string_field(&payload, "project");
    if project.is_empty() {
        return error_response(request_id, "index rebuild requires project".to_owned());
    }
    state.in_flight = true;
    let result = ensure_worker(state, python).and_then(|()| {
        state
            .store
            .rebuild_index(&project, state.worker.as_mut().expect("worker exists"))
    });
    state.in_flight = false;
    state.last_model_activity = Some(Instant::now());
    match result {
        Ok(result) => ok_response(request_id, json!({"result": result})),
        Err(err) => error_response(request_id, err),
    }
}

fn string_field(payload: &Value, key: &str) -> String {
    payload
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

fn string_or(payload: &Value, key: &str, fallback: &str) -> String {
    let value = string_field(payload, key);
    if value.is_empty() {
        fallback.to_owned()
    } else {
        value
    }
}

fn bool_field(payload: &Value, key: &str) -> bool {
    payload.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn usize_field(payload: &Value, key: &str, fallback: usize) -> usize {
    payload
        .get(key)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(fallback)
}

fn i64_field(payload: &Value, key: &str, fallback: i64) -> i64 {
    payload.get(key).and_then(Value::as_i64).unwrap_or(fallback)
}

fn health_payload(state: &HostState) -> Value {
    json!({
        "service": "mmem-rust-host",
        "protocol_version": CONTROL_PROTOCOL_VERSION,
        "instance_id": state.instance_id,
        "state": if state.stopping { "draining" } else { "ready" },
        "pid": std::process::id(),
        "uptime_ms": state.started.elapsed().as_millis(),
        "active_leases": state.active_leases.len(),
        "in_flight": state.in_flight,
        "worker_ready": state.worker.is_some(),
        "worker_backend": std::env::var("MMEM_RUNTIME_WORKER_BACKEND").unwrap_or_else(|_| "openvino".to_owned()),
    })
}

fn runtime_model_identity() -> String {
    let backend =
        std::env::var("MMEM_RUNTIME_WORKER_BACKEND").unwrap_or_else(|_| "openvino".to_owned());
    if backend == "fixed" {
        return "fixed/hash/v1".to_owned();
    }
    format!(
        "{backend}/{}/{}",
        std::env::var("MMEM_EMBED_MODEL")
            .unwrap_or_else(|_| "xuanthanh318/bge-m3-int4-asym-g64-openvino".to_owned()),
        std::env::var("MMEM_EMBED_MODEL_REVISION")
            .unwrap_or_else(|_| "279093c2c54368c7da526d2dd79802141f8b34f6".to_owned()),
    )
}

fn valid_health(locator: &Locator, response: &ControlResponse) -> bool {
    response.ok
        && response.payload.get("service").and_then(Value::as_str) == Some("mmem-rust-host")
        && response.payload.get("pid").and_then(Value::as_u64) == Some(locator.pid as u64)
        && response.payload.get("instance_id").and_then(Value::as_str)
            == Some(locator.instance_id.as_str())
}

fn maybe_unload_worker(state: &mut HostState) {
    if state.in_flight || !state.active_leases.is_empty() {
        return;
    }
    if let Some(last) = state.last_model_activity {
        if state.model_idle_ttl > Duration::ZERO && last.elapsed() >= state.model_idle_ttl {
            shutdown_worker(state);
        }
    }
}

fn host_expired(state: &HostState) -> bool {
    !state.stopping
        && state.active_leases.is_empty()
        && !state.in_flight
        && state.host_idle_ttl > Duration::ZERO
        && state.last_activity.elapsed() >= state.host_idle_ttl
}

fn next_maintenance_timeout(state: &HostState) -> Option<Duration> {
    next_maintenance_timeout_at(
        Instant::now(),
        state.last_activity,
        state.host_idle_ttl,
        state.last_model_activity,
        state.model_idle_ttl,
        state.in_flight,
        &state.active_leases,
    )
}

fn next_maintenance_timeout_at(
    now: Instant,
    last_activity: Instant,
    host_idle_ttl: Duration,
    last_model_activity: Option<Instant>,
    model_idle_ttl: Duration,
    in_flight: bool,
    active_leases: &HashMap<String, Instant>,
) -> Option<Duration> {
    let mut deadline = None;
    let idle_maintenance_allowed = !in_flight && active_leases.is_empty();
    if idle_maintenance_allowed && host_idle_ttl > Duration::ZERO {
        deadline = Some(last_activity + host_idle_ttl);
    }
    if idle_maintenance_allowed && model_idle_ttl > Duration::ZERO {
        if let Some(last_model_activity) = last_model_activity {
            deadline = Some(match deadline {
                Some(current) => current.min(last_model_activity + model_idle_ttl),
                None => last_model_activity + model_idle_ttl,
            });
        }
    }
    for lease_deadline in active_leases.values() {
        deadline = Some(match deadline {
            Some(current) => current.min(*lease_deadline),
            None => *lease_deadline,
        });
    }
    deadline.map(|value| value.saturating_duration_since(now))
}

fn shutdown_worker(state: &mut HostState) {
    if let Some(worker) = state.worker.take() {
        worker.shutdown(Duration::from_secs(3));
    }
    state.last_model_activity = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maintenance_wait_does_not_spin_on_idle_deadlines_blocked_by_lease() {
        let now = Instant::now();
        let mut leases = HashMap::new();
        leases.insert("lease".to_owned(), now + Duration::from_secs(5));

        let timeout = next_maintenance_timeout_at(
            now,
            now - Duration::from_secs(30),
            Duration::from_secs(1),
            Some(now - Duration::from_secs(30)),
            Duration::from_secs(1),
            false,
            &leases,
        )
        .expect("lease expiry must remain a maintenance deadline");

        assert!(timeout >= Duration::from_secs(4));
        assert!(timeout <= Duration::from_secs(5));
    }

    #[test]
    fn maintenance_wait_has_no_deadline_when_idle_expiry_is_disabled() {
        let now = Instant::now();
        assert_eq!(
            next_maintenance_timeout_at(
                now,
                now,
                Duration::ZERO,
                None,
                Duration::ZERO,
                false,
                &HashMap::new(),
            ),
            None
        );
    }
}

fn ok_response(request_id: String, payload: Value) -> ControlResponse {
    ControlResponse {
        version: CONTROL_PROTOCOL_VERSION,
        request_id,
        ok: true,
        payload,
        error: None,
    }
}

fn error_response(request_id: String, error: String) -> ControlResponse {
    ControlResponse {
        version: CONTROL_PROTOCOL_VERSION,
        request_id,
        ok: false,
        payload: json!({}),
        error: Some(error),
    }
}

pub fn read_locator(home: &Path) -> Result<Option<Locator>, String> {
    let path = locator_path(home);
    match fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|err| format!("decode locator {}: {err}", path.display())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("read locator {}: {err}", path.display())),
    }
}

fn write_locator(home: &Path, locator: &Locator) -> Result<(), String> {
    let dir = run_dir(home);
    fs::create_dir_all(&dir).map_err(|err| format!("create locator directory: {err}"))?;
    let temp = dir.join(format!("endpoint.{}.part", locator.instance_id));
    let bytes =
        serde_json::to_vec_pretty(locator).map_err(|err| format!("encode locator: {err}"))?;
    fs::write(&temp, bytes).map_err(|err| format!("write locator: {err}"))?;
    fs::rename(&temp, locator_path(home)).map_err(|err| format!("publish locator: {err}"))
}

fn remove_locator_if(path: &Path, instance_id: &str) -> Result<(), String> {
    if let Ok(bytes) = fs::read(path) {
        if let Ok(locator) = serde_json::from_slice::<Locator>(&bytes) {
            if locator.instance_id != instance_id {
                return Ok(());
            }
        }
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("remove locator: {err}")),
    }
}

fn try_acquire_lock(home: &Path) -> Result<bool, String> {
    fs::create_dir_all(run_dir(home))
        .map_err(|err| format!("create host lock directory: {err}"))?;
    let path = lock_path(home);
    match OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(mut file) => {
            let _ = writeln!(file, "{}", std::process::id());
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            if lock_is_stale(&path) {
                let _ = fs::remove_file(&path);
                return try_acquire_lock(home);
            }
            Ok(false)
        }
        Err(err) => Err(format!("create host lock: {err}")),
    }
}

fn remove_lock(home: &Path) -> Result<(), String> {
    match fs::remove_file(lock_path(home)) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("remove host lock: {err}")),
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn expire_leases(state: &mut HostState) {
    let now = Instant::now();
    state.active_leases.retain(|_, deadline| *deadline > now);
}

fn env_duration_secs(name: &str, fallback: u64) -> Duration {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_secs)
        .unwrap_or_else(|| Duration::from_secs(fallback))
}

fn lock_is_stale(path: &Path) -> bool {
    let ttl = env_duration_secs("MMEM_HOST_LOCK_TTL_SECS", 60);
    let age_stale = fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .map(|age| age >= ttl)
        .unwrap_or(false);
    if !age_stale {
        return false;
    }
    match fs::read_to_string(path)
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
    {
        Some(pid) => !process_alive(pid),
        None => true,
    }
}

fn process_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };

        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        unsafe { CloseHandle(handle) };
        true
    }
    #[cfg(not(windows))]
    {
        std::path::Path::new("/proc").join(pid.to_string()).exists()
    }
}

struct CommandExt;

impl CommandExt {
    fn spawn_host(executable: &Path, home: &Path) -> Result<(), String> {
        CommandExt::command(executable, home)
            .spawn()
            .map(|_| ())
            .map_err(|err| format!("spawn Rust host: {err}"))
    }

    fn command(executable: &Path, home: &Path) -> std::process::Command {
        let mut command = std::process::Command::new(executable);
        command
            .arg("host")
            .arg("--home")
            .arg(home)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        if std::env::var_os("MMEM_RUNTIME_DEBUG").is_some() {
            command
                .stdout(std::process::Stdio::inherit())
                .stderr(std::process::Stdio::inherit());
        }
        command
    }
}
