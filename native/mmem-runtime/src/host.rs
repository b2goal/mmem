use crate::paths::{locator_path, lock_path, run_dir};
use crate::worker::WorkerClient;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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
    pub active_leases: u32,
    pub in_flight: bool,
    pub stopping: bool,
    pub host_idle_ttl: Duration,
    pub model_idle_ttl: Duration,
    pub worker: Option<WorkerClient>,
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
    let mut stream = TcpStream::connect(&locator.endpoint)
        .map_err(|err| format!("connect mmem host {}: {err}", locator.endpoint))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(125)))
        .map_err(|err| format!("set host read timeout: {err}"))?;
    let encoded = serde_json::to_vec(&request).map_err(|err| format!("encode control request: {err}"))?;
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
            let executable = std::env::current_exe().map_err(|err| format!("find mmem runtime: {err}"))?;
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
            thread::sleep(Duration::from_millis(50));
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
    fs::create_dir_all(run_dir(home)).map_err(|err| format!("create runtime directory: {err}"))?;
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|err| format!("bind host endpoint: {err}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|err| format!("set host listener mode: {err}"))?;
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
        active_leases: 0,
        in_flight: false,
        stopping: false,
        host_idle_ttl,
        model_idle_ttl,
        worker: None,
        instance_id: locator.instance_id.clone(),
    };

    loop {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let response = handle_connection(&mut stream, &mut state, python);
                let encoded = serde_json::to_vec(&response).map_err(|err| format!("encode host response: {err}"))?;
                let _ = stream.write_all(&encoded);
                let _ = stream.shutdown(Shutdown::Both);
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(err) => return Err(format!("accept host request: {err}")),
        }

        maybe_unload_worker(&mut state);
        if state.stopping || host_expired(&state) {
            shutdown_worker(&mut state);
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    remove_locator_if(&locator_path(home), &locator.instance_id)?;
    Ok(())
}

fn handle_connection(stream: &mut TcpStream, state: &mut HostState, python: &str) -> ControlResponse {
    let mut body = Vec::new();
    let request_id = match stream.read_to_end(&mut body) {
        Ok(_) => "unknown".to_owned(),
        Err(err) => return error_response("unknown".to_owned(), format!("read control request: {err}")),
    };
    let request: ControlRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => return error_response(request_id, format!("invalid control request: {err}")),
    };
    if request.version != CONTROL_PROTOCOL_VERSION {
        return error_response(request.request_id, "control protocol version mismatch".to_owned());
    }
    state.last_activity = Instant::now();
    match request.op.as_str() {
        "health" => ok_response(request.request_id, health_payload(state)),
        "lease_acquire" => {
            state.active_leases += 1;
            ok_response(request.request_id, health_payload(state))
        }
        "lease_release" => {
            state.active_leases = state.active_leases.saturating_sub(1);
            ok_response(request.request_id, health_payload(state))
        }
        "stop" => {
            state.stopping = true;
            ok_response(request.request_id, json!({"stopping": true}))
        }
        "embed" => embed(request.request_id, request.payload, state, python),
        _ => error_response(request.request_id, format!("unknown host operation: {}", request.op)),
    }
}

fn embed(request_id: String, payload: Value, state: &mut HostState, python: &str) -> ControlResponse {
    let texts = payload
        .get("texts")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).map(str::to_owned).collect::<Vec<_>>());
    let Some(texts) = texts else {
        return error_response(request_id, "embed payload requires texts[]".to_owned());
    };

    state.in_flight = true;
    let result = if state.worker.is_none() {
        let model_identity = runtime_model_identity();
        match WorkerClient::spawn(python, &model_identity, Duration::from_secs(120)) {
            Ok(worker) => {
                state.worker = Some(worker);
                Ok(())
            }
            Err(err) => Err(err),
        }
    } else {
        Ok(())
    };
    let response = match result {
        Ok(()) => match state.worker.as_mut().expect("worker exists").embed(texts) {
            Ok(response) if response.ok => ok_response(request_id, response.payload),
            Ok(response) => error_response(request_id, response.error.unwrap_or_else(|| "worker embed failed".to_owned())),
            Err(err) => {
                shutdown_worker(state);
                error_response(request_id, err)
            }
        },
        Err(err) => error_response(request_id, err),
    };
    state.in_flight = false;
    state.last_model_activity = Some(Instant::now());
    response
}

fn health_payload(state: &HostState) -> Value {
    json!({
        "service": "mmem-rust-host",
        "protocol_version": CONTROL_PROTOCOL_VERSION,
        "instance_id": state.instance_id,
        "state": if state.stopping { "draining" } else { "ready" },
        "pid": std::process::id(),
        "uptime_ms": state.started.elapsed().as_millis(),
        "active_leases": state.active_leases,
        "in_flight": state.in_flight,
        "worker_ready": state.worker.is_some(),
        "worker_backend": std::env::var("MMEM_RUNTIME_WORKER_BACKEND").unwrap_or_else(|_| "openvino".to_owned()),
    })
}

fn runtime_model_identity() -> String {
    if let Ok(identity) = std::env::var("MMEM_RUNTIME_MODEL_IDENTITY") {
        if !identity.trim().is_empty() {
            return identity;
        }
    }
    if std::env::var("MMEM_RUNTIME_WORKER_BACKEND").unwrap_or_default() == "fixed" {
        return "fixed/hash/v1".to_owned();
    }
    format!(
        "openvino/{}/{}",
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
    if state.in_flight || state.active_leases > 0 {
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
        && state.active_leases == 0
        && !state.in_flight
        && state.host_idle_ttl > Duration::ZERO
        && state.last_activity.elapsed() >= state.host_idle_ttl
}

fn shutdown_worker(state: &mut HostState) {
    if let Some(worker) = state.worker.take() {
        worker.shutdown(Duration::from_secs(3));
    }
    state.last_model_activity = None;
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

fn read_locator(home: &Path) -> Result<Option<Locator>, String> {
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
    let bytes = serde_json::to_vec_pretty(locator).map_err(|err| format!("encode locator: {err}"))?;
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
    fs::create_dir_all(run_dir(home)).map_err(|err| format!("create host lock directory: {err}"))?;
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(lock_path(home))
    {
        Ok(mut file) => {
            let _ = writeln!(file, "{}", std::process::id());
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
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
