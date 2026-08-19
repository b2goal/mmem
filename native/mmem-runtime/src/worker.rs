use crate::process_owner::ProcessOwner;
use crate::protocol::{decode, encode, WorkerRequest, WorkerResponse};
use crate::timing;
use serde_json::json;
use std::io;
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use uuid::Uuid;
use wait_timeout::ChildExt;

pub struct WorkerClient {
    socket: zmq::Socket,
    child: Child,
    _owner: ProcessOwner,
    model_identity: String,
}

impl WorkerClient {
    pub fn spawn(
        python: &str,
        model_identity: &str,
        startup_timeout: Duration,
    ) -> Result<Self, String> {
        let port = reserve_port().map_err(|err| format!("reserve worker port: {err}"))?;
        let endpoint = format!("tcp://127.0.0.1:{port}");
        let nonce = Uuid::new_v4().to_string();

        let mut command = Command::new(python);
        command
            .args([
                "-m",
                "mmem.model_worker",
                "--endpoint",
                &endpoint,
                "--nonce",
                &nonce,
            ])
            .env("MMEM_WORKER_NONCE", &nonce)
            .env("MMEM_PROTOCOL_VERSION", "1")
            .env(
                "MMEM_WORKER_BACKEND",
                std::env::var("MMEM_RUNTIME_WORKER_BACKEND")
                    .unwrap_or_else(|_| "openvino".to_owned()),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(if std::env::var_os("MMEM_RUNTIME_DEBUG").is_some() {
                Stdio::inherit()
            } else {
                Stdio::null()
            });
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Threading::CREATE_SUSPENDED;
            command.creation_flags(CREATE_SUSPENDED);
        }
        let child = command
            .spawn()
            .map_err(|err| format!("spawn Python model worker: {err}"))?;

        let owner = match ProcessOwner::attach(&child) {
            Ok(owner) => owner,
            Err(err) => {
                let mut child = child;
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
        };
        if let Err(err) = ProcessOwner::resume(&child) {
            let mut child = child;
            let _ = child.kill();
            let _ = child.wait();
            return Err(err);
        }

        let context = zmq::Context::new();
        let socket = context
            .socket(zmq::DEALER)
            .map_err(|err| format!("create ZeroMQ DEALER: {err}"))?;
        socket
            .set_identity(format!("mmem-host-{}", Uuid::new_v4()).as_bytes())
            .map_err(|err| format!("set ZeroMQ identity: {err}"))?;
        socket
            .set_linger(0)
            .map_err(|err| format!("set ZeroMQ linger: {err}"))?;
        socket
            .set_sndtimeo(250)
            .map_err(|err| format!("set ZeroMQ send timeout: {err}"))?;
        socket
            .set_rcvtimeo(250)
            .map_err(|err| format!("set ZeroMQ receive timeout: {err}"))?;
        socket
            .connect(&endpoint)
            .map_err(|err| format!("connect ZeroMQ worker endpoint: {err}"))?;

        let mut client = Self {
            socket,
            child,
            _owner: owner,
            model_identity: model_identity.to_owned(),
        };
        let deadline = Instant::now() + startup_timeout;
        loop {
            match client.exchange(
                WorkerRequest::new("hello", model_identity, json!({"nonce": nonce})),
                Duration::from_millis(250),
            ) {
                Ok(response) if response.ok => {
                    if response.version() != 1 {
                        return Err("worker protocol version mismatch".to_owned());
                    }
                    let actual_identity = response
                        .payload
                        .get("model_identity")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    if actual_identity != model_identity {
                        return Err(format!(
                            "worker model identity mismatch: expected {model_identity}, got {actual_identity}"
                        ));
                    }
                    return Ok(client);
                }
                Ok(response) => {
                    return Err(response
                        .error
                        .unwrap_or_else(|| "worker hello failed".to_owned()))
                }
                Err(_err) if Instant::now() < deadline => {
                    debug_log(&format!("worker hello retry: {_err}"));
                    if let Ok(Some(status)) = client.child.try_wait() {
                        return Err(format!("worker exited during startup: {status}"));
                    }
                }
                Err(err) => {
                    let _ = client.child.kill();
                    let _ = client.child.wait();
                    return Err(format!("worker hello timeout: {err}"));
                }
            }
        }
    }

    pub fn embed(&mut self, texts: Vec<String>) -> Result<WorkerResponse, String> {
        let request = WorkerRequest::new(
            "embed",
            &self.model_identity,
            json!({"kind": "inline", "texts": texts}),
        )
        .with_deadline_ms(worker_deadline_ms());
        let request_id = request.request_id.clone();
        match self.exchange(request, Duration::from_millis(worker_deadline_ms())) {
            Ok(response) if response.ok => Ok(response),
            Ok(response) => {
                let _ = self.cancel(&request_id);
                Err(response
                    .error
                    .unwrap_or_else(|| "worker embed failed".to_owned()))
            }
            Err(error) => {
                let _ = self.cancel(&request_id);
                Err(error)
            }
        }
    }

    pub fn cancel(&mut self, target_request_id: &str) -> Result<WorkerResponse, String> {
        self.exchange(
            WorkerRequest::new(
                "cancel",
                &self.model_identity,
                json!({"request_id": target_request_id}),
            )
            .with_deadline_ms(1_000),
            Duration::from_secs(1),
        )
    }

    pub fn model_identity(&self) -> &str {
        &self.model_identity
    }

    pub fn shutdown(mut self, grace: Duration) {
        let timeout_ms = grace.as_millis().min(i32::MAX as u128) as i32;
        let _ = self.socket.set_sndtimeo(timeout_ms);
        let _ = self.socket.set_rcvtimeo(timeout_ms);
        let _ = self.exchange(
            WorkerRequest::new("shutdown", &self.model_identity, json!({})),
            grace,
        );
        reap_child(&mut self.child, grace);
    }

    fn exchange(
        &mut self,
        request: WorkerRequest,
        wait: Duration,
    ) -> Result<WorkerResponse, String> {
        let total_started = Instant::now();
        let operation = request.op.clone();
        let request_id = request.request_id.clone();
        let encode_started = Instant::now();
        let encoded = encode(&request)?;
        let request_bytes = encoded.len();
        let encode_ms = encode_started.elapsed().as_secs_f64() * 1000.0;
        let timeout_ms = wait.as_millis().clamp(1, i32::MAX as u128) as i32;
        self.socket
            .set_sndtimeo(timeout_ms)
            .map_err(|err| format!("set ZeroMQ send timeout: {err}"))?;
        self.socket
            .set_rcvtimeo(timeout_ms.min(1_000))
            .map_err(|err| format!("set ZeroMQ receive timeout: {err}"))?;
        let send_started = Instant::now();
        self.socket
            .send(encoded, 0)
            .map_err(|err| format!("ZeroMQ send failed: {err}"))?;
        let send_ms = send_started.elapsed().as_secs_f64() * 1000.0;
        let receive_started = Instant::now();
        let deadline = Instant::now() + wait;
        loop {
            let response_bytes = match self.socket.recv_bytes(0) {
                Ok(response) => response,
                Err(_err) if Instant::now() < deadline => continue,
                Err(err) => return Err(format!("ZeroMQ receive failed: {err}")),
            };
            let response_size = response_bytes.len();
            let response: WorkerResponse = decode(&response_bytes)?;
            if response.request_id == request_id {
                timing::log(
                    "worker.exchange",
                    total_started,
                    json!({
                        "op": operation,
                        "request_bytes": request_bytes,
                        "response_bytes": response_size,
                        "encode_ms": encode_ms,
                        "send_ms": send_ms,
                        "receive_decode_ms": receive_started.elapsed().as_secs_f64() * 1000.0,
                        "ok": response.ok,
                    }),
                );
                return Ok(response);
            }
            // A timed-out request may still complete in the worker. Drain
            // that late response instead of poisoning the next request with
            // a stale request_id.
            debug_log(&format!(
                "discarding stale worker response: expected {request_id}, got {}",
                response.request_id
            ));
        }
    }
}

impl WorkerResponse {
    fn version(&self) -> u8 {
        self.version
    }
}

impl Drop for WorkerClient {
    fn drop(&mut self) {
        reap_child(&mut self.child, Duration::from_millis(250));
    }
}

fn reserve_port() -> io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

fn reap_child(child: &mut Child, grace: Duration) {
    match child.wait_timeout(grace) {
        Ok(Some(_)) => return,
        Ok(None) | Err(_) => {}
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn debug_log(message: &str) {
    if std::env::var_os("MMEM_RUNTIME_DEBUG").is_some() {
        eprintln!("[mmem-runtime] {message}");
    }
}

fn worker_deadline_ms() -> u64 {
    std::env::var("MMEM_WORKER_DEADLINE_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(120_000)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    #[ignore = "explicit warm Rust-to-ZeroMQ-to-Python performance gate"]
    fn warm_ipc_orchestration_p95_stays_below_two_ms() {
        let samples = std::env::var("MMEM_IPC_BENCH_SAMPLES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value >= 100)
            .unwrap_or(500);
        let python = std::env::var("MMEM_PYTHON").unwrap_or_else(|_| "python".to_owned());
        let timing_path = tempdir().expect("create IPC benchmark directory");
        let timing_file = timing_path.path().join("timing.jsonl");
        let previous_backend = std::env::var("MMEM_RUNTIME_WORKER_BACKEND").ok();
        let previous_timing = std::env::var("MMEM_RUNTIME_TIMING_FILE").ok();
        let previous_delay = std::env::var("MMEM_TEST_WORKER_DELAY_MS").ok();
        std::env::set_var("MMEM_RUNTIME_WORKER_BACKEND", "fixed");
        std::env::set_var("MMEM_RUNTIME_TIMING_FILE", &timing_file);
        std::env::remove_var("MMEM_TEST_WORKER_DELAY_MS");

        let result = (|| {
            let mut client = WorkerClient::spawn(
                &python,
                "fixed/hash/v1",
                Duration::from_secs(30),
            )
            .expect("spawn fixed Python worker for IPC benchmark");
            for index in 0..samples {
                let response = client
                    .embed(vec![format!("warm IPC benchmark query {index}")])
                    .expect("warm embed request must succeed");
                assert!(response.ok);
            }
            drop(client);

            let records = fs::read_to_string(&timing_file)
                .expect("IPC timing file must be written")
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .collect::<Vec<_>>();
            let exchanges = records
                .iter()
                .filter(|record| {
                    record.get("stage").and_then(Value::as_str) == Some("worker.exchange")
                        && record.get("op").and_then(Value::as_str) == Some("embed")
                })
                .filter_map(|record| record.get("elapsed_ms").and_then(Value::as_f64))
                .collect::<Vec<_>>();
            let models = records
                .iter()
                .filter(|record| {
                    record.get("stage").and_then(Value::as_str) == Some("worker.model_embed")
                        && record.get("text_count").and_then(Value::as_u64) == Some(1)
                })
                .filter_map(|record| record.get("elapsed_ms").and_then(Value::as_f64))
                .collect::<Vec<_>>();
            let count = exchanges.len().min(models.len()).min(samples);
            assert_eq!(count, samples, "timing samples must pair one-to-one");
            let mut overhead = exchanges
                .into_iter()
                .rev()
                .take(count)
                .zip(models.into_iter().rev().take(count))
                .map(|(exchange, model)| exchange - model)
                .collect::<Vec<_>>();
            overhead.sort_by(f64::total_cmp);
            let p95 = overhead[((count - 1) * 95) / 100];
            println!("warm IPC samples={count} p95_overhead_ms={p95:.3}");
            assert!(p95 < 2.0, "IPC/orchestration p95 {p95:.3}ms must stay below 2ms");
        })();

        match previous_backend {
            Some(value) => std::env::set_var("MMEM_RUNTIME_WORKER_BACKEND", value),
            None => std::env::remove_var("MMEM_RUNTIME_WORKER_BACKEND"),
        }
        match previous_timing {
            Some(value) => std::env::set_var("MMEM_RUNTIME_TIMING_FILE", value),
            None => std::env::remove_var("MMEM_RUNTIME_TIMING_FILE"),
        }
        match previous_delay {
            Some(value) => std::env::set_var("MMEM_TEST_WORKER_DELAY_MS", value),
            None => std::env::remove_var("MMEM_TEST_WORKER_DELAY_MS"),
        }
        result
    }
}
