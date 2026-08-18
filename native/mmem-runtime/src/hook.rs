//! Fail-open Cursor/Codex lifecycle hook adapter.
//!
//! The hook only normalizes JSON and appends an observation through the Rust
//! host. It never acquires the model worker, waits for indexing, or blocks the
//! host action on a mmem failure. Failed records are retained in a local DLQ
//! for a later replay command.

use crate::host::{control_request, ensure, send};
use serde_json::{json, Map, Value};
use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::path::Path;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

pub fn run(home: &Path) -> Result<(), String> {
    let mut raw = String::new();
    let _ = io::stdin().read_to_string(&mut raw);
    let payload: Value =
        match serde_json::from_str::<Value>(if raw.trim().is_empty() { "{}" } else { &raw }) {
            Ok(value) if value.is_object() => value,
            _ => {
                println!("{{}}");
                return Ok(());
            }
        };
    if let Some(record) = build_observation(&payload) {
        let request = control_request("memory_observe", record.clone());
        if ensure(home, Duration::from_secs(3))
            .and_then(|_| send(home, request))
            .is_err()
        {
            append_dlq(&record);
        }
    }
    // Cursor accepts an empty JSON response and the exit code remains 0 even
    // if the local memory runtime is unavailable.
    println!("{{}}");
    Ok(())
}

pub fn drain(home: &Path) -> Result<(), String> {
    let path = dlq_path();
    // Hold the lock through replay as well as the final merge. A second drain
    // must not claim and replay the same `.draining` file concurrently.
    let Some(_lock) = acquire_dlq_lock(Duration::from_secs(2)) else {
        return Err("hook DLQ is busy; retry drain".to_owned());
    };
    let mut draining_paths = draining_dlq_paths();
    let recovery = recovery_path();
    let recovery_part = recovery.with_extension("part");
    let mut candidates = vec![path.clone(), recovery, recovery_part];
    candidates.extend(pending_dlq_paths());
    for candidate in candidates {
        if candidate.exists() {
            let draining = candidate.with_extension("draining");
            if std::fs::rename(&candidate, &draining).is_ok() {
                draining_paths.push(draining);
            }
        }
    }
    if draining_paths.is_empty() {
        println!("{{\"drained\":0,\"remaining\":0}}");
        return Ok(());
    }
    let mut remaining = Vec::new();
    let mut drained = 0usize;
    for draining in &draining_paths {
        let lines =
            std::fs::read_to_string(draining).map_err(|err| format!("read hook DLQ: {err}"))?;
        for line in lines.lines().filter(|line| !line.trim().is_empty()) {
            let record: Value = match serde_json::from_str::<Value>(line) {
                Ok(value) if value.is_object() => value,
                _ => {
                    // Keep malformed or crash-partial lines for operator
                    // recovery instead of silently dropping them.
                    remaining.push(line.to_owned());
                    continue;
                }
            };
            let request = control_request("memory_observe", record.clone());
            match ensure(home, Duration::from_secs(10)).and_then(|_| send(home, request)) {
                Ok(response) if response.ok => drained += 1,
                _ => remaining.push(line.to_owned()),
            }
        }
    }

    // The lock is still held. Appenders either wait for it or publish a
    // unique pending file atomically, so no line can disappear between
    // reading the live queue and publishing survivors.
    let mut live_paths = vec![path.clone()];
    live_paths.push(recovery_path());
    live_paths.push(recovery_path().with_extension("part"));
    live_paths.extend(pending_dlq_paths());
    for live in &live_paths {
        match std::fs::read_to_string(live) {
            Ok(new_lines) => {
                remaining.extend(
                    new_lines
                        .lines()
                        .filter(|line| !line.trim().is_empty())
                        .map(str::to_owned),
                );
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("read live hook DLQ: {err}")),
        }
    }
    let recovery = recovery_path();
    if remaining.is_empty() {
        for live in &live_paths {
            let _ = std::fs::remove_file(live);
        }
        for draining in &draining_paths {
            let _ = std::fs::remove_file(draining);
        }
    } else {
        // Durable publication comes before deleting any source. If the
        // process dies or publishing fails, the claimed/live files remain
        // available for the next drain; a synced recovery .part is also a
        // candidate on restart.
        publish_survivors(&recovery, &remaining)?;
        for live in &live_paths {
            if live != &recovery {
                let _ = std::fs::remove_file(live);
            }
        }
        for draining in &draining_paths {
            let _ = std::fs::remove_file(draining);
        }
        std::fs::rename(&recovery, &path)
            .map_err(|err| format!("publish hook DLQ survivors: {err}"))?;
    }
    println!(
        "{{\"drained\":{drained},\"remaining\":{}}}",
        remaining.len()
    );
    Ok(())
}

fn build_observation(payload: &Value) -> Option<Value> {
    let event = normalize_event(first_string(payload, &["hook_event_name", "event"]));
    if event.is_empty() || event == "PreToolUse" {
        return None;
    }
    let cwd = first_string(payload, &["cwd"]);
    let project = std::env::var("MMEM_PROJECT")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            Path::new(&cwd)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "default".to_owned());
    let session_id = first_string(payload, &["session_id", "sessionId"]);
    let tool_name = first_string_default(payload, &["tool_name", "toolName"], "?");
    if event == "PostToolUse" && is_internal_memory_tool(&tool_name) {
        return None;
    }
    let tool_input = json_text(
        payload
            .get("tool_input")
            .or_else(|| payload.get("toolArgs")),
        800,
    );
    let tool_output = json_text(
        payload
            .get("tool_output")
            .or_else(|| payload.get("tool_response"))
            .or_else(|| payload.get("toolResult")),
        1500,
    );
    let mut metadata = Map::new();
    metadata.insert("source".to_owned(), json!("rust-hook"));
    metadata.insert("event".to_owned(), json!(event));
    if !cwd.is_empty() {
        metadata.insert("cwd".to_owned(), json!(cwd));
    }
    if let Some(value) = first_value(payload, &["turn_id", "turn"]) {
        metadata.insert("turn".to_owned(), value.clone());
    }
    if let Some(value) = first_value(payload, &["model"]) {
        metadata.insert("model".to_owned(), value.clone());
    }
    if let Some(value) = first_value(payload, &["permission_mode"]) {
        metadata.insert("permission_mode".to_owned(), value.clone());
    }
    let mut record = json!({
        "project": project,
        "session_id": session_id,
        "hook_type": "observation",
        "source_type": "observation",
        "metadata": metadata,
        "content": "",
    });
    let object = record.as_object_mut().expect("record object");
    match event.as_str() {
        "UserPromptSubmit" => {
            object.insert("hook_type".to_owned(), json!("user_prompt"));
            object.insert(
                "content".to_owned(),
                json!(truncate(first_string(payload, &["prompt"]), 4000)),
            );
        }
        "PostToolUse" => {
            object.insert("hook_type".to_owned(), json!("post_tool_use"));
            object.insert(
                "content".to_owned(),
                json!(format!("[{tool_name}] args={tool_input}")),
            );
            add_tool_metadata(
                object,
                &tool_name,
                &tool_input,
                &tool_output,
                payload,
                false,
            );
        }
        "PostToolUseFailure" => {
            object.insert("hook_type".to_owned(), json!("post_tool_use_failure"));
            object.insert(
                "content".to_owned(),
                json!(format!("[{tool_name}] FAILED args={tool_input}")),
            );
            add_tool_metadata(object, &tool_name, &tool_input, &tool_output, payload, true);
        }
        "PermissionRequest" => {
            object.insert("hook_type".to_owned(), json!("permission_request"));
            object.insert(
                "content".to_owned(),
                json!(truncate(
                    format!("[{tool_name}] {}", first_string(payload, &["message"])),
                    1200
                )),
            );
            add_tool_metadata(
                object,
                &tool_name,
                &tool_input,
                &tool_output,
                payload,
                false,
            );
        }
        "Stop" | "StopFailure" | "SubagentStop" => {
            object.insert("hook_type".to_owned(), json!("assistant_response"));
            object.insert(
                "content".to_owned(),
                json!(truncate(
                    first_string(payload, &["last_assistant_message", "lastAssistantText"]),
                    4000
                )),
            );
            if event == "StopFailure" {
                metadata_mut(object).insert("failed".to_owned(), json!(true));
            }
            if event == "SubagentStop" {
                metadata_mut(object).insert("subagent".to_owned(), json!(true));
            }
        }
        "SessionStart" => {
            object.insert("hook_type".to_owned(), json!("session_start"));
            object.insert(
                "content".to_owned(),
                json!(format!(
                    "[codex session start {}]",
                    first_string(payload, &["source"])
                )
                .trim_end()),
            );
        }
        "SessionEnd" => {
            object.insert("hook_type".to_owned(), json!("session_end"));
            object.insert("content".to_owned(), json!("[codex session end]"));
            if let Some(reason) = payload.get("reason") {
                metadata_mut(object).insert("reason".to_owned(), reason.clone());
            }
        }
        "PreCompact" | "PostCompact" => {
            let hook_type = if event == "PreCompact" {
                "precompact"
            } else {
                "postcompact"
            };
            object.insert("hook_type".to_owned(), json!(hook_type));
            object.insert(
                "content".to_owned(),
                json!(format!("[{hook_type} {}]", first_string(payload, &["trigger"])).trim_end()),
            );
        }
        "Notification" => {
            object.insert("hook_type".to_owned(), json!("notification"));
            object.insert(
                "content".to_owned(),
                json!(truncate(first_string(payload, &["message"]), 1000)),
            );
        }
        "SubagentStart" => {
            object.insert("hook_type".to_owned(), json!("subagent_start"));
            object.insert("content".to_owned(), json!("[codex subagent start]"));
            metadata_mut(object).insert("subagent".to_owned(), json!(true));
        }
        _ => return None,
    }
    Some(record)
}

fn add_tool_metadata(
    object: &mut Map<String, Value>,
    tool_name: &str,
    input: &str,
    output: &str,
    payload: &Value,
    failed: bool,
) {
    let metadata = metadata_mut(object);
    metadata.insert("tool_name".to_owned(), json!(tool_name));
    metadata.insert("tool_input".to_owned(), json!(input));
    metadata.insert("tool_response".to_owned(), json!(output));
    if failed {
        metadata.insert("failed".to_owned(), json!(true));
    }
    if let Some(value) = payload
        .get("tool_use_id")
        .or_else(|| payload.get("toolUseId"))
    {
        metadata.insert("tool_use_id".to_owned(), value.clone());
    }
    if let Some(value) = payload.get("failure_type") {
        metadata.insert("failure_type".to_owned(), value.clone());
    }
    if let Some(value) = payload.get("error_message") {
        metadata.insert(
            "error_message".to_owned(),
            json!(truncate(value.to_string(), 1500)),
        );
    }
}

fn is_internal_memory_tool(tool_name: &str) -> bool {
    tool_name.starts_with("memory_") || tool_name == "zeromem_explain"
}

fn metadata_mut(object: &mut Map<String, Value>) -> &mut Map<String, Value> {
    object
        .get_mut("metadata")
        .and_then(Value::as_object_mut)
        .expect("metadata object")
}

fn normalize_event(event: String) -> String {
    match event.as_str() {
        "beforeSubmitPrompt" => "UserPromptSubmit",
        "postToolUse" => "PostToolUse",
        "postToolUseFailure" => "PostToolUseFailure",
        "sessionStart" => "SessionStart",
        "sessionEnd" => "SessionEnd",
        "stop" => "Stop",
        "preCompact" => "PreCompact",
        "postCompact" => "PostCompact",
        _ => event.as_str(),
    }
    .to_owned()
}

fn first_value<'a>(payload: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter()
        .find_map(|key| payload.get(*key).filter(|value| !value.is_null()))
}

fn first_string(payload: &Value, keys: &[&str]) -> String {
    first_value(payload, keys)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

fn first_string_default(payload: &Value, keys: &[&str], fallback: &str) -> String {
    let value = first_string(payload, keys);
    if value.is_empty() {
        fallback.to_owned()
    } else {
        value
    }
}

fn json_text(value: Option<&Value>, limit: usize) -> String {
    let Some(value) = value else {
        return "null".to_owned();
    };
    let parsed = if let Some(text) = value.as_str() {
        serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.to_owned()))
    } else {
        value.clone()
    };
    let text = serde_json::to_string(&parsed).unwrap_or_else(|_| parsed.to_string());
    truncate(text, limit)
}

fn truncate(value: impl AsRef<str>, limit: usize) -> String {
    let value = value.as_ref();
    if value.chars().count() <= limit {
        return value.to_owned();
    }
    let head: String = value.chars().take(limit).collect();
    format!(
        "{head}...<truncated {} chars>",
        value.chars().count().saturating_sub(limit)
    )
}

fn append_dlq(record: &Value) {
    let path = dlq_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut record = record.clone();
    if let Some(object) = record.as_object_mut() {
        object.insert(
            "queued_at".to_owned(),
            json!(SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64()),
        );
    }
    if let Some(lock) = acquire_dlq_lock(Duration::from_millis(250)) {
        append_record(&path, &record);
        drop(lock);
    } else {
        // Never race a drain by writing its claimed file. Publish one unique
        // pending file atomically; if the drain has already scanned the
        // directory, this record remains for the next drain.
        append_pending_record(&pending_dlq_path(), &record);
    }
}

fn dlq_path() -> std::path::PathBuf {
    let raw = std::env::var("MMEM_DATA_DIR").unwrap_or_else(|_| ".mmem-data".to_owned());
    Path::new(&raw).join("hook-dlq.jsonl")
}

fn recovery_path() -> PathBuf {
    let raw = std::env::var("MMEM_DATA_DIR").unwrap_or_else(|_| ".mmem-data".to_owned());
    Path::new(&raw).join("hook-dlq.recovery.jsonl")
}

fn pending_dlq_path() -> PathBuf {
    let raw = std::env::var("MMEM_DATA_DIR").unwrap_or_else(|_| ".mmem-data".to_owned());
    Path::new(&raw).join(format!(
        "hook-dlq.pending.{}.{}.jsonl",
        std::process::id(),
        Uuid::new_v4()
    ))
}

fn pending_dlq_paths() -> Vec<PathBuf> {
    let dlq = dlq_path();
    let Some(parent) = dlq.parent() else {
        return Vec::new();
    };
    std::fs::read_dir(parent)
        .ok()
        .into_iter()
        .flat_map(|entries| entries.filter_map(Result::ok))
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(|name| {
                    name.starts_with("hook-dlq.pending.")
                        && (name.ends_with(".jsonl") || name.ends_with(".part"))
                })
                .unwrap_or(false)
        })
        .collect()
}

fn draining_dlq_paths() -> Vec<PathBuf> {
    let dlq = dlq_path();
    let Some(parent) = dlq.parent() else {
        return Vec::new();
    };
    std::fs::read_dir(parent)
        .ok()
        .into_iter()
        .flat_map(|entries| entries.filter_map(Result::ok))
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(|name| name.starts_with("hook-dlq") && name.ends_with(".draining"))
                .unwrap_or(false)
        })
        .collect()
}

fn append_record(path: &Path, record: &Value) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        if let Ok(encoded) = serde_json::to_string(record) {
            let _ = writeln!(file, "{encoded}").and_then(|_| file.sync_all());
        }
    }
}

fn append_pending_record(path: &Path, record: &Value) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let Ok(encoded) = serde_json::to_string(record) else {
        return;
    };
    let temp = path.with_extension("part");
    let Ok(mut file) = OpenOptions::new().write(true).create_new(true).open(&temp) else {
        return;
    };
    if file
        .write_all(format!("{encoded}\n").as_bytes())
        .and_then(|_| file.sync_all())
        .is_ok()
    {
        if std::fs::rename(&temp, path).is_ok() {
            sync_parent(path);
        }
    }
}

fn publish_survivors(path: &Path, lines: &[String]) -> Result<(), String> {
    let temp = path.with_extension("part");
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&temp)
        .map_err(|err| format!("write hook DLQ survivors: {err}"))?;
    file.write_all(format!("{}\n", lines.join("\n")).as_bytes())
        .and_then(|_| file.sync_all())
        .map_err(|err| format!("sync hook DLQ survivors: {err}"))?;
    drop(file);
    match std::fs::remove_file(path) {
        Ok(()) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(format!("replace hook DLQ recovery: {err}")),
    }
    std::fs::rename(&temp, path).map_err(|err| format!("publish hook DLQ recovery: {err}"))?;
    sync_parent(path);
    Ok(())
}

fn sync_parent(path: &Path) {
    if let Some(parent) = path.parent() {
        if let Ok(directory) = OpenOptions::new().read(true).open(parent) {
            let _ = directory.sync_all();
        }
    }
}

fn acquire_dlq_lock(wait: Duration) -> Option<DlqLock> {
    let path = dlq_path().with_file_name("hook-dlq.lock");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let deadline = std::time::Instant::now() + wait;
    loop {
        // Prepare the owner record completely before publishing the lock.
        // `hard_link` is an atomic no-replace create on the same filesystem,
        // so another drain never observes an empty lock file.
        let candidate = path.with_file_name(format!(
            "hook-dlq.lock.{}.{}.candidate",
            std::process::id(),
            Uuid::new_v4()
        ));
        let candidate_ready = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
            .and_then(|mut file| {
                writeln!(file, "{}", std::process::id())?;
                file.sync_all()
            })
            .is_ok();
        if !candidate_ready {
            let _ = std::fs::remove_file(&candidate);
            return None;
        }
        match std::fs::hard_link(&candidate, &path) {
            Ok(()) => {
                let _ = std::fs::remove_file(&candidate);
                return Some(DlqLock(path));
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = std::fs::remove_file(&candidate);
                let stale = match std::fs::read_to_string(&path) {
                    Ok(value) => match value.trim().parse::<u32>() {
                        Ok(pid) => !process_alive(pid),
                        Err(_) => true,
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
                    Err(_) => false,
                };
                if stale {
                    let _ = std::fs::remove_file(&path);
                } else if std::time::Instant::now() >= deadline {
                    return None;
                } else {
                    thread::sleep(Duration::from_millis(10));
                }
            }
            Err(_) => {
                let _ = std::fs::remove_file(&candidate);
                return None;
            }
        }
    }
}

struct DlqLock(PathBuf);

impl Drop for DlqLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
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
