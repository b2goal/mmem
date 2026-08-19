use serde_json::{Map, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::time::{Duration, Instant};

pub fn enabled() -> bool {
    std::env::var_os("MMEM_RUNTIME_TIMING").is_some()
        || std::env::var_os("MMEM_RUNTIME_TIMING_FILE").is_some()
}

pub fn log(stage: &str, started: Instant, fields: Value) {
    log_duration(stage, started.elapsed(), fields);
}

pub fn log_duration(stage: &str, elapsed: Duration, fields: Value) {
    if !enabled() {
        return;
    }
    let mut record = Map::new();
    record.insert("stage".to_owned(), Value::String(stage.to_owned()));
    record.insert(
        "elapsed_ms".to_owned(),
        Value::from(elapsed.as_secs_f64() * 1000.0),
    );
    record.insert("pid".to_owned(), Value::from(std::process::id()));
    if let Value::Object(fields) = fields {
        record.extend(fields);
    }
    let Ok(line) = serde_json::to_string(&Value::Object(record)) else {
        return;
    };
    if let Some(path) = std::env::var_os("MMEM_RUNTIME_TIMING_FILE") {
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "{line}");
        }
    } else {
        eprintln!("[mmem-timing] {line}");
    }
}
