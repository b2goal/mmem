//! Minimal MCP stdio adapter for the native runtime.
//!
//! It deliberately owns only JSON-RPC/MCP framing. All writes, retrieval and
//! model lifecycle operations go through the resident Rust host, so
//! `tools/list` remains model-free and a stdio connection can be short-lived.

use crate::host::{
    control_request, ensure, send_to_locator, ControlRequest, ControlResponse, Locator,
};
use crate::timing;
use serde_json::{json, Map, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::{Duration, Instant};

const EMPTY_RECALL: &str = "No matching observations found.";
const MCP_PROTOCOL_VERSION: &str = "2026-07-28";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2026-07-28", "2025-11-25", "2025-06-18"];
const MCP_INSTRUCTIONS: &str = "Use mmem as project-scoped evidence memory. Recall prior decisions with memory_recall or memory_smart_search before relying on them. Use memory_observe for traces and memory_save only for explicit curated facts. Preserve provenance and follow any curation instructions in recall results.";
const CURATION_PROMPT: &str = r#"<action_instructions>
If any hit above is garbage, meta-envelope noise, or an outdated fact, you must curate it now:
- Garbage / meta-envelope noise ([memory_*] args=...) -> memory_invalidate(observation_id=<id>, reason="<why>")
- Outdated fact with a replacement that already exists -> memory_invalidate(observation_id=<old>, superseded_by=<new>, reason="<why>")
- Saving the current truth -> memory_save(content=<new>, supersedes=<old>, supersedes_reason="<why>")
Rules: reason is required (audit trail); prefer superseded over invalid when unsure; one unit at a time; memory_reactivate restores mistakes.
Read-only task (e.g. a research subagent)? Do not skip silently — list the curation-worthy observation_ids and the needed action in your final answer so the parent agent can curate.
</action_instructions>"#;

pub fn run(home: &Path) -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    let mut readiness = HostReadiness::default();
    for line in stdin.lock().lines() {
        let line = line.map_err(|err| format!("read MCP stdin: {err}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(err) => {
                write_message(
                    &mut stdout,
                    &json!({
                        "jsonrpc": "2.0", "id": Value::Null,
                        "error": {"code": -32700, "message": format!("Parse error: {err}")}
                    }),
                )?;
                continue;
            }
        };
        if request.get("jsonrpc") != Some(&Value::String("2.0".to_owned()))
            || request.get("method").and_then(Value::as_str).is_none()
        {
            write_message(
                &mut stdout,
                &json!({
                    "jsonrpc": "2.0",
                    "id": request.get("id").cloned().unwrap_or(Value::Null),
                    "error": {"code": -32600, "message": "Invalid Request"}
                }),
            )?;
            continue;
        }
        if request
            .get("method")
            .and_then(Value::as_str)
            .map_or(false, |method| method.starts_with("notifications/"))
        {
            continue;
        }
        let response = handle_request(home, &request, &mut readiness);
        write_message(&mut stdout, &response)?;
    }
    stdout
        .flush()
        .map_err(|err| format!("flush MCP stdout: {err}"))
}

#[derive(Default)]
struct HostReadiness {
    locator: Option<Locator>,
}

impl HostReadiness {
    fn ensure_locator(&mut self, home: &Path) -> Result<Locator, String> {
        if let Some(locator) = &self.locator {
            return Ok(locator.clone());
        }
        let locator = ensure(home, Duration::from_secs(10))?;
        self.locator = Some(locator.clone());
        Ok(locator)
    }

    fn request(&mut self, home: &Path, request: ControlRequest) -> Result<ControlResponse, String> {
        let locator = self.ensure_locator(home)?;
        match send_to_locator(&locator, &request) {
            Ok(response) => Ok(response),
            Err(first_error) => {
                self.locator = None;
                let locator = ensure(home, Duration::from_secs(10))?;
                self.locator = Some(locator.clone());
                send_to_locator(&locator, &request).map_err(|retry_error| {
                    format!("host request failed: {first_error}; recovery failed: {retry_error}")
                })
            }
        }
    }
}

fn handle_request(home: &Path, request: &Value, readiness: &mut HostReadiness) -> Value {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    let method = request.get("method").and_then(Value::as_str).unwrap_or("");
    match method {
        "initialize" => initialize_response(id, request),
        "ping" => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
        "tools/list" => json!({
            "jsonrpc": "2.0", "id": id,
            "result": {"tools": tool_definitions()}
        }),
        "tools/call" => match call_tool(
            home,
            request.get("params").unwrap_or(&Value::Null),
            readiness,
        ) {
            Ok(text) => {
                json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": text}], "isError": false}})
            }
            Err(error) => {
                json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": format!("Error: {error}")}], "isError": true}})
            }
        },
        _ => json!({
            "jsonrpc": "2.0", "id": id,
            "error": {"code": -32601, "message": format!("Method not found: {method}")}
        }),
    }
}

fn initialize_response(id: Value, request: &Value) -> Value {
    let requested = request
        .get("params")
        .and_then(|params| params.get("protocolVersion"))
        .and_then(Value::as_str);
    match requested {
        Some(version) if !SUPPORTED_PROTOCOL_VERSIONS.contains(&version) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32022,
                "message": "Unsupported protocol version",
                "data": {"supported": SUPPORTED_PROTOCOL_VERSIONS, "requested": version}
            }
        }),
        Some(version) => json!({
            "jsonrpc": "2.0", "id": id,
            "result": initialize_result(version)
        }),
        None => json!({
            "jsonrpc": "2.0", "id": id,
            "result": initialize_result(MCP_PROTOCOL_VERSION)
        }),
    }
}

fn initialize_result(protocol_version: &str) -> Value {
    json!({
        "protocolVersion": protocol_version,
        "capabilities": {"tools": {"listChanged": false}},
        "serverInfo": {"name": "mmem", "version": env!("CARGO_PKG_VERSION")},
        "instructions": MCP_INSTRUCTIONS
    })
}

fn call_tool(home: &Path, params: &Value, readiness: &mut HostReadiness) -> Result<String, String> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "tools/call requires name".to_owned())?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !args.is_object() {
        return Err("tools/call arguments must be an object".to_owned());
    }
    let (op, payload) = tool_operation(name, args)?;
    let total_started = Instant::now();
    let ensure_started = Instant::now();
    let _ = readiness.ensure_locator(home)?;
    let ensure_ms = ensure_started.elapsed().as_secs_f64() * 1000.0;
    let host_started = Instant::now();
    let response = readiness.request(home, control_request(op, payload))?;
    let host_ms = host_started.elapsed().as_secs_f64() * 1000.0;
    timing::log(
        "mcp.tool_call",
        total_started,
        json!({
            "tool": name,
            "ensure_host_ms": ensure_ms,
            "host_roundtrip_ms": host_ms,
            "ok": response.ok,
        }),
    );
    if !response.ok {
        return Err(response
            .error
            .unwrap_or_else(|| "native host request failed".to_owned()));
    }
    let result = response
        .payload
        .get("result")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            serde_json::to_string(response.payload.get("result").unwrap_or(&response.payload)).ok()
        })
        .unwrap_or_default();
    if matches!(name, "memory_recall" | "memory_smart_search") && result.trim() != EMPTY_RECALL {
        return Ok(format!("{result}\n\n{CURATION_PROMPT}"));
    }
    Ok(result)
}

fn tool_operation(name: &str, args: Value) -> Result<(&'static str, Value), String> {
    let object = args.as_object().cloned().unwrap_or_default();
    validate_required(name, &object)?;
    let payload = Value::Object(object);
    let op = match name {
        "memory_observe" => "memory_observe",
        "memory_save" => "memory_save",
        "memory_invalidate" => "memory_invalidate",
        "memory_reactivate" => "memory_reactivate",
        "memory_sessions" => "memory_sessions",
        "memory_recall" => "memory_recall",
        "memory_smart_search" => "memory_smart_search",
        "zeromem_explain" => "zeromem_explain",
        _ => return Err(format!("unknown tool: {name}")),
    };
    let mut payload = payload;
    if name == "memory_observe" {
        let metadata = payload
            .get("metadata_json")
            .and_then(Value::as_str)
            .unwrap_or("{}");
        let metadata_value: Value = serde_json::from_str(metadata)
            .map_err(|err| format!("invalid metadata_json: {err}"))?;
        payload
            .as_object_mut()
            .expect("object")
            .insert("metadata".to_owned(), metadata_value);
    }
    if name == "memory_save" {
        if let Some(value) = payload.as_object_mut().expect("object").remove("type") {
            payload
                .as_object_mut()
                .expect("object")
                .insert("memory_type".to_owned(), value);
        }
    }
    Ok((op, payload))
}

fn tool_definitions() -> Vec<Value> {
    let mut tools = vec![
        tool(
            "memory_invalidate",
            "Mark a unit invalid or superseded.",
            json!({"type":"object","properties":{"observation_id":{"type":"string"},"reason":{"type":"string"},"superseded_by":{"type":"string"},"session_id":{"type":"string"}},"required":["observation_id","reason"]}),
        ),
        tool(
            "memory_observe",
            "Record an interaction trace unit for later retrieval.",
            json!({"type":"object","properties":{"content":{"type":"string","description":"Trace content"},"project":{"type":"string","description":"Project scope slug"},"session_id":{"type":"string","description":"Application session identifier","default":""},"hook_type":{"type":"string","default":"observation"},"metadata_json":{"type":"string","default":"{}"}},"required":["content","project"]}),
        ),
        tool(
            "memory_reactivate",
            "Restore an invalidated or superseded unit to active.",
            json!({"type":"object","properties":{"observation_id":{"type":"string"},"session_id":{"type":"string"},"reason":{"type":"string"}},"required":["observation_id"]}),
        ),
        tool(
            "memory_recall",
            "Search interaction traces for evidence relevant to a query.",
            query_schema(false),
        ),
        tool(
            "memory_save",
            "Save a curated fact or decision with higher retrieval weight.",
            json!({"type":"object","properties":{"content":{"type":"string"},"session_id":{"type":"string"},"project":{"type":"string"},"type":{"type":"string"},"concepts":{"type":"string"},"files":{"type":"string"},"supersedes":{"type":"string"},"supersedes_reason":{"type":"string"}},"required":["content"]}),
        ),
        tool(
            "memory_sessions",
            "List recent sessions and observation counts.",
            json!({"type":"object","properties":{"project":{"type":"string"}}}),
        ),
        tool(
            "memory_smart_search",
            "Hybrid search with optional expansion of observation IDs.",
            query_schema(true),
        ),
        tool(
            "zeromem_explain",
            "Show native retrieval/index routing diagnostics.",
            json!({"type":"object","properties":{"query":{"type":"string","default":""},"project":{"type":"string","default":""}}}),
        ),
    ];
    tools.sort_by(|left, right| {
        left.get("name")
            .and_then(Value::as_str)
            .cmp(&right.get("name").and_then(Value::as_str))
    });
    tools
}

fn query_schema(expand: bool) -> Value {
    let mut properties = Map::new();
    properties.insert(
        "query".to_owned(),
        json!({"type":"string","description":"Search query"}),
    );
    properties.insert("limit".to_owned(), json!({"type":"integer","default":10}));
    properties.insert("project".to_owned(), json!({"type":"string"}));
    properties.insert(
        "token_budget".to_owned(),
        json!({"type":"integer","default":0}),
    );
    properties.insert(
        "format".to_owned(),
        json!({"type":"string","enum":["full","compact","narrative"],"default":"full"}),
    );
    properties.insert(
        "include_invalid".to_owned(),
        json!({"type":"boolean","default":false}),
    );
    properties.insert(
        "include_meta".to_owned(),
        json!({"type":"boolean","default":false}),
    );
    properties.insert("dense".to_owned(), json!({"type":"boolean","default":true}));
    if expand {
        properties.insert("expand_ids".to_owned(), json!({"type":"string"}));
    }
    json!({"type":"object","properties":properties,"required":["query"]})
}

fn tool(name: &str, description: &str, input_schema: Value) -> Value {
    json!({"name":name,"title":name,"description":description,"inputSchema":input_schema})
}

fn validate_required(name: &str, args: &Map<String, Value>) -> Result<(), String> {
    let required: &[&str] = match name {
        "memory_observe" => &["content", "project"],
        "memory_recall" | "memory_smart_search" => &["query"],
        "memory_invalidate" => &["observation_id", "reason"],
        "memory_reactivate" => &["observation_id"],
        "zeromem_explain" => &[],
        _ => &[],
    };
    for key in required {
        if !args.contains_key(*key) {
            return Err(format!("{name} requires argument {key}"));
        }
    }
    Ok(())
}

fn write_message(writer: &mut impl Write, message: &Value) -> Result<(), String> {
    serde_json::to_writer(&mut *writer, message)
        .map_err(|err| format!("encode MCP response: {err}"))?;
    writer
        .write_all(b"\n")
        .map_err(|err| format!("write MCP response: {err}"))?;
    writer
        .flush()
        .map_err(|err| format!("flush MCP response: {err}"))
}
