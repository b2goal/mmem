use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

pub const PROTOCOL_VERSION: u8 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub struct WorkerRequest {
    pub version: u8,
    pub request_id: String,
    pub op: String,
    pub deadline_ms: u64,
    pub model_identity: String,
    pub payload: Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub version: u8,
    pub request_id: String,
    pub ok: bool,
    pub dimension: Option<usize>,
    pub payload: Value,
    pub error: Option<String>,
}

impl WorkerRequest {
    pub fn new(op: impl Into<String>, model_identity: impl Into<String>, payload: Value) -> Self {
        Self {
            version: PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            op: op.into(),
            deadline_ms: 120_000,
            model_identity: model_identity.into(),
            payload,
        }
    }

    pub fn with_deadline_ms(mut self, deadline_ms: u64) -> Self {
        self.deadline_ms = deadline_ms.max(1);
        self
    }
}

pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, String> {
    rmp_serde::to_vec_named(value).map_err(|err| format!("messagepack encode failed: {err}"))
}

pub fn decode<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, String> {
    rmp_serde::from_slice(bytes).map_err(|err| format!("messagepack decode failed: {err}"))
}
