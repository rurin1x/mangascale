//! Reference runner WebSocket frames, recorded as MessagePack fixtures.
//!
//! MangaScale does not embed a runner bridge yet; these types pin the envelope
//! and the payload fields a future bridge must accept, so protocol drift is
//! caught by tests instead of by a plugin.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Envelope {
    /// Method name (`start`, `progress`, `done`, `error`, `stop`, …).
    pub m: String,
    /// Request id for requests, run id for events.
    pub id: u32,
    pub d: Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StartPayload {
    /// A map with `nodes`/`preprocess`; never a JSON string.
    pub pipeline: Value,
    #[serde(default)]
    pub root: Option<String>,
    #[serde(default)]
    pub models: Option<String>,
    #[serde(default)]
    pub configs: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProgressPayload {
    pub percent: u8,
    pub phase: String,
    pub stage: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub done: Option<u32>,
    #[serde(default)]
    pub total: Option<u32>,
    #[serde(default)]
    pub elapsed: Option<f32>,
    #[serde(default)]
    pub rate: Option<f32>,
    #[serde(default)]
    pub eta: Option<f32>,
    #[serde(default)]
    pub bytes_done: Option<u64>,
    #[serde(default)]
    pub bytes_total: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DonePayload {
    pub ok: bool,
    pub cancelled: bool,
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    pub run_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ErrorPayload {
    pub message: String,
    pub fatal: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopPayload {
    pub run_id: String,
}

impl Envelope {
    pub fn start(&self) -> Option<StartPayload> {
        decode(self, "start")
    }

    pub fn progress(&self) -> Option<ProgressPayload> {
        decode(self, "progress")
    }

    pub fn done(&self) -> Option<DonePayload> {
        decode(self, "done")
    }

    pub fn error(&self) -> Option<ErrorPayload> {
        decode(self, "error")
    }

    pub fn stop(&self) -> Option<StopPayload> {
        decode(self, "stop")
    }
}

fn decode<T: serde::de::DeserializeOwned>(envelope: &Envelope, method: &str) -> Option<T> {
    if envelope.m == method {
        serde_json::from_value(envelope.d.clone()).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn envelope(bytes: &[u8]) -> Envelope {
        rmp_serde::from_slice(bytes).expect("fixture is a MessagePack envelope")
    }

    #[test]
    fn start_carries_a_structured_pipeline() {
        let frame = envelope(include_bytes!(
            "../../tests/fixtures/protocol/start.msgpack"
        ));
        assert_eq!(frame.m, "start");
        let start = frame.start().unwrap();
        assert!(
            start
                .pipeline
                .get("nodes")
                .and_then(Value::as_array)
                .is_some()
        );
        assert!(
            start
                .pipeline
                .get("preprocess")
                .and_then(Value::as_array)
                .is_some()
        );
        assert!(!start.pipeline.is_string());
        assert_eq!(start.configs.as_deref(), Some("configs"));
    }

    #[test]
    fn progress_carries_monotonic_scale_and_stage_fields() {
        let frame = envelope(include_bytes!(
            "../../tests/fixtures/protocol/progress.msgpack"
        ));
        let progress = frame.progress().unwrap();
        assert_eq!(progress.percent, 42);
        assert_eq!(progress.phase, "process");
        assert_eq!(progress.stage, "process");
        assert_eq!(progress.node.as_deref(), Some("sharp"));
        assert_eq!(progress.done, Some(2));
        assert_eq!(progress.total, Some(5));
        assert!(progress.percent <= 100);
    }

    #[test]
    fn terminal_frames_match_the_runner_contract() {
        let done = envelope(include_bytes!("../../tests/fixtures/protocol/done.msgpack"));
        assert!(done.done().is_some());
        let done = done.done().unwrap();
        assert!(done.ok);
        assert!(!done.cancelled);
        assert_eq!(done.run_id, "a1b2");

        let error = envelope(include_bytes!(
            "../../tests/fixtures/protocol/error.msgpack"
        ));
        let error = error.error().unwrap();
        assert_eq!(error.message, "invalid pipeline");
        assert!(!error.fatal);
    }

    #[test]
    fn stop_identifies_the_run() {
        let stop = envelope(include_bytes!("../../tests/fixtures/protocol/stop.msgpack"));
        assert_eq!(stop.stop().unwrap().run_id, "a1b2");
    }
}
