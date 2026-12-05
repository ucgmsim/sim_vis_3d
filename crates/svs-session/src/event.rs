//! Session events (DESIGN.md §12.4), sent as Server-Sent Events by `GET /events` and
//! consumed in-process by the GUI.
//!
//! SSE framing: `event: {Event::name()}` and `data: {Event::data_json()}`.

use crate::command::{Origin, StateField};
use crate::error::ApiError;
use crate::status::Status;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One event. Serde form (externally tagged, `{"state": {...}}`) is for in-process use and
/// the JSON Schema; the wire form is SSE (`name` + `data_json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    /// A batch was accepted.
    State(StateEvent),
    /// A revision became ready.
    Ready(ReadyEvent),
    /// Status changed (throttled to 4 Hz while loading).
    Status(Box<Status>),
    /// Something failed outside a request (e.g. a decode).
    Error(ApiError),
}

impl Event {
    /// The SSE event name.
    pub fn name(&self) -> &'static str {
        match self {
            Event::State(_) => "state",
            Event::Ready(_) => "ready",
            Event::Status(_) => "status",
            Event::Error(_) => "error",
        }
    }

    /// The SSE data line (the payload without the tag).
    pub fn data_json(&self) -> String {
        let v = match self {
            Event::State(e) => serde_json::to_string(e),
            Event::Ready(e) => serde_json::to_string(e),
            Event::Status(s) => serde_json::to_string(s),
            Event::Error(e) => serde_json::to_string(e),
        };
        v.expect("events serialise")
    }
}

/// `event: state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateEvent {
    /// The new revision.
    pub revision: u64,
    /// Who submitted the batch.
    pub origin: Origin,
    /// The batch's ops.
    pub ops: Vec<String>,
    /// Parts of the state that changed.
    pub changed: Vec<StateField>,
}

/// `event: ready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ReadyEvent {
    /// The revision now ready.
    pub revision: u64,
    /// Frame drawn.
    pub shown_frame: u32,
}
