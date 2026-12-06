//! Screenshot and moment-rate types the engine still uses (removed with the engine's
//! snapshot API in a later step).

use crate::command::CameraPatch;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default `timeout_ms` of screenshots.
pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;

/// Whether a request waits for readiness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitMode {
    /// Return at once.
    #[default]
    None,
    /// Return when `Status.ready_revision` ≥ the new revision.
    Ready,
}

/// Screenshot overlays.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
#[allow(missing_docs)]
pub struct Overlays {
    pub colour_bar: bool,
    pub compass: bool,
    pub time: bool,
    pub labels: bool,
}

impl Default for Overlays {
    fn default() -> Self {
        Overlays { colour_bar: true, compass: true, time: true, labels: true }
    }
}

/// `POST /screenshot` body. Overrides never touch the session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ScreenshotRequest {
    /// Width (px).
    pub width: u32,
    /// Height (px).
    pub height: u32,
    /// Camera override merged onto the session camera.
    pub camera: Option<CameraPatch>,
    /// Time override (rendered from private textures).
    pub time_s: Option<f64>,
    /// Overlays.
    pub overlays: Overlays,
    /// Wait for readiness first (default `ready`).
    pub wait: WaitMode,
    /// Timeout (ms).
    pub timeout_ms: u64,
}

impl Default for ScreenshotRequest {
    /// 1600×1000, session camera and time, all overlays, wait ready, 30 s.
    fn default() -> Self {
        ScreenshotRequest {
            width: 1600,
            height: 1000,
            camera: None,
            time_s: None,
            overlays: Overlays::default(),
            wait: WaitMode::Ready,
            timeout_ms: DEFAULT_TIMEOUT_MS,
        }
    }
}

/// What a screenshot drew (the `X-Svs-*` headers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenshotMeta {
    /// Revision drawn.
    pub revision: u64,
    /// Frame drawn.
    pub frame: u32,
    /// Level drawn per slice id (`X-Svs-Levels`).
    pub levels: BTreeMap<u32, u8>,
    /// Adapter name.
    pub adapter: String,
}

/// The moment-rate curve (`GET /moment-rate`):
/// `{"time_s", "rate_nm_s", "m0_nm", "units": "N m/s"}`. Time may be negative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MomentRate {
    /// Sample times (s).
    pub time_s: Vec<f64>,
    /// Moment rate (N m/s).
    pub rate_nm_s: Vec<f64>,
    /// Seismic moment with SW4's rigidity (N m).
    pub m0_nm: f64,
    /// `"N m/s"`.
    pub units: String,
}
