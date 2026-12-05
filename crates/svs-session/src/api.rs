//! Request and response bodies of the agent API (DESIGN.md §13.2), shared by the server
//! and `svs ctl`.

use crate::command::CameraPatch;
use crate::command::{Command, Created, Note};
use crate::state::ViewState;
use crate::status::{GpuInfo, Status};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use svs_core::{DisplayDefaults, RuptureSummary};

/// API path prefix.
pub const API_PREFIX: &str = "/api/v1";
/// Default listen address (§13).
pub const DEFAULT_LISTEN: &str = "127.0.0.1:7878";
/// Default `timeout_ms` of waits and screenshots.
pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;
/// Screenshot response header: revision drawn.
pub const HEADER_REVISION: &str = "X-Svs-Revision";
/// Screenshot response header: frame drawn.
pub const HEADER_FRAME: &str = "X-Svs-Frame";
/// Screenshot response header: JSON of the level drawn per slice.
pub const HEADER_LEVELS: &str = "X-Svs-Levels";
/// Screenshot response header: adapter name.
pub const HEADER_ADAPTER: &str = "X-Svs-Adapter";
/// Optional request header naming the client for `Origin::Api { client }`; absent =
/// `"api"`.
pub const HEADER_CLIENT: &str = "X-Svs-Client";

/// Encoding of numeric responses (`format=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataFormat {
    /// JSON (default).
    #[default]
    Json,
    /// CSV (moment rate).
    Csv,
    /// NumPy `.npy` v1.0, little-endian, C order.
    Npy,
}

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

// ---------------------------------------------------------------------------------------
// health, info, state
// ---------------------------------------------------------------------------------------

/// `GET /health`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Always true when the server answers.
    pub ok: bool,
    /// svs version.
    pub version: String,
    /// Store path.
    pub store: String,
    /// The adapter; `None` headless without one.
    pub gpu: Option<GpuInfo>,
}

/// `GET /info`: store summary (§13.2).
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InfoResponse {
    /// Store path.
    pub store: String,
    /// Root `format_version`.
    pub format_version: u32,
    /// Level-0 grid.
    pub grid: GridInfo,
    /// Pyramid levels.
    pub levels: Vec<LevelSummary>,
    /// §31: the finest level with a volume (planes, peak, Vs); the surface pyramid starts
    /// at level 0.
    #[serde(default)]
    pub volume_finest_level: u8,
    /// §31: the volume's finest spacing (m).
    #[serde(default)]
    pub volume_spacing_m: f64,
    /// §31: the surface's finest spacing (m), the level-0 grid's.
    #[serde(default)]
    pub surface_spacing_m: f64,
    /// Frame times.
    pub frames: FramesInfo,
    /// Default vmax per kind (and on the surface).
    pub display: DisplayDefaults,
    /// `/material/vs` [p1, p99] (m/s).
    pub vs_range_m_s: Option<[f64; 2]>,
    /// `/material/vp` max (m/s).
    pub vp_max_m_s: Option<f64>,
    /// Rupture summary.
    pub rupture: Option<RuptureSummary>,
    /// Unit of each API quantity (`"mag": "m/s"`, `"position": "km"`, ...).
    pub units: BTreeMap<String, String>,
    /// The world-frame string (§3).
    pub world_frame: String,
    /// The schema's `layout` object.
    pub layout: serde_json::Value,
    /// Whether each stored frame is a window maximum (`layout.time_aggregate = "max"`, the
    /// `small` preset, §30.2) rather than an instantaneous frame.
    #[serde(default)]
    pub envelope: bool,
    /// Source frames per stored frame (root `time_stride`).
    #[serde(default)]
    pub time_stride: u32,
    /// `"none"` or `"max"` (root `time_aggregate`, §30.2).
    #[serde(default)]
    pub time_aggregate: String,
    /// The relief of a curvilinear store (absent on a flat store).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relief: Option<ReliefInfo>,
    /// Geographic context counts and attribution (absent without `/context`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<svs_core::ContextSummary>,
    /// Every grid, top first (one for a single-grid store; DESIGN.md §32). For a
    /// multi-grid store `grid` above is the stacked scene grid (the top grid laterally,
    /// every grid's layers as scene layers k).
    #[serde(default)]
    pub grids: Vec<GridSummary>,
}

/// One grid of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridSummary {
    /// Grid number (0 = top).
    pub grid: u8,
    /// Level-0 spacing (m).
    pub h_m: f64,
    /// SW4 position of node (0, 0, 0) (m; nominal z if curvilinear).
    pub origin_m: [f64; 3],
    /// Level-0 node counts (ni, nj, nk).
    pub shape: [u32; 3],
    /// Whether the grid is curvilinear.
    pub curvilinear: bool,
    /// SW4 z range the grid owns (m): `depth_top_m < z <= depth_bottom_m`.
    pub depth_range_m: [f64; 2],
    /// Pyramid levels.
    pub levels: u8,
    /// Finest level with a whole volume.
    pub volume_finest_level: u8,
    /// Level-0 layers stored (all of them when `volume_finest_level` is 0; the slab's
    /// otherwise, 0 without one).
    pub level0_nk: u32,
    /// Mean SW4 z of the deepest level-0 slab layer (m); absent without a slab.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slab_depth_m: Option<f64>,
    /// Scene k of the grid's first layer (the scene's depth slices and cuts count scene
    /// layers top down through every grid).
    pub k_offset: u32,
}

impl GridSummary {
    /// The `/info` summary of each grid of a scene.
    pub fn of_scene(scene: &svs_core::SceneInfo) -> Vec<GridSummary> {
        scene
            .grid_list()
            .iter()
            .map(|g| GridSummary {
                grid: g.n,
                h_m: g.h_m(),
                origin_m: g.grid.origin_m,
                shape: g.grid.shape.map(|n| n as u32),
                curvilinear: g.curvilinear,
                depth_range_m: [g.depth_top_m, g.depth_bottom_m],
                levels: g.levels.len() as u8,
                volume_finest_level: g.volume_finest_level,
                level0_nk: g.level0_nk as u32,
                slab_depth_m: g
                    .has_slab()
                    .then(|| g.layer_depth_m.get(g.level0_nk - 1).copied())
                    .flatten(),
                k_offset: g.k_offset as u32,
            })
            .collect()
    }
}

/// Relief summary of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliefInfo {
    /// Free-surface elevation range (m).
    pub elevation_range_m: [f64; 2],
}

/// Grid summary of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridInfo {
    /// Level-0 node spacing (m).
    pub h_m: f64,
    /// SW4 origin (m).
    pub origin_m: [f64; 3],
    /// (ni, nj, nk).
    pub shape: [u32; 3],
    /// Grid azimuth (degrees).
    pub azimuth_deg: f64,
}

/// A level of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelSummary {
    /// Level number.
    pub level: u8,
    /// Cumulative per-axis factors from level 0 (§27.1).
    pub factors: [u32; 3],
    /// (ni_L, nj_L, nk_L).
    pub shape: [u32; 3],
}

/// Frame summary of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FramesInfo {
    /// Number of frames.
    pub n: u32,
    /// Time of frame 0 (s).
    pub t0_s: f64,
    /// Frame interval (s).
    pub dt_s: f64,
}

/// `GET /state`: the state plus `revision` and `status` (§13.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateResponse {
    /// The state.
    pub state: ViewState,
    /// Current revision.
    pub revision: u64,
    /// Current status.
    pub status: Status,
}

// ---------------------------------------------------------------------------------------
// commands and waiting
// ---------------------------------------------------------------------------------------

/// `POST /commands` body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandsRequest {
    /// The batch.
    pub commands: Vec<Command>,
    /// Optimistic concurrency.
    #[serde(default)]
    pub if_revision: Option<u64>,
    /// Wait for readiness of the new revision.
    #[serde(default)]
    pub wait: WaitMode,
    /// Wait timeout (ms).
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

/// `POST /commands` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandsResponse {
    /// New revision.
    pub revision: u64,
    /// Created ids.
    pub created: Created,
    /// Clamps and adjustments.
    pub notes: Vec<Note>,
    /// The new state.
    pub state: ViewState,
    /// Status at reply time (ready if `wait = ready` succeeded).
    pub status: Status,
}

/// `GET /wait` query.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WaitQuery {
    /// Revision to wait for; `None` = current.
    #[serde(default)]
    pub revision: Option<u64>,
    /// Timeout (ms), default 30000.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Allow waiting while playing (else `409 playing`).
    #[serde(default)]
    pub allow_playing: bool,
}

/// `GET /wait` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaitResponse {
    /// Revision waited for.
    pub revision: u64,
    /// Status at the time.
    pub status: Status,
}

// ---------------------------------------------------------------------------------------
// moment rate
// ---------------------------------------------------------------------------------------

/// `GET /moment-rate` query.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct MomentRateQuery {
    #[serde(default)]
    pub t0: Option<f64>,
    #[serde(default)]
    pub t1: Option<f64>,
    #[serde(default)]
    pub format: Option<DataFormat>,
}

// ---------------------------------------------------------------------------------------
// screenshots
// ---------------------------------------------------------------------------------------

/// Screenshot overlays (§13.5).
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

/// `POST /screenshot` body (§13.5). Overrides never touch the session.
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

// ---------------------------------------------------------------------------------------
// discovery (§13.7)
// ---------------------------------------------------------------------------------------

/// `$XDG_RUNTIME_DIR/sim-vis-3d/session-<pid>.json` (mode 0600), read by `svs ctl` to find a running session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryFile {
    /// Base URL, e.g. `http://127.0.0.1:7878/api/v1`.
    pub url: String,
    /// Bearer token; `None` with `--no-token`.
    pub token: Option<String>,
    /// Server process id.
    pub pid: u32,
    /// Store path.
    pub store: String,
    /// Start time, RFC 3339 UTC.
    pub started_utc: String,
}
