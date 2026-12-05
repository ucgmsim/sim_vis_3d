//! Request and response bodies of the agent API (DESIGN.md §13.2), shared by the server,
//! `svs ctl`, `svs mcp` and the JSON Schema (`svs api-schema`).
//!
//! Query-string types hold the raw strings of comma-separated values (`node=80,80,0`);
//! their `parse` methods turn them into typed requests (WP-R7a/b).

use crate::command::CameraPatch;
use crate::command::{Command, Created, Note};
use crate::saved::SavedView;
use crate::state::{PickTarget, ViewState};
use crate::status::{GpuInfo, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use svs_core::scene::MomentPair;
use svs_core::{Camera, DisplayDefaults, RuptureSummary, SegmentSummary};
use svs_schema::MomentCurve;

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
/// R0: optional request header naming the client for `Origin::Api { client }`; absent =
/// `"api"` (design silent).
pub const HEADER_CLIENT: &str = "X-Svs-Client";

/// Encoding of numeric responses (`format=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WaitMode {
    /// Return at once.
    #[default]
    None,
    /// Return when `Status.ready_revision` ≥ the new revision.
    Ready,
}

// ---------------------------------------------------------------------------------------
// PickHit (§13.2), also produced by svs_render::pick
// ---------------------------------------------------------------------------------------

/// A resolved pick (§13.2):
/// `{"target": {"rupture": {...}}, "hit_km": [...], "node": [...], "node_km": [...],
/// "rupture": {...}}`. R9 (§26.2): a pick is a marker with a position label; it carries no
/// value or series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PickHit {
    /// What was hit.
    pub target: PickTarget,
    /// Hit position, world km (vertical exaggeration undone).
    pub hit_km: [f64; 3],
    /// Snapped level-0 node.
    pub node: [u32; 3],
    /// The node's world position (km).
    pub node_km: [f64; 3],
    /// For rupture hits: the cell's timing and slip.
    #[serde(default)]
    pub rupture: Option<PickRupture>,
    /// WP-MG2: on a multi-grid store, the grid that owns the hit, its nearest node there and
    /// the hit's depth; absent on single-grid stores (where `node` is that grid's node).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<PickGrid>,
}

/// The grid part of a [`PickHit`] (WP-MG2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PickGrid {
    /// Grid number (0 = top).
    pub grid: u8,
    /// Nearest level-0 node of that grid (its own i, j, k).
    pub node: [u32; 3],
    /// SW4 depth of the hit (m, down).
    pub depth_m: f64,
}

impl PickGrid {
    /// The grid, node and depth of a hit at `hit_km` (true world km) snapped to scene node
    /// `scene_node`; `None` on a single-grid scene.
    pub fn locate(
        scene: &svs_core::SceneInfo,
        scene_node: [u32; 3],
        hit_km: [f64; 3],
    ) -> Option<Self> {
        if !scene.multi_grid() {
            return None;
        }
        let (n, k) = svs_core::stack::grid_of_scene_k(&scene.grids, scene_node[2] as usize);
        let g = &scene.grids[n].grid;
        let snap = |c_m: f64, a: usize| {
            ((c_m - g.origin_m[a]) / g.h_m[a] + 0.5).floor().clamp(0.0, (g.shape[a] - 1) as f64)
                as u32
        };
        // World Y is SW4 x (i), world X is SW4 y (j).
        let (i, j) = (snap(hit_km[1] * 1000.0, 0), snap(hit_km[0] * 1000.0, 1));
        Some(PickGrid { grid: n as u8, node: [i, j, k as u32], depth_m: -hit_km[2] * 1000.0 })
    }
}

/// The rupture part of a [`PickHit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PickRupture {
    /// Cell onset (s).
    pub onset_s: f64,
    /// Slip so far at the current time (m).
    pub slip_so_far_m: f64,
    /// Final slip (m).
    pub final_slip_m: f64,
}

// ---------------------------------------------------------------------------------------
// health, info, state
// ---------------------------------------------------------------------------------------

/// `GET /health`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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
/// R0: §13.2 lists the contents in prose; the field names below are R0's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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
    /// The schema's `layout` object (provisional until WP4b).
    pub layout: serde_json::Value,
    /// Whether each stored frame is a window maximum (`layout.time_aggregate = "max"`, the
    /// `small` preset, §30.2) rather than an instantaneous frame. R7: added.
    #[serde(default)]
    pub envelope: bool,
    /// Source frames per stored frame (root `time_stride`).
    #[serde(default)]
    pub time_stride: u32,
    /// `"none"` or `"max"` (root `time_aggregate`, §30.2).
    #[serde(default)]
    pub time_aggregate: String,
    /// WP-TOPO2: the relief of a curvilinear store (absent on a flat store).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relief: Option<ReliefInfo>,
    /// WP-CTX2: geographic context counts and attribution (absent without `/context`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<svs_core::ContextSummary>,
    /// WP-MG2: every grid, top first (one for a single-grid store; DESIGN.md §32). For a
    /// multi-grid store `grid` above is the stacked scene grid (the top grid laterally,
    /// every grid's layers as scene layers k).
    #[serde(default)]
    pub grids: Vec<GridSummary>,
}

/// WP-MG2: one grid of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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

/// WP-TOPO2: relief summary of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReliefInfo {
    /// Free-surface elevation range (m).
    pub elevation_range_m: [f64; 2],
    /// `"stored"` (`/grid/layer_weight`) or `"linear_fallback"` (an older store without
    /// it: w(k) linear in the layer depth).
    pub layer_weight: String,
}

/// Grid summary of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LevelSummary {
    /// Level number.
    pub level: u8,
    /// Cumulative per-axis factors from level 0 (§27.1).
    pub factors: [u32; 3],
    /// (ni_L, nj_L, nk_L).
    pub shape: [u32; 3],
}

/// Frame summary of `/info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FramesInfo {
    /// Number of frames.
    pub n: u32,
    /// Time of frame 0 (s).
    pub t0_s: f64,
    /// Frame interval (s).
    pub dt_s: f64,
}

/// `GET /state`: a [`SavedView`] plus `revision` and `status` (§13.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateResponse {
    /// The saved view (`svs_view_version`, `store`, `state`, `positions`).
    #[serde(flatten)]
    pub view: SavedView,
    /// Current revision.
    pub revision: u64,
    /// Current status.
    pub status: Status,
}

/// `POST /state?strict=` query.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct PostStateQuery {
    /// Refuse a view saved on another store.
    #[serde(default)]
    pub strict: bool,
}

// ---------------------------------------------------------------------------------------
// commands and waiting
// ---------------------------------------------------------------------------------------

/// `POST /commands` body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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

/// `POST /commands` (and `POST /state`) response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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

/// What `GET /wait` waits for. R0: only `ready` exists (§12.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WaitUntil {
    /// `ready_revision` ≥ revision.
    #[default]
    Ready,
}

/// `GET /wait` query.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct WaitQuery {
    /// Revision to wait for; `None` = current.
    #[serde(default)]
    pub revision: Option<u64>,
    /// Condition.
    #[serde(default)]
    pub until: WaitUntil,
    /// Timeout (ms), default 30000.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Allow waiting while playing (else `409 playing`).
    #[serde(default)]
    pub allow_playing: bool,
}

/// `GET /wait` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WaitResponse {
    /// Revision waited for.
    pub revision: u64,
    /// Status at the time.
    pub status: Status,
}

/// `GET /events` query.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct EventsQuery {
    /// Replay ring events after this revision.
    #[serde(default)]
    pub since: Option<u64>,
}

// ---------------------------------------------------------------------------------------
// project and pick
// ---------------------------------------------------------------------------------------

/// `GET /project?world_km=X,Y,Z&view=gui` query (raw).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProjectQuery {
    /// "X,Y,Z" in world km.
    pub world_km: String,
    /// View; only `gui` (default).
    #[serde(default)]
    pub view: Option<String>,
}

/// `GET /project` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectResponse {
    /// Window physical pixels of the point.
    pub screen_px: [f64; 2],
    /// In front of the camera and inside the 3D view.
    pub visible: bool,
}

/// `POST /pick` body: `{"world_km": [X,Y,Z]}` or `{"screen_px": [x,y], "view": ...}`, with
/// `"add"` (default true).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PickRequest {
    /// Where.
    #[serde(flatten)]
    pub at: PickAt,
    /// Add the hit as a pick (`false`: just return it).
    #[serde(default = "default_true")]
    pub add: bool,
}

fn default_true() -> bool {
    true
}

/// Where a pick is requested.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum PickAt {
    /// A world position (snapped per §3).
    World {
        /// World km.
        world_km: [f64; 3],
    },
    /// A pixel of a view.
    Screen {
        /// Pixel (x right, y down).
        screen_px: [f64; 2],
        /// Which view (default the GUI's).
        #[serde(default)]
        view: PickView,
    },
}

/// The view of a screen pick: `"gui"` or `{"camera": Camera, "size": [w, h]}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum PickView {
    /// The window's current camera and viewport (1600×1000 headless).
    Gui(GuiView),
    /// An explicit camera and viewport.
    Explicit {
        /// Camera.
        camera: Camera,
        /// Viewport (px).
        size: [u32; 2],
    },
}

impl Default for PickView {
    fn default() -> Self {
        PickView::Gui(GuiView::Gui)
    }
}

/// The literal `"gui"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GuiView {
    /// The GUI's view.
    #[default]
    Gui,
}

/// `POST /pick` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PickResponse {
    /// The hit, or `None`.
    pub hit: Option<PickHit>,
    /// Id of the added pick.
    pub pick_id: Option<u32>,
    /// Revision after the request.
    pub revision: u64,
}

// ---------------------------------------------------------------------------------------
// moment rate, rupture (R9: no series or receivers, §26.2)
// ---------------------------------------------------------------------------------------

/// `GET /moment-rate` query.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[allow(missing_docs)]
pub struct MomentRateQuery {
    #[serde(default)]
    pub curve: Option<MomentCurve>,
    #[serde(default)]
    pub t0: Option<f64>,
    #[serde(default)]
    pub t1: Option<f64>,
    #[serde(default)]
    pub format: Option<DataFormat>,
}

/// `GET /moment-rate` JSON response.
pub type MomentRateResponse = crate::handle::MomentRate;

/// `GET /rupture`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuptureResponse {
    /// Segments (name, n_cells, cell grid shape).
    pub segments: Vec<SegmentSummary>,
    /// Hypocentre, world km.
    pub hypocentre_km: [f64; 3],
    /// Max final slip (m).
    pub slip_max_m: f64,
    /// M0 with each rigidity.
    pub m0_nm: MomentPair,
    /// Slip frame times (s).
    pub slip_time_s: Vec<f64>,
}

/// `GET /rupture/slip` query.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[allow(missing_docs)]
pub struct RuptureSlipQuery {
    pub time_s: f64,
    #[serde(default)]
    pub segment: Option<String>,
    #[serde(default)]
    pub format: Option<DataFormat>,
}

/// `GET /rupture/slip` response.
///
/// R0: §13.2 shows one segment's arrays; with no `segment` given the response lists every
/// segment, so the arrays sit per segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuptureSlipResponse {
    /// Requested time (s).
    pub time_s: f64,
    /// Per segment.
    pub segments: Vec<SegmentSlip>,
}

/// One segment's slip at a time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SegmentSlip {
    /// Segment name.
    pub segment: String,
    /// (Nc) (dip, strike) cells.
    pub cell_ij: Vec<[u32; 2]>,
    /// Slip so far from the history (m).
    pub slip_m: Vec<f32>,
    /// Final slip (m).
    pub final_slip_m: Vec<f32>,
    /// Onsets (s).
    pub onset_s: Vec<f32>,
}

// ---------------------------------------------------------------------------------------
// slice images and screenshots
// ---------------------------------------------------------------------------------------

/// What a slice image holds (§13.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageWhat {
    /// (rows, cols) `mag` decoded from the stored codes, before normalisation.
    #[default]
    Display,
    /// (rows, cols) Vs.
    Vs,
    /// (rows, cols, 3) u8 from the CPU colour path.
    Rgb,
}

/// `GET /slices/{id}/image` query (raw `level`: an integer or `shown`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[allow(missing_docs)]
pub struct SliceImageQuery {
    #[serde(default)]
    pub what: ImageWhat,
    #[serde(default)]
    pub frame: Option<u32>,
    #[serde(default)]
    pub level: Option<String>,
    #[serde(default)]
    pub format: Option<DataFormat>,
}

/// Metadata of a slice image (headers, or the JSON envelope with `format=json`, §13.6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SliceImageMeta {
    /// World km of pixel (0, 0)'s centre.
    pub origin_km: [f64; 3],
    /// One pixel step along columns (km vector).
    pub axis_x_km: [f64; 3],
    /// One pixel step along rows (km vector).
    pub axis_y_km: [f64; 3],
    /// Pixel size (km) along columns and rows (a pyramid level may be anisotropic).
    pub cell_km: [f64; 2],
    /// Level sampled.
    pub level: u8,
    /// Frame.
    pub frame: u32,
    /// Frame time (s).
    pub time_s: f64,
    /// Array shape.
    pub shape: Vec<usize>,
    /// Axis slices: the §3 formula as a string plus the fixed index.
    pub node_of_pixel: Option<NodeOfPixel>,
}

/// The §3 pixel-to-node rule of an axis slice image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NodeOfPixel {
    /// e.g. "(i, j=col, k=nk-1-row)".
    pub formula: String,
    /// The fixed index.
    pub index: u32,
}

/// A slice image with `format=json`: metadata plus values flattened in C order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SliceImageJson {
    /// Metadata.
    #[serde(flatten)]
    pub meta: SliceImageMeta,
    /// Values (NaN outside an oblique plane's box is `null`).
    pub values: SliceImageData,
}

/// Slice image values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum SliceImageData {
    /// f32 values (components, display, vs).
    F32(Vec<f32>),
    /// u8 RGB.
    Rgb(Vec<u8>),
}

/// Screenshot overlays (§13.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[allow(missing_docs)]
pub struct Overlays {
    pub colour_bar: bool,
    pub compass: bool,
    pub time: bool,
    pub labels: bool,
    pub picks: bool,
}

impl Default for Overlays {
    fn default() -> Self {
        Overlays { colour_bar: true, compass: true, time: true, labels: true, picks: true }
    }
}

/// Which data a screenshot draws (§13.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Resolution {
    /// What the session would show when ready.
    #[default]
    Target,
    /// Level-0 planes for axis slices.
    Full,
}

/// Screenshot background.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Background {
    /// Dark (default).
    #[default]
    Dark,
    /// Light.
    Light,
}

/// `POST /screenshot` body (§13.5). Overrides never touch the session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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
    /// Data resolution.
    pub resolution: Resolution,
    /// Wait for readiness first (default `ready`).
    pub wait: WaitMode,
    /// Timeout (ms).
    pub timeout_ms: u64,
    /// MSAA sample count (default 1).
    pub msaa: u32,
    /// Background.
    pub background: Background,
}

impl Default for ScreenshotRequest {
    /// 1600×1000, session camera and time, all overlays, target resolution, wait ready,
    /// 30 s, no MSAA, dark.
    fn default() -> Self {
        ScreenshotRequest {
            width: 1600,
            height: 1000,
            camera: None,
            time_s: None,
            overlays: Overlays::default(),
            resolution: Resolution::Target,
            wait: WaitMode::Ready,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            msaa: 1,
            background: Background::Dark,
        }
    }
}

/// `GET /screenshot.png` query (raw `overlays`: comma list).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[allow(missing_docs)]
pub struct ScreenshotQuery {
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub overlays: Option<String>,
}

/// What a screenshot drew (the `X-Svs-*` headers; also MCP's text block).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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

/// `$XDG_RUNTIME_DIR/sim-vis-3d/session-<pid>.json` (mode 0600), read by `svs ctl` and
/// `svs mcp` to find a running session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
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
