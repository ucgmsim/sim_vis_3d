//! Observed residency state (DESIGN.md §12.3), published by the engine as `Arc<Status>`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What is on the GPU and whether "what I asked for is on screen".
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Status {
    /// Revision the residency manager last planned for.
    pub planned_revision: u64,
    /// Latest revision whose whole target set is resident on the GPU.
    pub ready_revision: u64,
    /// `ready_revision` == current revision, and not playing.
    pub ready: bool,
    /// Frame of the data actually drawn (may lag while loading).
    pub shown_frame: u32,
    /// The volume's level.
    pub volume: LevelStatus,
    /// Per slice.
    pub slices: Vec<SliceStatus>,
    /// Outstanding work.
    pub pending: Pending,
    /// Playback.
    pub playback: PlaybackStatus,
    /// Memory against budgets.
    pub memory: MemoryStatus,
    /// Background preload.
    pub preload: PreloadStatus,
    /// The adapter.
    pub gpu: GpuInfo,
    /// The 3D view in window physical pixels (x, y, w, h); `None` headless.
    pub gui_view_rect: Option<[f32; 4]>,
    /// Instrumentation of the last presented frame (WP-R5, §27.7).
    #[serde(default)]
    pub frame_stats: FrameStats,
}

/// Volume level shown and targeted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct LevelStatus {
    /// Level drawn; `None` before the first upload.
    pub shown: Option<u8>,
    /// Level the planner wants.
    pub target: u8,
}

/// One slice's residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SliceStatus {
    /// Slice id.
    pub id: u32,
    /// Level drawn; `None` if nothing is drawn yet.
    pub shown_level: Option<u8>,
    /// Level wanted.
    pub target_level: u8,
    /// Where its data comes from.
    pub source: SliceSource,
    /// Frame of the data drawn; R0: `Option`, `None` before data (design writes `frame`).
    pub frame: Option<u32>,
}

/// Where a slice samples its data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SliceSource {
    /// The volume texture of the shown level.
    #[default]
    Volume,
    /// A level-0 plane texture.
    Plane,
}

/// Outstanding work.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Pending {
    /// Queued and running decode jobs.
    pub decode_jobs: u32,
}

/// Playback.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct PlaybackStatus {
    /// Achieved simulated seconds per wall second.
    pub effective_speed: f64,
    /// Playback is slower than asked because data lags.
    pub data_limited: bool,
}

/// Memory against budgets (bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct MemoryStatus {
    /// RAM in decoded caches.
    pub ram_bytes: u64,
    /// RAM budget.
    pub ram_budget: u64,
    /// VRAM in our textures and buffers.
    pub vram_bytes: u64,
    /// VRAM budget.
    pub vram_budget: u64,
}

/// Background preload (§16.2 level R).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct PreloadStatus {
    /// Preload level; R0: `None` when nothing is preloaded (design writes `level`).
    pub level: Option<u8>,
    /// Frames decoded.
    pub frames_done: u32,
    /// Frames to decode.
    pub frames_total: u32,
}

/// The wgpu adapter in use (also `GET /health`'s `gpu`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct GpuInfo {
    /// Adapter name, e.g. "NVIDIA GeForce RTX 2060" or "llvmpipe (LLVM ...)".
    pub adapter: String,
    /// Backend, e.g. "vulkan".
    pub backend: String,
    /// Driver name and version.
    pub driver: String,
}

/// What the last presented frame cost (WP-R5, §27.7). Decode figures are the work done for
/// that frame's planes, whenever it happened (decode-ahead included).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct FrameStats {
    /// Frames presented since the session started.
    pub presented: u64,
    /// Revision of the presented frame.
    pub revision: u64,
    /// Frame (time index) presented.
    pub frame: u32,
    /// Whether every plane was at its selected level (else a coarser stand-in was drawn).
    pub complete: bool,
    /// Values the store decoded for this frame's planes.
    pub values_decoded: u64,
    /// Bytes the store returned for this frame's planes.
    pub bytes_requested: u64,
    /// Worker milliseconds spent in the store for this frame's planes.
    pub decode_ms: f64,
    /// Milliseconds uploading textures for this frame (render thread).
    pub upload_ms: f64,
    /// Milliseconds encoding and submitting the draw (render thread).
    pub render_ms: f64,
    /// Level per drawn plane.
    pub levels: Vec<PlaneLevel>,
}

/// The level a drawn plane was selected at (§27.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PlaneLevel {
    /// `face:{i_lo,i_hi,j_lo,j_hi,top,bottom}`, `slice:{id}` or `volume`.
    pub plane: String,
    /// Selected level.
    pub level: u8,
    /// Level drawn (`None`: sampled from the coarsest volume).
    pub shown: Option<u8>,
}
