//! The scene store (DESIGN.md §4): the store-format constants generated from the schema
//! ([`schema`]), the [`SceneStore`] trait and the HDF5 reader [`Hdf5Store`], and the plain
//! scene model the reader produces:
//!
//! - [`geometry`]: frames, node grids, plane poses and indices (§3);
//! - [`lut`]: the stored colour tables;
//! - [`rupture`]: the rupture products of a store, as plain arrays (§4.5);
//! - [`scene`]: [`SceneInfo`], what the viewer knows about the open store;
//! - [`companding`]: the 8-bit log companding of the stored wavefield;
//! - [`texture`]: [`TexBuf`] and [`TexFrame`], GPU-ready buffers;
//! - [`stack`], [`topo`], [`context`]: grid stacks, relief and map context.
//!
//! Every path and attribute name comes from [`schema`] (no `"/..."` literals here; a
//! test enforces it).

pub mod schema;

pub mod companding;
pub mod context;
pub mod geometry;
pub mod lut;
pub mod rupture;
pub mod scene;
pub mod stack;
pub mod texture;
pub mod topo;

pub use companding::Companding;
pub use context::{Context, ContextError, ContextLine, ContextSummary, LineKind, Place, PlaceKind};
pub use geometry::{Axis, NodeGrid, PlanePose, Sw4Georef, pyramid_factors};
pub use lut::{Lut, Luts};
pub use rupture::{Isochrones, RuptureData, RuptureSegment};
pub use scene::{
    DisplayDefaults, LevelInfo, MomentPair, RuptureSummary, SceneInfo, SegmentSummary,
};
pub use schema::{DisplayKind, LutName};
pub use stack::{GridInfo, Part};
pub use texture::{TexBuf, TexFrame};
pub use topo::Topography;

pub mod codec;
mod h5;
mod raw;
pub use h5::{Hdf5Store, OpenTimings};
pub use raw::{ChunkId, IoStats};

/// Errors of the pure conversions (non-finite input, out-of-domain values).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CoreError {
    /// A position or value was NaN or infinite (§3: "non-finite input is an error").
    #[error("non-finite input: {0}")]
    NonFinite(&'static str),
    /// A value outside its domain (vmax <= 0, ...).
    #[error("{0}")]
    Domain(String),
    /// An index outside its range (a plane index outside the level grid).
    #[error("out of range: {0}")]
    OutOfRange(String),
}

/// Errors of store access.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// File system error.
    #[error("{path}: {source}")]
    Io {
        /// File.
        path: String,
        /// Cause.
        #[source]
        source: std::io::Error,
    },
    /// `format_version` not in `crate::schema::FORMAT_VERSIONS`.
    #[error("unsupported store format_version {found} (this reader accepts {accepted:?})")]
    UnsupportedVersion {
        /// Version in the file.
        found: u32,
        /// Versions accepted.
        accepted: &'static [u32],
    },
    /// A required dataset or attribute is missing or has the wrong dtype/shape/units.
    #[error("invalid store: {0}")]
    Invalid(String),
    /// The store lacks what was asked (rupture, material, a level).
    #[error("absent: {0}")]
    Absent(String),
    /// Index or frame out of range.
    #[error("out of range: {0}")]
    OutOfRange(String),
    /// A chunk failed to decode.
    #[error("decode failed: {0}")]
    Decode(String),
    /// libhdf5 error (native reader).
    #[error("hdf5: {0}")]
    Hdf5(String),
    /// A malformed `/context` group (offsets, UTF-8 names, lengths).
    #[error("invalid context: {0}")]
    Context(#[from] crate::context::ContextError),
}

/// Result of store access.
pub type Result<T, E = StoreError> = std::result::Result<T, E>;

/// Read access to a scene store: [`Hdf5Store`]; tests wrap it (counting, gating).
///
/// One wavefield field, `mag`, served as companded codes ([`TexBuf::Codes`]);
/// levels are pyramid (level `L` of `meta().levels`). No time series.
pub trait SceneStore: Send + Sync {
    /// Grid, georef, frames, levels, stats, display, LUTs.
    fn meta(&self) -> &StoreMeta;
    /// The free surface of one frame at a level of the surface pyramid
    /// (`/surface{L}/mag`), `[ni_L, nj_L, 1]`, or its `crop`.
    fn read_surface(&self, frame: usize, level: u8, crop: Option<Crop>) -> Result<TexFrame>;
    /// Rupture products, loaded eagerly at open.
    fn rupture(&self) -> Option<&RuptureData>;
    /// The relief of a curvilinear store (elevation pyramid, layer depth and
    /// weight), built at open; `None` for flat stores.
    fn topography(&self) -> Option<std::sync::Arc<crate::Topography>>;
    /// The geographic context (`/context`), read at open; `None` without one.
    fn context(&self) -> Option<std::sync::Arc<crate::Context>>;
    /// Whole volume frame of one level of grid `grid`, `[i][j][k]` order.
    fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> Result<TexFrame>;
    /// One axis plane of a level of grid `grid` (slab of thickness 1; `index` is a
    /// level-`level` index of that grid), in the `[i][j][k]` layout with the fixed axis of
    /// extent 1 (depth slice `[ni_L, nj_L, 1]`, E–W `[1, nj_L, nk_L]`, N–S
    /// `[ni_L, 1, nk_L]`). Level 0 outside a slab (a depth plane at k >= `level0_nk`) is
    /// `Absent`, never a coarser level. With `crop`, only the plane's in-plane lateral
    /// ranges (k is always whole), with the cropped extents.
    fn read_grid_plane(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
        crop: Option<Crop>,
    ) -> Result<TexFrame>;
    /// A static volume of grid `grid` at a level: peak mag (codes), Vs (f16).
    fn read_grid_static(&self, grid: u8, what: StaticField, level: u8) -> Result<TexFrame>;
    /// The lateral (i, j) chunk extents of grid `grid`'s level-`level` volume
    /// (`surface`: of the surface pyramid, grid 0), so the engine can ask for chunk-aligned
    /// [`Crop`]s of planes and surfaces. `None`: crops are not offered and every plane
    /// is read whole.
    fn lateral_chunk(&self, grid: u8, level: u8, surface: bool) -> Option<[usize; 2]>;
}

/// A lateral sub-rectangle of a plane or surface at its level: `[[i_lo, i_hi],
/// [j_lo, j_hi]]` (half-open level indices; the range along a vertical plane's normal is
/// ignored, k is always whole).
pub type Crop = [[u32; 2]; 2];

/// The `[lo, hi)` box of `crop` on a plane normal to `axis` of a level with extents
/// `shape` (the normal's range is the plane itself, k whole), clamped to `shape`.
pub(crate) fn crop_box(axis: Axis, crop: Crop, shape: [usize; 3]) -> ([usize; 3], [usize; 3]) {
    let mut lo = [0; 3];
    let mut hi = shape;
    for a in 0..2 {
        if a != axis.index() {
            hi[a] = (crop[a][1] as usize).min(shape[a]);
            lo[a] = (crop[a][0] as usize).min(hi[a]);
        }
    }
    (lo, hi)
}

/// The `[lo, hi)` sub-box of an `[i][j][k]` buffer of extents `shape`.
pub fn sub_box<T: Copy>(v: &[T], shape: [usize; 3], lo: [usize; 3], hi: [usize; 3]) -> Vec<T> {
    let [_, nj, nk] = shape;
    let mut out = Vec::with_capacity((0..3).map(|a| hi[a] - lo[a]).product());
    for i in lo[0]..hi[0] {
        for j in lo[1]..hi[1] {
            out.extend_from_slice(&v[(i * nj + j) * nk + lo[2]..(i * nj + j) * nk + hi[2]]);
        }
    }
    out
}

/// A static (time-independent) field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StaticField {
    /// `peak/mag`, companded codes.
    PeakMag,
    /// Vs at level `L`, f16, decoded from the Vs codes, which start at
    /// `volume_finest_level`.
    Vs,
    /// `/material/surface_vs_code`, level-0 Vs on the free surface at full
    /// resolution, f16 `[ni, nj, 1]` whatever level is asked; grid 0 only.
    SurfaceVs,
}

/// Decode cost of one frame of a level.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CostEstimate {
    /// Values per frame.
    pub values_per_frame: u64,
    /// Chunks per frame.
    pub chunks_per_frame: u64,
    /// Measured seconds per frame, once calibrated.
    pub seconds_per_frame: Option<f64>,
}

/// Everything about a store except its arrays (the Rust `api.StoreMeta`).
///
/// comment lists "grid, georef, frames, levels, stats, display, luts"; the
/// identity, material and layout fields are added for `SceneInfo`.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreMeta {
    /// Path as opened.
    pub path: String,
    /// Root `format_version`.
    pub format_version: u32,
    /// Root `ssi_header_sha256`.
    pub ssi_header_sha256: String,
    /// Level-0 grid.
    pub grid: NodeGrid,
    /// Georeference.
    pub georef: Sw4Georef,
    /// `/time/frame_s`.
    pub frame_times_s: Vec<f64>,
    /// Every pyramid level, level 0 first, with its cumulative factors. The
    /// surface pyramid has the same levels with `nk = 1`.
    pub levels: Vec<LevelInfo>,
    /// grid 0's finest level with a volume (`vol{L}/mag`, the peak and Vs exist for
    /// `L >= volume_finest_level`); the surface pyramid always starts at level 0.
    pub volume_finest_level: u8,
    /// Whether the top grid is curvilinear.
    pub curvilinear: bool,
    /// Estimated maximum frequency (Hz).
    pub f_max_hz: f64,
    /// Statistics attributes (`mag` measures).
    pub stats: std::collections::BTreeMap<String, f64>,
    /// `/display` attributes.
    pub display: crate::DisplayDefaults,
    /// `/display/lut/*`.
    pub luts: Luts,
    /// Vs [p1, p99] (m/s) of the Vs codes, if material is present.
    pub vs_range_m_s: Option<[f64; 2]>,
    /// Vp max (m/s) of the Vs codes, if material is present.
    pub vp_max_m_s: Option<f64>,
    /// Root `layout` attribute, raw JSON (preset, `time_stride`, `time_aggregate`, ...).
    pub layout_json: String,
    /// Root `time_stride`: source frames per stored frame.
    pub time_stride: u32,
    /// Root `time_aggregate`: `"none"` (instantaneous frames) or `"max"` (each frame the
    /// window maximum).
    pub time_aggregate: String,
    /// Every `/grids/{n}`, top first; at least one.
    pub grids: Vec<crate::GridInfo>,
}

/// The session's view of a store (built once by the engine).
pub fn scene_info(store: &dyn SceneStore) -> SceneInfo {
    let m = store.meta();
    let rupture = store.rupture().filter(|r| !r.segments.is_empty()).map(|r| {
        let segments: Vec<SegmentSummary> = r
            .segments
            .iter()
            .map(|seg| SegmentSummary {
                name: seg.name.clone(),
                n_cells: seg.n_cells() as u32,
                cell_grid_shape: seg
                    .cell_ij
                    .iter()
                    .fold([0u32; 2], |a, c| [a[0].max(c[0] + 1), a[1].max(c[1] + 1)]),
            })
            .collect();
        RuptureSummary {
            n_cells: segments.iter().map(|s| s.n_cells).sum(),
            segments,
            hypocentre_km: r.hypocentre_km,
            hypocentre_segment: r.hypocentre_segment.clone(),
            slip_max_m: r.slip_max_m,
            m0_nm: MomentPair { generator: r.m0_generator_nm, sw4: r.m0_sw4_nm },
            moment_rate_span_s: [
                r.moment_time_s.first().copied().unwrap_or(0.0),
                r.moment_time_s.last().copied().unwrap_or(0.0),
            ],
        }
    });
    // A multi-grid store is drawn in the stacked scene space (crate::stack): the
    // scene grid spans every grid's layers and the relief maps scene layers to depth.
    let (grid, topography) = if m.grids.len() > 1 {
        let top = store.topography();
        let t =
            crate::stack::stack_topography(&m.grids, top.as_deref()).map(std::sync::Arc::new).ok();
        (crate::stack::scene_grid(&m.grids), t)
    } else {
        (m.grid, store.topography())
    };
    SceneInfo {
        store_path: m.path.clone(),
        format_version: m.format_version,
        grid,
        georef: m.georef.clone(),
        levels: m.levels.clone(),
        volume_finest_level: m.volume_finest_level,
        frame_times_s: m.frame_times_s.clone(),
        display: m.display.clone(),
        stats: m.stats.clone(),
        vs_range_m_s: m.vs_range_m_s,
        vp_max_m_s: m.vp_max_m_s,
        f_max_hz: m.f_max_hz,
        curvilinear: m.curvilinear,
        rupture,
        topography,
        context_summary: store.context().map(|c| c.summary()),
        context: store.context(),
        grids: m.grids.clone(),
    }
}

/// Vs code of `vs` (m/s) between `lo` (code 0) and `hi` (code 255), as
/// `format.vs_encode`: 255 log steps, clamped.
pub fn vs_encode(vs: f64, lo: f64, hi: f64) -> u8 {
    let span = (hi.log10() - lo.log10()).max(1e-12);
    let x = (vs.log10() - lo.log10()) / span;
    let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
    (x * 255.0).round_ties_even() as u8
}

/// the 256 Vs values (m/s) of the codes between `lo` and `hi`, as `format.vs_decode`
/// in f64, rounded to f32 then f16 (what the Python reader's float32 values cast to
/// float16 give), for decoding a Vs code dataset to the f16 the renderer takes.
pub fn vs_decode_lut(lo: f64, hi: f64) -> Vec<half::f16> {
    let (l, span) = (lo.log10(), hi.log10() - lo.log10());
    (0..256u32)
        .map(|q| half::f16::from_f32(10f64.powf(l + f64::from(q) / 255.0 * span) as f32))
        .collect()
}
