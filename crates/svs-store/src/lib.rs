//! Scene-store access (DESIGN.md §4, §10.4, revised by §23–§27): the [`SceneStore`]
//! trait, GPU-ready buffers ([`TexBuf`], [`TexFrame`], defined in svs-core and re-exported
//! here), the analytic [`SyntheticStore`] and the HDF5 reader [`Hdf5Store`].
//!
//! Every path and attribute name comes from `svs_schema` (no `"/..."` literals here; a
//! test enforces it, §4.4).

use svs_core::colour::Luts;
use svs_core::{
    Axis, LevelInfo, MomentPair, NodeGrid, RuptureData, RuptureSummary, SceneInfo, SegmentSummary,
    StoreFingerprint, Sw4Georef,
};

pub use svs_core::companding::Companding;
pub use svs_core::context::{Context, ContextError};
pub use svs_core::texture::{TexBuf, TexFrame};

pub mod synthetic;
pub use synthetic::SyntheticStore;

pub mod codec;
mod h5;
mod raw;
pub use h5::{Hdf5Store, OpenTimings};
pub use raw::{ChunkId, IoStats};

pub use svs_core::rupture;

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
    /// `format_version` not in `svs_schema::FORMAT_VERSIONS`.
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
    Context(#[from] svs_core::context::ContextError),
}

/// Result of store access.
pub type Result<T, E = StoreError> = std::result::Result<T, E>;

/// Read access to a scene store (§10.4 as revised by §24, §26, §27). Implementations:
/// [`SyntheticStore`], [`Hdf5Store`]; tests may add fakes.
///
/// One wavefield field, `mag` (§26.1), served as companded codes ([`TexBuf::Codes`]);
/// levels are the §27.1 pyramid (level `L` of `meta().levels`). No time series (§26.2).
pub trait SceneStore: Send + Sync {
    /// Grid, georef, frames, levels, stats, display, LUTs.
    fn meta(&self) -> &StoreMeta;
    /// The free surface of one frame at a level of the surface pyramid
    /// (`/surface{L}/mag`), `[ni_L, nj_L, 1]`.
    fn read_surface(&self, frame: usize, level: u8) -> Result<TexFrame>;
    /// Rupture products, loaded eagerly at open.
    fn rupture(&self) -> Option<&RuptureData>;
    /// The relief of a curvilinear store (elevation pyramid, layer depth and
    /// weight), built at open; `None` (the default) for flat stores.
    fn topography(&self) -> Option<std::sync::Arc<svs_core::Topography>> {
        None
    }
    /// The geographic context (`/context`), read at open; `None` (the default)
    /// without one.
    fn context(&self) -> Option<std::sync::Arc<svs_core::Context>> {
        None
    }
    /// (ni_L, nj_L, nk_L) of grid `grid`'s `/grids/{n}/vol{L}/mag`; level 0 of a slab
    /// has `level0_nk` layers. `[0, 0, 0]` for a level or grid the store does not have.
    fn grid_level_shape(&self, grid: u8, level: u8) -> [usize; 3];
    /// Whole volume frame of one level of grid `grid`, `[i][j][k]` order.
    fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> Result<TexFrame>;
    /// One axis plane of a level of grid `grid` (slab of thickness 1; `index` is a
    /// level-`level` index of that grid), in the `[i][j][k]` layout with the fixed axis of
    /// extent 1 (depth slice `[ni_L, nj_L, 1]`, E–W `[1, nj_L, nk_L]`, N–S
    /// `[ni_L, 1, nk_L]`). Level 0 outside a slab (a depth plane at k >= `level0_nk`) is
    /// `Absent`, never a coarser level.
    fn read_grid_plane(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
    ) -> Result<TexFrame>;
    /// A static volume of grid `grid` at a level: peak mag (codes), Vs (f16).
    fn read_grid_static(&self, grid: u8, what: StaticField, level: u8) -> Result<TexFrame>;
    /// Values and chunks per frame of a level of grid `grid`; calibrated at open.
    fn grid_decode_cost(&self, grid: u8, level: u8) -> CostEstimate;
    /// The lateral (i, j) chunk extents of grid `grid`'s level-`level` volume
    /// (`surface`: of the surface pyramid, grid 0), so the engine can ask for chunk-aligned
    /// [`Crop`]s of planes and surfaces. `None` (the default): crops are not offered and
    /// every plane is read whole.
    fn lateral_chunk(&self, grid: u8, level: u8, surface: bool) -> Option<[usize; 2]> {
        let _ = (grid, level, surface);
        None
    }
    /// [`Self::read_grid_plane`] restricted to `crop` (the plane's in-plane lateral
    /// ranges; k is always whole). The result has the cropped extents. The default reads
    /// the whole plane and crops it; a chunked reader reads only the chunks it needs.
    fn read_grid_plane_crop(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
        crop: Crop,
    ) -> Result<TexFrame> {
        Ok(crop_frame(&self.read_grid_plane(grid, axis, index, frame, level)?, axis, crop))
    }
    /// [`Self::read_surface`] restricted to `crop`.
    fn read_surface_crop(&self, frame: usize, level: u8, crop: Crop) -> Result<TexFrame> {
        Ok(crop_frame(&self.read_surface(frame, level)?, Axis::Z, crop))
    }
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

/// `crop` of a whole plane frame (extent 1 along `axis`).
pub fn crop_frame(t: &TexFrame, axis: Axis, crop: Crop) -> TexFrame {
    let (lo, hi) = crop_box(axis, crop, t.dims);
    let [_, nj, nk] = t.dims;
    let dims: [usize; 3] = std::array::from_fn(|a| hi[a] - lo[a]);
    let mut idx = Vec::with_capacity(dims.iter().product());
    for i in lo[0]..hi[0] {
        for j in lo[1]..hi[1] {
            idx.extend(((i * nj + j) * nk + lo[2])..((i * nj + j) * nk + hi[2]));
        }
    }
    let buf = match &t.buf {
        TexBuf::Codes { data, companding } => {
            TexBuf::Codes { data: idx.iter().map(|&n| data[n]).collect(), companding: *companding }
        }
        TexBuf::F16(v) => TexBuf::F16(idx.iter().map(|&n| v[n]).collect()),
    };
    TexFrame { dims, buf }
}

/// A static (time-independent) field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StaticField {
    /// `peak/mag` (§23.5, §26.1), companded codes.
    PeakMag,
    /// Vs at level `L`, f16, decoded from the Vs codes (§31), which start at
    /// `volume_finest_level`.
    Vs,
    /// `/material/surface_vs_code` (§31.2), level-0 Vs on the free surface at full
    /// resolution, f16 `[ni, nj, 1]` whatever level is asked; grid 0 only.
    SurfaceVs,
}

/// Decode cost of one frame of a level (§16.2).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CostEstimate {
    /// Values per frame.
    pub values_per_frame: u64,
    /// Chunks per frame.
    pub chunks_per_frame: u64,
    /// Measured seconds per frame, once calibrated.
    pub seconds_per_frame: Option<f64>,
}

/// Everything about a store except its arrays (the Rust `api.StoreMeta`, §4.6).
///
/// §10.4's comment lists "grid, georef, frames, levels, stats, display, luts"; the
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
    /// Every pyramid level (§27.1), level 0 first, with its cumulative factors. The
    /// surface pyramid has the same levels with `nk = 1`.
    pub levels: Vec<LevelInfo>,
    /// §31: grid 0's finest level with a volume (`vol{L}/mag`, the peak and Vs exist for
    /// `L >= volume_finest_level`); the surface pyramid always starts at level 0.
    pub volume_finest_level: u8,
    /// Whether the top grid is curvilinear.
    pub curvilinear: bool,
    /// Estimated maximum frequency (Hz).
    pub f_max_hz: f64,
    /// Statistics attributes (`mag` measures).
    pub stats: std::collections::BTreeMap<String, f64>,
    /// `/display` attributes.
    pub display: svs_core::DisplayDefaults,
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
    /// window maximum, §30.2).
    pub time_aggregate: String,
    /// Every `/grids/{n}`, top first (DESIGN.md §32); at least one.
    pub grids: Vec<svs_core::GridInfo>,
}

/// The session's view of a store (built once by the engine), with the store fingerprint
/// (`ssi_header_sha256`, level-0 shape, h, nt; §12.5).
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
    // A multi-grid store is drawn in the stacked scene space (svs_core::stack): the
    // scene grid spans every grid's layers and the relief maps scene layers to depth.
    let (grid, topography) = if m.grids.len() > 1 {
        let top = store.topography();
        let t = svs_core::stack::stack_topography(&m.grids, top.as_deref())
            .map(std::sync::Arc::new)
            .ok();
        (svs_core::stack::scene_grid(&m.grids), t)
    } else {
        (m.grid, store.topography())
    };
    SceneInfo {
        store_path: m.path.clone(),
        fingerprint: StoreFingerprint {
            path: m.path.clone(),
            format_version: m.format_version,
            ssi_header_sha256: m.ssi_header_sha256.clone(),
            shape: m.grid.shape.map(|n| n as u32),
            h_m: m.grid.h_m[0],
            nt: m.frame_times_s.len() as u32,
        },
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

/// §31 Vs code of `vs` (m/s) between `lo` (code 0) and `hi` (code 255), as
/// `format.vs_encode`: 255 log steps, clamped.
pub fn vs_encode(vs: f64, lo: f64, hi: f64) -> u8 {
    let span = (hi.log10() - lo.log10()).max(1e-12);
    let x = (vs.log10() - lo.log10()) / span;
    let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
    (x * 255.0).round_ties_even() as u8
}

/// §31: the 256 Vs values (m/s) of the codes between `lo` and `hi`, as `format.vs_decode`
/// in f64, rounded to f32 then f16 (what the Python reader's float32 values cast to
/// float16 give), for decoding a Vs code dataset to the f16 the renderer takes.
pub fn vs_decode_lut(lo: f64, hi: f64) -> Vec<half::f16> {
    let (l, span) = (lo.log10(), hi.log10() - lo.log10());
    (0..256u32)
        .map(|q| half::f16::from_f32(10f64.powf(l + f64::from(q) / 255.0 * span) as f32))
        .collect()
}
