//! Scene-store access (DESIGN.md §4, §10.4, revised by §23–§27): the [`SceneStore`]
//! trait, GPU-ready buffers ([`TexBuf`], [`TexFrame`], defined in svs-core and re-exported
//! here), the analytic [`SyntheticStore`] and, with the `hdf5` feature (default), the
//! native reader [`Hdf5Store`].
//!
//! Every path and attribute name comes from `svs_schema` (no `"/..."` literals here; a
//! test enforces it, §4.4). The trait and the synthetic store are wasm-safe; everything
//! touching libhdf5, zstd, mmap or rayon sits behind the `hdf5` feature.
//!
//! Owners: WP-R1 (`synthetic.rs`), WP-R2 (everything else), WP-R2b (`codec/*` after the
//! ablation).

use svs_core::colour::Luts;
use svs_core::{
    Axis, LevelInfo, MomentPair, NodeGrid, PlaneSpec, RuptureData, RuptureSummary, SceneInfo,
    SegmentSummary, StoreFingerprint, Sw4Georef,
};

pub use svs_core::companding::Companding;
pub use svs_core::context::{Context, ContextError};
pub use svs_core::texture::{TexBuf, TexFrame};

pub mod synthetic;
pub use synthetic::SyntheticStore;

#[cfg(feature = "hdf5")]
pub mod codec;
#[cfg(feature = "hdf5")]
mod h5;
#[cfg(feature = "hdf5")]
mod raw;
#[cfg(feature = "hdf5")]
pub use h5::{Hdf5Store, OpenTimings};
#[cfg(feature = "hdf5")]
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
    /// WP-CTX2: a malformed `/context` group (offsets, UTF-8 names, lengths).
    #[error("invalid context: {0}")]
    Context(#[from] svs_core::context::ContextError),
}

/// Result of store access.
pub type Result<T, E = StoreError> = std::result::Result<T, E>;

/// Read access to a scene store (§10.4 as revised by §24, §26, §27). Implementations:
/// [`SyntheticStore`], [`Hdf5Store`]; tests may add fakes.
///
/// R9: one wavefield field, `mag` (§26.1), served as companded codes ([`TexBuf::Codes`]);
/// levels are the §27.1 pyramid (level `L` of `meta().levels`). No time series (§26.2).
pub trait SceneStore: Send + Sync {
    /// Grid, georef, frames, levels, stats, display, LUTs.
    fn meta(&self) -> &StoreMeta;
    /// (ni_L, nj_L, nk_L).
    fn level_shape(&self, level: u8) -> [usize; 3];
    /// Whole volume frame of one level (`/vol{L}/mag`), `[i][j][k]` order.
    fn read_frame(&self, level: u8, frame: usize) -> Result<TexFrame>;
    /// One axis plane of a level (slab of thickness 1; `index` is a level-`level` index),
    /// in the `[i][j][k]` layout with the fixed axis of extent 1 (depth slice
    /// `[ni_L, nj_L, 1]`, E–W `[1, nj_L, nk_L]`, N–S `[ni_L, 1, nk_L]`).
    fn read_plane(&self, axis: Axis, index: usize, frame: usize, level: u8) -> Result<TexFrame>;
    /// The free surface of one frame at a level of the surface pyramid
    /// (`/surface{L}/mag`), `[ni_L, nj_L, 1]`.
    fn read_surface(&self, frame: usize, level: u8) -> Result<TexFrame>;
    /// A static volume at a level: peak mag (codes), Vs (f16), the topography mask.
    fn read_static(&self, what: StaticField, level: u8) -> Result<TexFrame>;
    /// Rupture products, loaded eagerly at open.
    fn rupture(&self) -> Option<&RuptureData>;
    /// Values and chunks per frame of a level; calibrated at open.
    fn decode_cost(&self, level: u8) -> CostEstimate;
    /// WP-TOPO: the relief of a curvilinear store (elevation pyramid, layer depth and
    /// weight), built at open; `None` (the default) for flat stores.
    fn topography(&self) -> Option<std::sync::Arc<svs_core::Topography>> {
        None
    }
    /// WP-CTX2: the geographic context (`/context`), read at open; `None` (the default)
    /// without one.
    fn context(&self) -> Option<std::sync::Arc<svs_core::Context>> {
        None
    }
    /// WP-MG2: (ni_L, nj_L, nk_L) of grid `grid`'s `/grids/{n}/vol{L}/mag` (grid 0 is
    /// [`Self::level_shape`]); level 0 of a slab has `level0_nk` layers.
    fn grid_level_shape(&self, grid: u8, level: u8) -> [usize; 3] {
        if grid == 0 { self.level_shape(level) } else { [0; 3] }
    }
    /// WP-MG2: [`Self::read_frame`] of grid `grid` (`Absent` for a grid the store lacks).
    fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> Result<TexFrame> {
        if grid == 0 {
            self.read_frame(level, frame)
        } else {
            Err(StoreError::Absent(format!("grid {grid} (single-grid store)")))
        }
    }
    /// WP-MG2: [`Self::read_plane`] of grid `grid`, `index` a level-`level` index of that
    /// grid. Level 0 outside a slab (a depth plane at k >= `level0_nk`) is `Absent`, never
    /// a coarser level.
    fn read_grid_plane(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
    ) -> Result<TexFrame> {
        if grid == 0 {
            self.read_plane(axis, index, frame, level)
        } else {
            Err(StoreError::Absent(format!("grid {grid} (single-grid store)")))
        }
    }
    /// WP-MG2: [`Self::read_static`] of grid `grid`.
    fn read_grid_static(&self, grid: u8, what: StaticField, level: u8) -> Result<TexFrame> {
        if grid == 0 {
            self.read_static(what, level)
        } else {
            Err(StoreError::Absent(format!("grid {grid} (single-grid store)")))
        }
    }
    /// WP-MG2: [`Self::decode_cost`] of grid `grid`.
    fn grid_decode_cost(&self, grid: u8, level: u8) -> CostEstimate {
        if grid == 0 { self.decode_cost(level) } else { CostEstimate::default() }
    }
    /// WP-L2: the lateral (i, j) chunk extents of grid `grid`'s level-`level` volume
    /// (`surface`: of the surface pyramid, grid 0), so the engine can ask for chunk-aligned
    /// [`Crop`]s of planes and surfaces. `None` (the default): crops are not offered and
    /// every plane is read whole.
    fn lateral_chunk(&self, grid: u8, level: u8, surface: bool) -> Option<[usize; 2]> {
        let _ = (grid, level, surface);
        None
    }
    /// WP-L2: [`Self::read_grid_plane`] restricted to `crop` (the plane's in-plane lateral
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
    /// WP-L2: [`Self::read_surface`] restricted to `crop`.
    fn read_surface_crop(&self, frame: usize, level: u8, crop: Crop) -> Result<TexFrame> {
        Ok(crop_frame(&self.read_surface(frame, level)?, Axis::Z, crop))
    }
}

/// WP-L2: a lateral sub-rectangle of a plane or surface at its level: `[[i_lo, i_hi],
/// [j_lo, j_hi]]` (half-open level indices; the range along a vertical plane's normal is
/// ignored, k is always whole).
pub type Crop = [[u32; 2]; 2];

/// WP-L2: the `[lo, hi)` box of `crop` on a plane normal to `axis` of a level with extents
/// `shape` (the normal's range is the plane itself, k whole), clamped to `shape`.
pub fn crop_box(axis: Axis, crop: Crop, shape: [usize; 3]) -> ([usize; 3], [usize; 3]) {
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

/// WP-L2: `crop` of a whole plane frame (extent 1 along `axis`).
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
    /// `/peak/mag` (§23.5, §26.1), companded codes.
    PeakMag,
    /// `/material/vs` (L0) or its level `L`, f16 (decoded from the Vs codes of a §31
    /// store, which start at `volume_finest_level`).
    Vs,
    /// `/topography/above_surface` (curvilinear stores only).
    Mask,
    /// WP-L1: `/material/surface_vs_code` (§31.2), level-0 Vs on the free surface at full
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
/// R0: §10.4's comment lists "grid, georef, frames, levels, stats, display, luts"; the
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
    /// §31: the finest level with a volume (`/vol{L}/mag`, the peak and Vs exist for
    /// `L >= volume_finest_level`); the surface pyramid always starts at level 0. Root
    /// attribute `volume_finest_level`, 0 when absent.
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
    /// `/material/vs` [p1, p99] (m/s), if material is present.
    pub vs_range_m_s: Option<[f64; 2]>,
    /// `/material/vp` max (m/s), if material is present.
    pub vp_max_m_s: Option<f64>,
    /// Root `layout` attribute, raw JSON (preset, `time_stride`, `time_aggregate`, ...), if
    /// present. R7: added so the API can say whether a store is an envelope (§30.2).
    pub layout_json: Option<String>,
    /// Root `time_stride`: source frames per stored frame (1 when absent).
    pub time_stride: u32,
    /// Root `time_aggregate`: `"none"` (instantaneous frames) or `"max"` (each frame the
    /// window maximum, the `small` preset's envelope, §30.2); `"none"` when absent.
    pub time_aggregate: String,
    /// WP-MG2: the grids, top first (DESIGN.md §32): one for a format-2 store (with its
    /// slab's `level0_nk`), every `/grids/{n}` of a format-3 store. Empty means one grid
    /// described by `grid`, `levels` and `volume_finest_level` without a slab.
    pub grids: Vec<svs_core::GridInfo>,
}

/// A plane image in `geometry.py`'s (row, col) layout, physical `mag` values decoded from
/// the stored codes (§10.4, §13.6; code precision, §24.5).
///
/// R0: §10.4 names `Image3` without fields. R9: one field, so `Image1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Image1 {
    /// Rows.
    pub rows: usize,
    /// Columns.
    pub cols: usize,
    /// (rows, cols) C order, `mag` (m/s); NaN outside an oblique plane's box.
    pub data: Vec<f32>,
    /// World km of pixel (0, 0)'s centre.
    pub origin_km: [f64; 3],
    /// One column step (km vector).
    pub axis_x_km: [f64; 3],
    /// One row step (km vector).
    pub axis_y_km: [f64; 3],
    /// Pixel size (km) along columns and rows.
    pub cell_km: [f64; 2],
    /// Level sampled.
    pub level: u8,
}

/// Plane image in `geometry.py`'s (row, col) layout, decoded `mag`; used by the API
/// (§13.6). Oblique planes are resampled on a grid of spacing h_L, trilinear on the level.
///
/// A `level` below the store's `volume_finest_level` (§31) samples that level instead
/// (`Image1::level` says which). An axis plane's `index` is a level-0 index; it maps to
/// the level-`level` node nearest to it (node n of a level with factor f sits at level-0 index f·n + (f − 1)/2, §27.1).
///
/// R2: an oblique plane's image spans the bounding box, in the plane's (strike, up-dip)
/// coordinates, of the level's eight corner nodes projected onto the plane, with pixels of
/// the level's smallest spacing (at most 4096 per side); pixels whose point lies outside
/// the node box are NaN.
pub fn plane_image(
    store: &dyn SceneStore,
    slice: &PlaneSpec,
    frame: usize,
    level: u8,
) -> Result<Image1> {
    // §31: no volume below the finest stored level; sample that level instead.
    let level = level.max(store.meta().volume_finest_level);
    let info = store.meta().levels.get(usize::from(level)).copied().ok_or_else(|| {
        StoreError::OutOfRange(format!("level {level} (levels = {})", store.meta().levels.len()))
    })?;
    // The level's grid with the stored extents (nkv_0 < nk_0 in a `small` store).
    let mut grid = store.meta().grid.level_grid(info.factors);
    grid.shape = store.level_shape(level);
    match *slice {
        PlaneSpec::Axis { axis, index } => {
            let a = axis.index();
            let n0 = store.meta().grid.shape[a];
            if index as usize >= n0 {
                return Err(StoreError::OutOfRange(format!("{axis:?} index {index} (n = {n0})")));
            }
            let f = f64::from(info.factors[a]);
            let u = (f64::from(index) - (f - 1.0) / 2.0) / f;
            let li = (u + 0.5).floor().clamp(0.0, (grid.shape[a] - 1) as f64) as usize;
            let plane = store.read_plane(axis, li, frame, level)?;
            let (rows, cols) = grid.plane_shape(axis);
            let mut data = Vec::with_capacity(rows * cols);
            for row in 0..rows {
                for col in 0..cols {
                    let mut node = grid
                        .pixel_to_node(axis, li, row, col)
                        .map_err(|e| StoreError::OutOfRange(e.to_string()))?;
                    node[a] = 0;
                    data.push(plane.value_at(node));
                }
            }
            let pose = grid.plane_pose(axis, li);
            Ok(Image1 {
                rows,
                cols,
                data,
                origin_km: pose.origin_km.to_array(),
                axis_x_km: (pose.axis_x * pose.cell_km[0]).to_array(),
                axis_y_km: (pose.axis_y * pose.cell_km[1]).to_array(),
                cell_km: pose.cell_km,
                level,
            })
        }
        PlaneSpec::Oblique(p) => {
            p.validate().map_err(|e| StoreError::OutOfRange(e.to_string()))?;
            let volume = store.read_frame(level, frame)?;
            let [s, u, _] = p.axes().map(|v| v.to_array());
            let o = p.point_km;
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let [ni, nj, nk] = grid.shape;
            let (mut s0, mut s1, mut u0, mut u1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for i in [0, ni - 1] {
                for j in [0, nj - 1] {
                    for k in [0, nk - 1] {
                        let w = grid.node_world_km([i, j, k]).to_array();
                        let d = [w[0] - o[0], w[1] - o[1], w[2] - o[2]];
                        let (ps, pu) = (dot(d, s), dot(d, u));
                        (s0, s1, u0, u1) = (s0.min(ps), s1.max(ps), u0.min(pu), u1.max(pu));
                    }
                }
            }
            let h_km = grid.h_m.iter().copied().fold(f64::MAX, f64::min) / 1000.0;
            const MAX_SIDE: usize = 4096;
            let cols = (((s1 - s0) / h_km).floor() as usize + 1).min(MAX_SIDE);
            let rows = (((u1 - u0) / h_km).floor() as usize + 1).min(MAX_SIDE);
            let origin = [0, 1, 2].map(|c| o[c] + s0 * s[c] + u0 * u[c]);
            let mut data = Vec::with_capacity(rows * cols);
            for row in 0..rows {
                for col in 0..cols {
                    let w = [0, 1, 2]
                        .map(|c| origin[c] + col as f64 * h_km * s[c] + row as f64 * h_km * u[c]);
                    data.push(trilinear(&volume, &grid, w));
                }
            }
            Ok(Image1 {
                rows,
                cols,
                data,
                origin_km: origin,
                axis_x_km: s.map(|c| c * h_km),
                axis_y_km: u.map(|c| c * h_km),
                cell_km: [h_km, h_km],
                level,
            })
        }
    }
}

/// Trilinear sample of a level volume at a world position; NaN outside the node box.
fn trilinear(volume: &TexFrame, grid: &NodeGrid, world_km: [f64; 3]) -> f32 {
    let f = [Axis::X, Axis::Y, Axis::Z].map(|a| grid.fractional_index(a, world_km));
    let mut base = [0usize; 3];
    let mut t = [0.0f64; 3];
    for a in 0..3 {
        let n = grid.shape[a];
        if !(f[a] >= 0.0 && f[a] <= (n - 1) as f64) {
            return f32::NAN;
        }
        base[a] = (f[a].floor() as usize).min(n.saturating_sub(2));
        t[a] = f[a] - base[a] as f64;
    }
    let mut acc = 0.0f64;
    for corner in 0..8usize {
        let mut w = 1.0;
        let mut node = base;
        for a in 0..3 {
            let up = corner >> a & 1 == 1;
            if up {
                node[a] = (node[a] + 1).min(grid.shape[a] - 1);
            }
            w *= if up { t[a] } else { 1.0 - t[a] };
        }
        if w != 0.0 {
            acc += w * f64::from(volume.value_at(node));
        }
    }
    acc as f32
}

/// The session's view of a store (built once by the engine), with the store fingerprint
/// (`ssi_header_sha256`, level-0 shape, h, nt; §12.5).
///
/// R0: the design does not say who builds `SceneInfo`; it is built here because this
/// crate knows both `StoreMeta` and the rupture data. R2: identical to the engine's
/// interim `svs_engine::scene::scene_info`, which can now call this.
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
        let hypo =
            r.segments.iter().find(|s| s.name == r.hypocentre_segment).unwrap_or(&r.segments[0]);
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
            hypocentre_strike_dip_deg: strike_dip(&hypo.quad_vertices_km),
        }
    });
    // WP-MG2: a multi-grid store is drawn in the stacked scene space (svs_core::stack): the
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

/// Strike (clockwise from world +Y) and dip of a segment from its first cell: corner 0 →
/// 1 runs along strike, 0 → 3 down dip.
fn strike_dip(v: &[[f32; 3]]) -> [f64; 2] {
    if v.len() < 4 {
        return [0.0, 0.0];
    }
    let p = |n: usize| v[n].map(f64::from);
    let (a, b, d) = (p(0), p(1), p(3));
    let s = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let strike = s[0].atan2(s[1]).to_degrees().rem_euclid(360.0);
    let n = [s[1] * e[2] - s[2] * e[1], s[2] * e[0] - s[0] * e[2], s[0] * e[1] - s[1] * e[0]];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let dip = if len > 0.0 { (n[2] / len).abs().clamp(0.0, 1.0).acos().to_degrees() } else { 0.0 };
    [strike, dip]
}
