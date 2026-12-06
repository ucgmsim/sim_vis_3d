//! The scene store (DESIGN.md §4): the store-format constants ([`schema`]), the HDF5
//! reader [`Hdf5Store`], and the plain scene model the reader produces:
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
pub use context::{Context, ContextLine, LineKind, Place, PlaceKind};
pub use geometry::{Axis, NodeGrid, PlanePose, Sw4Georef, pyramid_factors};
pub use lut::{Lut, Luts};
pub use rupture::{Isochrones, RuptureData, RuptureSegment};
pub use scene::{DisplayDefaults, LevelInfo, SceneInfo};
pub use schema::{DisplayKind, LutName};
pub use stack::{GridInfo, Part};
pub use texture::{TexBuf, TexFrame};
pub use topo::Topography;

pub mod codec;
mod h5;
mod raw;
pub use h5::{Hdf5Store, OpenTimings};
pub use raw::IoStats;

/// The one error of this crate: what the store lacks ([`StoreError::Absent`], which callers
/// tell apart), or anything else, with its context.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum StoreError {
    /// The store lacks what was asked (rupture, material, a level).
    #[error("absent: {0}")]
    Absent(String),
    /// Everything else: an invalid or unsupported store, a decode failure, a value out
    /// of range or domain.
    #[error("{0}")]
    Other(String),
}

impl StoreError {
    /// [`StoreError::Other`] with `msg`.
    pub fn other(msg: impl Into<String>) -> StoreError {
        StoreError::Other(msg.into())
    }
}

/// Result of store access.
pub type Result<T, E = StoreError> = std::result::Result<T, E>;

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

/// the 256 Vs values (m/s) of the codes between `lo` and `hi`, as `format.vs_decode`
/// in f64, rounded to f32 then f16 (what the Python reader's float32 values cast to
/// float16 give), for decoding a Vs code dataset to the f16 the renderer takes.
pub fn vs_decode_lut(lo: f64, hi: f64) -> Vec<half::f16> {
    let (l, span) = (lo.log10(), hi.log10() - lo.log10());
    (0..256u32)
        .map(|q| half::f16::from_f32(10f64.powf(l + f64::from(q) / 255.0 * span) as f32))
        .collect()
}
