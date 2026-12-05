//! Pure maths and plain data shared by every svs crate (DESIGN.md §10.3). wasm-safe: no
//! threads, no I/O, no C dependencies.
//!
//! - [`geometry`]: the §3 port of `geometry.py` (frames, node grids, plane images, indices)
//!   and oblique planes;
//! - [`colour`]: the §7 port of `colour.py` (display scalars, normalisers, LUT indices);
//! - [`camera`]: orbit camera, view/projection matrices and rays, in f64 (§15.7);
//! - [`rupture`]: the rupture products of a store, as plain arrays (§4.2, §6);
//! - [`scene`]: [`SceneInfo`], what the session and renderer know about the open store;
//! - [`companding`]: the 8-bit log companding of the stored wavefield (§23.2, §26.1);
//! - [`texture`]: [`TexBuf`] and [`TexFrame`], GPU-ready buffers (§24.1).
//!
//! Owner: WP-R1 (geometry, colour), shared with WP-R4 (camera maths and rupture slip
//! interpolation, still `todo!()` until WP-R4). Golden vectors from `testdata/golden/`
//! are the acceptance (§18.1; `tests/golden.rs`).

pub mod camera;
pub mod colour;
pub mod companding;
pub mod context;
mod fmath;
pub mod geometry;
pub mod rupture;
pub mod scene;
pub mod stack;
pub mod texture;
pub mod topo;

pub use camera::{Camera, Projection, Ray};
pub use colour::{Lut, Luts, Normaliser, Scale};
pub use companding::Companding;
pub use context::{Context, ContextLine, ContextSummary, LineKind, Place, PlaceKind};
pub use geometry::{
    Axis, NodeGrid, ObliquePlane, PlanePose, PlaneSpec, SliceKind, Sw4Georef, pyramid_factors,
};
pub use rupture::{Isochrones, RuptureData, RuptureSegment};
pub use scene::{
    DisplayDefaults, LevelInfo, MomentPair, RuptureSummary, SceneInfo, SegmentSummary,
    StoreFingerprint,
};
pub use stack::{GridInfo, Part};
pub use svs_schema::{DisplayKind, LutName, MomentCurve};
pub use texture::{TexBuf, TexFrame};
pub use topo::Topography;

/// Errors of the pure conversions (non-finite input, out-of-domain values).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CoreError {
    /// A position or value was NaN or infinite (§3: "non-finite input is an error").
    #[error("non-finite input: {0}")]
    NonFinite(&'static str),
    /// A value outside its domain (dip outside [0, 90], vmax <= 0, ...).
    #[error("{0}")]
    Domain(String),
    /// An index outside its range (Python's `IndexError`: a pixel, plane index or node
    /// outside the level grid). Added by WP-R1.
    #[error("out of range: {0}")]
    OutOfRange(String),
}
