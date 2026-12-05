//! Pure maths and plain data shared by every svs crate.
//!
//! - [`geometry`]: frames, node grids, plane poses and indices (§3);
//! - [`colour`]: display scalars, normalisers and LUT indices;
//! - [`camera`]: orbit camera, view/projection matrices and rays, in f64;
//! - [`rupture`]: the rupture products of a store, as plain arrays (§4.5);
//! - [`scene`]: [`SceneInfo`], what the session and renderer know about the open store;
//! - [`companding`]: the 8-bit log companding of the stored wavefield;
//! - [`texture`]: [`TexBuf`] and [`TexFrame`], GPU-ready buffers.

pub mod camera;
pub mod colour;
pub mod companding;
pub mod context;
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
pub use geometry::{Axis, NodeGrid, PlanePose, SliceKind, Sw4Georef, pyramid_factors};
pub use rupture::{Isochrones, RuptureData, RuptureSegment};
pub use scene::{
    DisplayDefaults, LevelInfo, MomentPair, RuptureSummary, SceneInfo, SegmentSummary,
    StoreFingerprint,
};
pub use stack::{GridInfo, Part};
pub use svs_schema::{DisplayKind, LutName};
pub use texture::{TexBuf, TexFrame};
pub use topo::Topography;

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
