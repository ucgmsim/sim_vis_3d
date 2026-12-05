//! The session model (DESIGN.md §12) and the agent API's types (§13).
//!
//! One authoritative [`ViewState`] per session; every change is a [`CommandBatch`] applied
//! by the pure [`reduce`]; residency is observed state ([`Status`]); changes are broadcast
//! as [`Event`]s. The GUI and the HTTP server both talk to the session host (svs-engine)
//! only through [`SessionHandle`].
//!
//! JSON conventions: field names are the Rust names (snake_case); enums are externally
//! tagged in snake_case (`{"depth": {"k": 10}}`, unit variants as plain strings such as
//! `"wave"`), except [`Command`], which is internally tagged by `"op"`. State types refuse
//! unknown fields and fill missing ones from `Default` (§12.5).
//!
//! Owner: WP-R3 (reducer, initial state, migrations). R0 froze the types; WP-R3 wrote the
//! reducer ([`reduce`], [`apply`]), [`ViewState::initial`], [`SavedView::capture`] and
//! [`saved::migrate`].

pub mod api;
pub mod command;
pub mod error;
pub mod event;
mod geom;
pub mod handle;
pub mod patch;
mod reduce;
pub mod saved;
pub mod schema;
pub mod state;
pub mod status;

pub use api::*;
pub use command::{
    Applied, CameraPatch, Command, CommandBatch, Created, DisplayPatch, Effect, LayersPatch, Note,
    Origin, PlotPatch, SlicePosition, SliceSpec, StateField, ViewPreset, apply, reduce,
};
pub use error::{ApiError, ApiErrorBody, CommandError, ErrorCode};
pub use event::{Event, ReadyEvent, StateEvent};
pub use handle::{BoxFuture, MomentRate, SessionHandle};
pub use reduce::{FRAME_MARGIN, MAX_PITCH_DEG};
pub use saved::{
    SVS_VIEW_VERSION, SavedPickPosition, SavedPositions, SavedSlicePosition, SavedView,
};
pub use state::{
    BlockState, CONTEXT_LABEL_CAP, CutAxis, CutSide, DEFAULT_LABEL_DENSITY, DEFAULT_RELIEF_SHADING,
    DisplayState, INITIAL_DEPTH_KM, Layers, LevelChoice, LodPolicy, MAX_SPEED, MIN_SPEED,
    Orientation, PICK_PALETTE, Pick, PickTarget, PlotState, Slice, SliceLayer, Snapshot, TimeState,
    ViewState,
};
pub use status::{
    FrameStats, GpuInfo, LevelStatus, MemoryStatus, Pending, PlaneLevel, PlaybackStatus,
    PreloadStatus, SliceSource, SliceStatus, Status,
};
pub use svs_core::{Camera, DisplayKind, Projection, Scale, SceneInfo, StoreFingerprint};
pub use svs_schema::{LutName, MomentCurve};

/// Maximum number of picks kept; adding a ninth drops the oldest (§12.1).
pub const MAX_PICKS: usize = 8;
