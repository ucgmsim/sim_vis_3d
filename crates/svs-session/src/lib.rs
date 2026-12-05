//! The session model (DESIGN.md §12) and the agent API's types (§13).
//!
//! One authoritative [`ViewState`] per session; every change is a [`CommandBatch`] applied
//! by the pure [`reduce`]; residency is observed state ([`Status`]). The GUI and the HTTP
//! server both talk to the session host (svs-engine) only through [`SessionHandle`].
//!
//! JSON conventions: field names are the Rust names (snake_case); enums are externally
//! tagged in snake_case (`{"depth": {"k": 10}}`, unit variants as plain strings such as
//! `"wave"`), except [`Command`], which is internally tagged by `"op"`. State types refuse
//! unknown fields and fill missing ones from `Default` (§12.5).

pub mod api;
pub mod command;
pub mod error;
mod geom;
pub mod handle;
pub mod patch;
mod reduce;
pub mod state;
pub mod status;

pub use api::*;
pub use command::{
    Applied, CameraPatch, Command, CommandBatch, Created, DisplayPatch, Effect, LayersPatch, Note,
    Origin, SlicePosition, SliceSpec, StateField, ViewPreset, apply, reduce,
};
pub use error::{ApiError, ApiErrorBody, CommandError, ErrorCode};
pub use handle::{BoxFuture, MomentRate, SessionHandle};
pub use reduce::{FRAME_MARGIN, MAX_PITCH_DEG};
pub use state::{
    BlockState, CONTEXT_LABEL_CAP, CutAxis, CutSide, DEFAULT_LABEL_DENSITY, DEFAULT_RELIEF_SHADING,
    DisplayState, INITIAL_DEPTH_KM, Layers, LevelChoice, LodPolicy, MAX_SPEED, MIN_SPEED,
    Orientation, Slice, SliceLayer, Snapshot, TimeState, ViewState,
};
pub use status::{
    FrameStats, GpuInfo, LevelStatus, MemoryStatus, Pending, PlaneLevel, PlaybackStatus,
    PreloadStatus, SliceSource, SliceStatus, Status,
};
pub use svs_core::{Camera, DisplayKind, Projection, Scale, SceneInfo, StoreFingerprint};
pub use svs_schema::LutName;
