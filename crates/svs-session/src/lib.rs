//! The session model and the agent API's types.
//!
//! One authoritative [`ViewState`] per session; every change is a [`CommandBatch`] applied
//! by the pure [`reduce`]; residency is observed state ([`Status`]). The GUI and the HTTP
//! server both talk to the session host, `svs_engine::Engine`.
//!
//! JSON conventions: field names are the Rust names (snake_case); enums are externally
//! tagged in snake_case (`{"depth": {"k": 10}}`, unit variants as plain strings such as
//! `"wave"`), except [`Command`], which is internally tagged by `"op"`. State types refuse
//! unknown fields and fill missing ones from `Default`.

pub mod api;
pub mod command;
pub mod error;
mod geom;
pub mod patch;
mod reduce;
pub mod spec;
pub mod state;
pub mod status;

pub use api::*;
pub use command::{
    Applied, CameraPatch, Command, CommandBatch, Created, DisplayPatch, Effect, Note, Origin,
    SlicePosition, SliceSpec, StateField, ViewPreset, apply, reduce,
};
pub use error::{ApiError, ApiErrorBody, CommandError, ErrorCode};
pub use geom::{Snapped, frame_of_time};
pub use reduce::{FRAME_MARGIN, MAX_PITCH_DEG};
pub use state::{
    BlockState, CONTEXT_LABEL_CAP, CutSide, DEFAULT_LABEL_DENSITY, DEFAULT_RELIEF_SHADING,
    DisplayState, INITIAL_DEPTH_KM, LAYER_TABLE, LayerGroup, LayerRow, Layers, LayersPatch,
    LevelChoice, LodPolicy, MAX_SPEED, MIN_SPEED, Orientation, Slice, SliceLayer, Snapshot,
    TimeState, ViewState,
};
pub use status::{
    FrameStats, GpuInfo, LevelStatus, MemoryStatus, Pending, PlaneLevel, PlaybackStatus,
    PreloadStatus, SliceSource, SliceStatus, Status,
};
pub use svs_core::{Axis, Camera, DisplayKind, Projection, Scale, SceneInfo};
pub use svs_schema::LutName;
