//! Commands, batches and the pure reducer (DESIGN.md §12.2).
//!
//! JSON: `{"op": "move_slice", "id": 2, "to": {"position_km": 18.0}}` (§13.2). Unknown ops
//! and unknown fields are refused (`400 bad_request`, §13.3).

use crate::error::{CommandError, ErrorCode};
use crate::state::{CutAxis, CutSide, LodPolicy, SliceLayer, Snapshot, ViewState};
use serde::{Deserialize, Serialize};
use svs_core::DisplayKind;
use svs_core::{Projection, Scale, SceneInfo};

/// One change to the session. Applied only through [`reduce`] (§12.2).
//
// `remote = "Self"` makes the derives inherent functions, wrapped by the trait impls
// below: serde's internally tagged enums ignore unknown keys beside a *unit* variant's
// tag (`{"op": "play", "x": 1}` parsed as `play`), and §13.3 wants every unknown field
// refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    /// Go to the frame nearest `time_s` (floor(u + 0.5) on the frame index).
    SetTime {
        /// SW4 time (s).
        time_s: f64,
    },
    /// Go to a frame.
    SetFrame {
        /// Frame index; ≥ nt is `422 invalid`.
        frame: u32,
    },
    /// Step frames (clamped, or wrapped when looping).
    StepFrames {
        /// Frames to move; negative = backwards.
        delta: i32,
    },
    /// Start playback.
    Play,
    /// Stop playback.
    Pause,
    /// Toggle playback.
    TogglePlay,
    /// Set the playback speed (simulated s per wall s, 0.05..=8).
    SetSpeed {
        /// Speed.
        speed: f64,
    },
    /// Set looping.
    SetLooping {
        /// Whether playback wraps.
        looping: bool,
    },
    /// Set the playback direction (the GUI time bar's direction control, §17.1).
    SetDirection {
        /// +1 forward, −1 backward; anything else is `422 invalid`.
        direction: i8,
    },
    /// Add a slice; its id is reported in [`Applied::created`].
    AddSlice {
        /// Where.
        spec: SliceSpec,
        /// Optional label.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// Move a slice along its normal.
    MoveSlice {
        /// Slice id.
        id: u32,
        /// New position.
        to: SlicePosition,
    },
    /// Remove a slice.
    RemoveSlice {
        /// Slice id.
        id: u32,
    },
    /// Show or hide a slice.
    SetSliceVisible {
        /// Slice id.
        id: u32,
        /// Visibility.
        visible: bool,
    },
    /// Change what a slice shows.
    SetSliceLayer {
        /// Slice id.
        id: u32,
        /// Layer.
        layer: SliceLayer,
    },
    /// Change layer visibility; only the given fields change.
    SetLayers {
        /// The changes.
        layers: LayersPatch,
    },
    /// Change the display; only the given fields change (`null` resets one to its default).
    SetDisplay {
        /// The changes.
        display: DisplayPatch,
    },
    /// Back to the store's display defaults.
    ResetDisplay,
    /// Change the camera; only the given fields change.
    SetCamera {
        /// The changes.
        camera: CameraPatch,
    },
    /// Back to the initial camera.
    ResetCamera,
    /// Frame the whole domain from the current direction.
    FrameAll,
    /// A named view, framed on the whole domain: `map` (orthographic, straight
    /// down, map north up), `default` (the initial camera), `x` / `y` (horizontal, looking
    /// along world +X / +Y) or `z` (straight down, world +Y up). The GUI keys `m`, `1`–`3`
    /// send the same command.
    SetView {
        /// The view.
        view: ViewPreset,
    },
    /// Replace the level-of-detail policy.
    SetLod {
        /// The policy.
        lod: LodPolicy,
    },
    /// Move one block face inwards or back (§27.8). `to` as for axis slices: a user
    /// position (km; depth for `depth`, world Y for `east_west`, world X for
    /// `north_south`), a delta, a level-0 index or a delta in nodes. Clamps to the grid and
    /// so that `lo ≤ hi`, with a note.
    SetCut {
        /// Which face family.
        axis: CutAxis,
        /// Which end.
        side: CutSide,
        /// Where to.
        to: SlicePosition,
    },
    /// Restore the uncut block.
    ResetCuts,
    /// Replace the whole state (validated against the scene; indices clamp, §12.5).
    LoadView {
        /// The state (boxed: clippy `large_enum_variant`).
        view: Box<ViewState>,
    },
    /// Playback driver only: next frame in the playback direction.
    Advance,
}

/// The named views of [`Command::SetView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewPreset {
    /// Orthographic, straight down, map north up, east right.
    Map,
    /// The initial camera (as `reset_camera`).
    Default,
    /// Horizontal, looking along world +X (from the west of the grid).
    X,
    /// Horizontal, looking along world +Y.
    Y,
    /// Straight down, world +Y up (perspective).
    Z,
}

/// Ops whose variant has no fields: their JSON object may hold only `"op"`.
/// (`tests/examples.rs` checks this list against the variants.)
pub const UNIT_OPS: [&str; 8] = [
    "reset_cuts",
    "play",
    "pause",
    "toggle_play",
    "reset_display",
    "reset_camera",
    "frame_all",
    "advance",
];

impl Serialize for Command {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Command::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for Command {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let v = serde_json::Value::deserialize(deserializer)?;
        if let Some(obj) = v.as_object()
            && let Some(op) = obj.get("op").and_then(serde_json::Value::as_str)
            && UNIT_OPS.contains(&op)
            && let Some(extra) = obj.keys().find(|k| k.as_str() != "op")
        {
            return Err(D::Error::custom(format!("unknown field `{extra}` for op `{op}`")));
        }
        Command::deserialize(v).map_err(D::Error::custom)
    }
}

impl Command {
    /// The `op` name, as in JSON.
    pub fn op_name(&self) -> &'static str {
        match self {
            Command::SetTime { .. } => "set_time",
            Command::SetFrame { .. } => "set_frame",
            Command::StepFrames { .. } => "step_frames",
            Command::Play => "play",
            Command::Pause => "pause",
            Command::TogglePlay => "toggle_play",
            Command::SetSpeed { .. } => "set_speed",
            Command::SetLooping { .. } => "set_looping",
            Command::SetDirection { .. } => "set_direction",
            Command::AddSlice { .. } => "add_slice",
            Command::MoveSlice { .. } => "move_slice",
            Command::RemoveSlice { .. } => "remove_slice",
            Command::SetSliceVisible { .. } => "set_slice_visible",
            Command::SetSliceLayer { .. } => "set_slice_layer",
            Command::SetLayers { .. } => "set_layers",
            Command::SetDisplay { .. } => "set_display",
            Command::ResetDisplay => "reset_display",
            Command::SetCamera { .. } => "set_camera",
            Command::ResetCamera => "reset_camera",
            Command::FrameAll => "frame_all",
            Command::SetView { .. } => "set_view",
            Command::SetLod { .. } => "set_lod",
            Command::SetCut { .. } => "set_cut",
            Command::ResetCuts => "reset_cuts",
            Command::LoadView { .. } => "load_view",
            Command::Advance => "advance",
        }
    }
}

/// Where to add a slice, in user positions (§13.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SliceSpec {
    /// Depth slice at a depth (km, positive down from z = 0).
    Depth {
        /// Depth, km.
        depth_km: f64,
    },
    /// East–west section at a grid-north offset (world Y, km).
    EastWest {
        /// World Y, km.
        north_km: f64,
    },
    /// North–south section at a grid-east offset (world X, km).
    NorthSouth {
        /// World X, km.
        east_km: f64,
    },
}

/// A slice move (§12.2). `PositionKm` is depth for a depth slice, world Y for E–W, world
/// X for N–S.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlicePosition {
    /// Absolute user position, km.
    PositionKm(f64),
    /// Relative move, km.
    DeltaKm(f64),
    /// Absolute level-0 node index.
    Index(u32),
    /// Relative move in nodes.
    DeltaNodes(i32),
}

/// Partial [`crate::Layers`]: only present fields change.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
#[allow(missing_docs)]
pub struct LayersPatch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rupture: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hypocentre: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isochrones: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain_box: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compass: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colour_bar: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub labels: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub towns: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stations: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lakes: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coast: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rivers: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roads: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub basins: Option<bool>,
    /// Grid depth-range outlines.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_outlines: Option<bool>,
}

/// Partial [`crate::DisplayState`]. A missing key leaves a field alone; for the fields that
/// are `Option` in the state, `null` resets to the default (see [`crate::patch`]).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DisplayPatch {
    /// Display kind.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<DisplayKind>,
    /// Scale; `null` = the kind's default.
    #[serde(skip_serializing_if = "Option::is_none", with = "crate::patch::double_option")]
    pub scale: Option<Option<Scale>>,
    /// vmax; `null` = store default; ≤ 0 is `422 invalid`.
    #[serde(skip_serializing_if = "Option::is_none", with = "crate::patch::double_option")]
    pub vmax: Option<Option<f64>>,
    /// Decades; `null` = 2.
    #[serde(skip_serializing_if = "Option::is_none", with = "crate::patch::double_option")]
    pub decades: Option<Option<f64>>,
    /// Surface own range.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface_own_range: Option<bool>,
    /// Vs range (m/s); `null` = store default.
    #[serde(skip_serializing_if = "Option::is_none", with = "crate::patch::double_option")]
    pub vs_range_m_s: Option<Option<[f64; 2]>>,
    /// Slip range top (m); `null` = store default.
    #[serde(skip_serializing_if = "Option::is_none", with = "crate::patch::double_option")]
    pub slip_max_m: Option<Option<f64>>,
    /// What the block's faces show.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_layer: Option<SliceLayer>,
    /// Hill-shading strength, 0..=1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relief_shading: Option<f32>,
    /// Context label density, 0..=2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_density: Option<f32>,
}

/// Partial [`svs_core::Camera`]: only present fields change. Also the screenshot
/// request's camera override (§13.5), merged onto the session camera.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
#[allow(missing_docs)]
pub struct CameraPatch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_km: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yaw_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pitch_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_km: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projection: Option<Projection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertical_exaggeration: Option<f64>,
}

/// A list of commands applied atomically (all or nothing), with optimistic concurrency.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandBatch {
    /// The commands, in order.
    pub commands: Vec<Command>,
    /// Apply only if the session is at this revision, else `409 conflict`.
    #[serde(default)]
    pub if_revision: Option<u64>,
}

/// Who submitted a batch. JSON `"gui"`, `{"api": {"client": "claude"}}`, `"playback"`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// The window.
    #[default]
    Gui,
    /// An HTTP client.
    Api {
        /// Client name, from the optional `X-Svs-Client` request header; `"api"` when
        /// the header is absent.
        client: String,
    },
    /// The residency thread's playback driver.
    Playback,
}

/// A top-level part of [`ViewState`], for [`Applied::changed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum StateField {
    Time,
    Slices,
    Layers,
    Display,
    Camera,
    Lod,
    Block,
}

/// A note about an accepted batch: a clamp, a snap, a `LoadView` adjustment (§12.2, §12.5).
/// It names the command it came from by its index in the batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
    /// Index of the command in its batch.
    pub command: usize,
    /// Human-readable text, e.g. "slice 2: 99.0 km clamped to 40.0 km".
    pub message: String,
}

/// Something the reducer reports besides the new state.
///
/// The host turns effects into [`Applied`]; residency reacts to the new snapshot, not to effects.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    /// A slice was added with this id.
    SliceCreated(u32),
    /// A clamp, snap or adjustment.
    Note(Note),
    /// A part of the state changed.
    Changed(StateField),
}

/// Ids created by a batch (`created` of `POST /commands`, §13.2).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Created {
    /// New slice ids, in command order.
    pub slices: Vec<u32>,
}

/// The outcome of an accepted batch, returned by [`crate::SessionHandle::submit`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Applied {
    /// The new revision.
    pub revision: u64,
    /// Created ids.
    pub created: Created,
    /// Clamps and adjustments.
    pub notes: Vec<Note>,
    /// The ops of the batch, in order.
    pub ops: Vec<String>,
    /// Parts of the state that changed (sorted, unique).
    pub changed: Vec<StateField>,
}

/// Applies a batch to a state: pure (no clock, I/O or GPU), all-or-nothing (§12.2).
///
/// Out-of-range positions clamp and are reported as notes; unknown ids and invalid values
/// are errors. `if_revision` is checked by the host, which knows the revision (or by
/// [`apply`], which takes the snapshot). `TimeState::time_s` of the result equals
/// `scene.frame_times_s[frame]`.
///
/// Effects, in order: per command, `SliceCreated`/`Note` as they happen;
/// then one `Changed` per top-level part of the state that differs (sorted).
pub fn reduce(
    scene: &SceneInfo,
    state: &ViewState,
    batch: &CommandBatch,
) -> Result<(ViewState, Vec<Effect>), CommandError> {
    crate::reduce::reduce(scene, state, batch)
}

/// [`reduce`] plus the revision rules of §12.2, on a snapshot: checks `if_revision`
/// (`409 conflict`, detail `{"revision": current}`), and on success returns the next
/// snapshot (revision + 1, `last_origin = origin`) and the [`Applied`] report. What
/// `SessionHandle::submit` does under its lock, minus publishing.
///
/// An empty batch is accepted and still makes a new revision (every accepted batch
/// does, §12.2), so an agent can use `{"commands": []}` with `wait=ready` as a barrier.
pub fn apply(
    scene: &SceneInfo,
    snapshot: &Snapshot,
    origin: Origin,
    batch: &CommandBatch,
) -> Result<(Snapshot, Applied), CommandError> {
    if let Some(want) = batch.if_revision
        && want != snapshot.revision
    {
        let mut e = CommandError::new(
            ErrorCode::Conflict,
            None,
            format!("if_revision {want} but the session is at revision {}", snapshot.revision),
        );
        e.detail = Some(serde_json::json!({"revision": snapshot.revision}));
        return Err(e);
    }
    let (state, effects) = reduce(scene, &snapshot.state, batch)?;
    let revision = snapshot.revision + 1;
    let applied = Applied::from_effects(revision, &batch.commands, effects);
    Ok((Snapshot { revision, state, last_origin: origin }, applied))
}

impl Applied {
    /// The report of an accepted batch at `revision`, from the reducer's effects.
    pub(crate) fn from_effects(
        revision: u64,
        commands: &[Command],
        effects: Vec<Effect>,
    ) -> Applied {
        let mut a = Applied {
            revision,
            ops: commands.iter().map(|c| c.op_name().to_string()).collect(),
            ..Applied::default()
        };
        for e in effects {
            match e {
                Effect::SliceCreated(id) => a.created.slices.push(id),
                Effect::Note(n) => a.notes.push(n),
                Effect::Changed(f) => a.changed.push(f),
            }
        }
        a.changed.sort();
        a.changed.dedup();
        a
    }
}
