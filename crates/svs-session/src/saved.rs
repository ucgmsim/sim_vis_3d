//! Saved views (DESIGN.md §12.5): how an agent hands a view to the human and back.

use crate::state::ViewState;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use svs_core::{SceneInfo, StoreFingerprint};

/// Current version of the serialised `ViewState`; bumped on any incompatible change to the
/// §12 types, with a migration in [`migrate`].
pub const SVS_VIEW_VERSION: u32 = 1;

/// A saved view. The body of `GET /state` (plus `revision` and `status`, ignored on input),
/// of `POST /state`, of `--state VIEW.json` and of File → Save view.
///
/// Unknown top-level keys are ignored (so a `GET /state` body loads verbatim); unknown keys
/// inside `state` are refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SavedView {
    /// Always [`SVS_VIEW_VERSION`] when written.
    pub svs_view_version: u32,
    /// The store the view was saved on.
    pub store: StoreFingerprint,
    /// The state.
    pub state: ViewState,
    /// Positions to re-derive indices on another store.
    ///
    /// R0: `#[serde(default)]`: §13.2's `GET /state` example omits it, so a body without
    /// it loads (as a same-store view).
    #[serde(default)]
    pub positions: SavedPositions,
}

/// User positions recorded with a view (§12.5): per slice `position_km`, per pick
/// `node_km`, and `time_s`.
///
/// R0: the design gives only that comment; the shape is lists keyed by id. Oblique slices
/// have no entry (their `point_km` is already a position).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct SavedPositions {
    /// Time of the saved frame (s).
    pub time_s: f64,
    /// Axis slices' user positions.
    pub slices: Vec<SavedSlicePosition>,
    /// Picks' node positions.
    pub picks: Vec<SavedPickPosition>,
}

/// An axis slice's user position (§13.1 meanings).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SavedSlicePosition {
    /// Slice id.
    pub id: u32,
    /// Depth (depth slice), world Y (E–W) or world X (N–S), km.
    pub position_km: f64,
}

/// A pick's node position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SavedPickPosition {
    /// Pick id.
    pub id: u32,
    /// Node position, world km.
    pub node_km: [f64; 3],
}

impl SavedView {
    /// The view of `state` on the open store: its fingerprint, the state, and the user
    /// positions §12.5 needs to re-derive indices on another store (axis slices'
    /// `position_km`, picks' `node_km`, the frame's `time_s`).
    pub fn capture(scene: &SceneInfo, state: &ViewState) -> SavedView {
        use crate::geom::{self, AxisKind};
        let mut state = state.clone();
        state.time.time_s = geom::frame_time(scene, state.time.frame);
        let slices = state
            .slices
            .iter()
            .filter_map(|s| {
                AxisKind::of(&s.orientation).map(|(kind, index)| SavedSlicePosition {
                    id: s.id,
                    position_km: geom::user_position_km(scene, kind, index),
                })
            })
            .collect();
        let picks = state
            .picks
            .iter()
            .map(|p| SavedPickPosition { id: p.id, node_km: p.node_km })
            .collect();
        SavedView {
            svs_view_version: SVS_VIEW_VERSION,
            store: scene.fingerprint.clone(),
            positions: SavedPositions { time_s: state.time.time_s, slices, picks },
            state,
        }
    }
}

/// Parses a saved view of any supported version, migrating older ones (§12.5).
///
/// R3: a missing or non-integer `svs_view_version`, malformed JSON and unknown fields
/// inside `state` are `400 bad_request` (§13.3: "unknown op or field"); a version this
/// build does not read is `422 invalid` (§12.5). Version 1 is the only version so far, so
/// there are no migration functions yet; one per older version goes here when the §12
/// types change incompatibly.
pub fn migrate(value: serde_json::Value) -> Result<SavedView, crate::CommandError> {
    use crate::error::{CommandError, ErrorCode};
    let version =
        value.get("svs_view_version").and_then(serde_json::Value::as_u64).ok_or_else(|| {
            CommandError::new(
                ErrorCode::BadRequest,
                None,
                "svs_view_version missing or not an integer",
            )
        })?;
    if version != u64::from(SVS_VIEW_VERSION) {
        return Err(CommandError::new(
            ErrorCode::Invalid,
            None,
            format!(
                "svs_view_version {version} is not supported (this build reads {SVS_VIEW_VERSION})"
            ),
        ));
    }
    serde_json::from_value(value)
        .map_err(|e| CommandError::new(ErrorCode::BadRequest, None, format!("bad saved view: {e}")))
}
