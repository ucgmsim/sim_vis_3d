//! The reducer's body (DESIGN.md §12.2); [`crate::reduce`] and [`crate::apply`] are the
//! public entry points.
//!
//! Rules (§12.2), and where the design is silent the `// R3:` choices:
//! - **positions clamp** (slice positions and indices, times, frame steps, oblique points,
//!   camera pitch) and the clamp is reported as a [`Note`];
//! - **values are refused** with `422 invalid` (vmax ≤ 0, dip outside [0, 90], speed
//!   outside 0.05..=8, opacity outside [0, 1], non-finite numbers, frame ≥ nt, level ≥
//!   number of levels);
//! - **unknown ids** (slice, pick, segment) are `404 not_found`.

use crate::MAX_PICKS;
use crate::api::PickHit;
use crate::command::{
    CameraPatch, Command, CommandBatch, DisplayPatch, Effect, Note, SlicePosition,
};
use crate::command::{SliceSpec, StateField, ViewPreset};
use crate::error::{CommandError, ErrorCode};
use crate::geom::{self, AxisKind};
use crate::saved::{SVS_VIEW_VERSION, SavedView};
use crate::state::{
    BlockState, CutAxis, CutSide, DisplayState, LevelChoice, MAX_SPEED, MIN_SPEED, Orientation,
    PICK_PALETTE, Pick, PickTarget, Slice, SliceLayer, ViewState,
};
use svs_core::camera::{DEFAULT_PITCH_DEG, DEFAULT_VERTICAL_EXAGGERATION, DEFAULT_YAW_DEG};
use svs_core::{Camera, Projection, SceneInfo};

/// R3: framing leaves this factor of margin around the domain's bounding sphere (design
/// silent).
pub const FRAME_MARGIN: f64 = 1.1;
/// Pitch limit; larger values clamp with a note. R9 (§24.3): exactly ±90° is allowed, so
/// an API map view is truly top-down (the camera basis stays defined there).
pub const MAX_PITCH_DEG: f64 = 90.0;

/// Per-command context: the scene, the command's index and the batch's effects.
struct Cx<'a> {
    scene: &'a SceneInfo,
    i: usize,
    effects: &'a mut Vec<Effect>,
}

impl Cx<'_> {
    fn note(&mut self, message: String) {
        self.effects.push(Effect::Note(Note { command: self.i, message }));
    }

    fn err(&self, code: ErrorCode, message: impl Into<String>) -> CommandError {
        CommandError::new(code, Some(self.i), message)
    }

    fn invalid(&self, message: impl Into<String>) -> CommandError {
        self.err(ErrorCode::Invalid, message)
    }

    fn not_found(&self, message: impl Into<String>) -> CommandError {
        self.err(ErrorCode::NotFound, message)
    }

    fn finite(&self, what: &str, v: f64) -> Result<f64, CommandError> {
        if v.is_finite() { Ok(v) } else { Err(self.invalid(format!("{what} must be finite"))) }
    }

    fn finite3(&self, what: &str, v: [f64; 3]) -> Result<[f64; 3], CommandError> {
        if v.iter().all(|x| x.is_finite()) {
            Ok(v)
        } else {
            Err(self.invalid(format!("{what} must be finite")))
        }
    }
}

/// See [`crate::reduce`].
pub(crate) fn reduce(
    scene: &SceneInfo,
    state: &ViewState,
    batch: &CommandBatch,
) -> Result<(ViewState, Vec<Effect>), CommandError> {
    let mut s = state.clone();
    let mut effects = Vec::new();
    for (i, cmd) in batch.commands.iter().enumerate() {
        let mut cx = Cx { scene, i, effects: &mut effects };
        step(&mut cx, &mut s, cmd)?;
        // §12.1: time_s is derived; kept in sync after every command.
        s.time.time_s = geom::frame_time(scene, s.time.frame);
    }
    s.time.time_s = geom::frame_time(scene, s.time.frame);
    for f in changed_fields(state, &s) {
        effects.push(Effect::Changed(f));
    }
    Ok((s, effects))
}

/// Top-level parts of the state that differ (sorted).
pub(crate) fn changed_fields(a: &ViewState, b: &ViewState) -> Vec<StateField> {
    let mut out = Vec::new();
    if a.time != b.time {
        out.push(StateField::Time);
    }
    if a.slices != b.slices || a.next_slice_id != b.next_slice_id {
        out.push(StateField::Slices);
    }
    if a.layers != b.layers {
        out.push(StateField::Layers);
    }
    if a.display != b.display {
        out.push(StateField::Display);
    }
    if a.camera != b.camera {
        out.push(StateField::Camera);
    }
    if a.picks != b.picks || a.next_pick_id != b.next_pick_id {
        out.push(StateField::Picks);
    }
    if a.plot != b.plot {
        out.push(StateField::Plot);
    }
    if a.lod != b.lod {
        out.push(StateField::Lod);
    }
    if a.block != b.block {
        out.push(StateField::Block);
    }
    out
}

fn step(cx: &mut Cx<'_>, s: &mut ViewState, cmd: &Command) -> Result<(), CommandError> {
    let scene = cx.scene;
    let nt = scene.frame_times_s.len();
    match cmd {
        Command::SetTime { time_s } => {
            let t = cx.finite("time_s", *time_s)?;
            let Some(sn) = geom::frame_of_time(scene, t) else {
                return Err(cx.invalid("the store has no frames"));
            };
            if sn.clamped {
                cx.note(format!(
                    "time {t} s is outside the frames; clamped to frame {} ({} s)",
                    sn.index,
                    geom::frame_time(scene, sn.index)
                ));
            }
            s.time.frame = sn.index;
        }
        Command::SetFrame { frame } => {
            if *frame as usize >= nt {
                return Err(cx.invalid(format!("frame {frame} ≥ nt = {nt}")));
            }
            s.time.frame = *frame;
        }
        Command::StepFrames { delta } => {
            if nt > 0 {
                let want = i64::from(s.time.frame) + i64::from(*delta);
                let n = nt as i64;
                let got = if s.time.looping { want.rem_euclid(n) } else { want.clamp(0, n - 1) };
                if !s.time.looping && got != want {
                    cx.note(format!("step to frame {want} clamped to frame {got}"));
                }
                s.time.frame = got as u32;
            }
        }
        Command::Play => start_playing(cx, s),
        Command::Pause => s.time.playing = false,
        Command::TogglePlay => {
            if s.time.playing {
                s.time.playing = false;
            } else {
                start_playing(cx, s);
            }
        }
        Command::SetSpeed { speed } => {
            let v = cx.finite("speed", *speed)?;
            if !(MIN_SPEED..=MAX_SPEED).contains(&v) {
                // R3: speed is a value, not a position, so out of range is refused.
                return Err(cx.invalid(format!("speed {v} outside {MIN_SPEED}..={MAX_SPEED}")));
            }
            s.time.speed = v;
        }
        Command::SetLooping { looping } => s.time.looping = *looping,
        Command::SetDirection { direction } => {
            if *direction != 1 && *direction != -1 {
                return Err(cx.invalid(format!("direction {direction} is not +1 or -1")));
            }
            s.time.direction = *direction;
        }
        Command::Advance => advance(cx, s),
        Command::AddSlice { spec, label } => {
            let orientation = match *spec {
                SliceSpec::Depth { depth_km } => place_axis(cx, AxisKind::Depth, depth_km, None)?,
                SliceSpec::EastWest { north_km } => {
                    place_axis(cx, AxisKind::EastWest, north_km, None)?
                }
                SliceSpec::NorthSouth { east_km } => {
                    place_axis(cx, AxisKind::NorthSouth, east_km, None)?
                }
                SliceSpec::Oblique { point_km, strike_deg, dip_deg } => {
                    oblique(cx, None, point_km, strike_deg, dip_deg)?
                }
            };
            let id = s.next_slice_id;
            s.next_slice_id = id.checked_add(1).ok_or_else(|| cx.invalid("slice ids exhausted"))?;
            s.slices.push(Slice {
                id,
                orientation,
                visible: true,
                layer: SliceLayer::Wave,
                label: label.clone(),
            });
            cx.effects.push(Effect::SliceCreated(id));
        }
        Command::MoveSlice { id, to } => {
            let n = slice_pos(cx, s, *id)?;
            let o = s.slices[n].orientation;
            s.slices[n].orientation = move_slice(cx, *id, o, *to)?;
        }
        Command::SetOblique { id, point_km, strike_deg, dip_deg } => {
            let n = slice_pos(cx, s, *id)?;
            let Orientation::Oblique { point_km: p, strike_deg: st, dip_deg: dp } =
                s.slices[n].orientation
            else {
                return Err(cx.invalid(format!("slice {id} is not oblique")));
            };
            s.slices[n].orientation = oblique(
                cx,
                Some(*id),
                point_km.unwrap_or(p),
                strike_deg.unwrap_or(st),
                dip_deg.unwrap_or(dp),
            )?;
        }
        Command::RemoveSlice { id } => {
            let n = slice_pos(cx, s, *id)?;
            // R3: picks that hit this slice keep their target (a record of what was hit);
            // their node does not depend on the slice.
            s.slices.remove(n);
        }
        Command::SetSliceVisible { id, visible } => {
            let n = slice_pos(cx, s, *id)?;
            s.slices[n].visible = *visible;
        }
        Command::SetSliceLayer { id, layer } => {
            let n = slice_pos(cx, s, *id)?;
            check_layer(cx, layer)?;
            s.slices[n].layer = *layer;
        }
        Command::SetLayers { layers: p } => {
            let l = &mut s.layers;
            let set = |field: &mut bool, v: Option<bool>| {
                if let Some(v) = v {
                    *field = v;
                }
            };
            set(&mut l.surface, p.surface);
            set(&mut l.rupture, p.rupture);
            set(&mut l.hypocentre, p.hypocentre);
            set(&mut l.isochrones, p.isochrones);
            set(&mut l.pick_markers, p.pick_markers);
            set(&mut l.domain_box, p.domain_box);
            set(&mut l.compass, p.compass);
            set(&mut l.colour_bar, p.colour_bar);
            set(&mut l.labels, p.labels);
            set(&mut l.towns, p.towns);
            set(&mut l.stations, p.stations);
            set(&mut l.lakes, p.lakes);
            set(&mut l.coast, p.coast);
            set(&mut l.rivers, p.rivers);
            set(&mut l.roads, p.roads);
            set(&mut l.basins, p.basins);
            set(&mut l.grid_outlines, p.grid_outlines);
            // R3: as §12.5 does for loaded views, rupture layers stay off on a store
            // without a rupture (a note, not an error, so a generic preset still applies).
            rupture_layers_off(cx, s);
        }
        Command::SetDisplay { display } => {
            s.display = patch_display(cx, &s.display, display)?;
        }
        Command::ResetDisplay => {
            // R3: "back to the store's display defaults" resets the colour range fields
            // (scale, vmax, decades, surface range, Vs and slip ranges) and keeps the
            // kind the user is looking at.
            s.display = DisplayState { kind: s.display.kind, ..DisplayState::default() };
        }
        Command::SetCamera { camera } => {
            let merged = merge_camera(&s.camera, camera);
            s.camera = check_camera(cx, merged)?;
        }
        Command::ResetCamera => s.camera = initial_camera(scene),
        Command::FrameAll => frame_all(scene, &mut s.camera),
        Command::SetView { view } => s.camera = view_camera(scene, &s.camera, *view),
        Command::AddPick { hit } => add_pick(cx, s, hit)?,
        Command::RemovePick { id } => {
            let n = s
                .picks
                .iter()
                .position(|p| p.id == *id)
                .ok_or_else(|| cx.not_found(format!("no pick {id}")))?;
            s.picks.remove(n);
        }
        Command::ClearPicks => s.picks.clear(),
        Command::SetPlot { plot: p } => {
            if let Some(v) = p.moment_curve {
                s.plot.moment_curve = v;
            }
        }
        Command::SetCut { axis, side, to } => set_cut(cx, s, *axis, *side, *to)?,
        Command::ResetCuts => s.block = BlockState::full(scene),
        Command::SetLod { lod } => {
            if let LevelChoice::Level(l) = lod.play_level
                && usize::from(l) >= scene.levels.len()
            {
                return Err(
                    cx.invalid(format!("level {l} ≥ number of levels {}", scene.levels.len()))
                );
            }
            s.lod = lod.clone();
        }
        Command::LoadView { view, strict } => {
            *s = load_view(cx, s, view, *strict)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// time
// ---------------------------------------------------------------------------------------

fn at_end(s: &ViewState, nt: usize) -> bool {
    if s.time.direction >= 0 { s.time.frame as usize + 1 >= nt } else { s.time.frame == 0 }
}

fn start_playing(cx: &mut Cx<'_>, s: &mut ViewState) {
    let nt = cx.scene.frame_times_s.len();
    // R3: playing from the end (in the playback direction) without looping starts again
    // from the other end, as media players do; reported as a note.
    if nt > 1 && !s.time.looping && at_end(s, nt) {
        let start = if s.time.direction >= 0 { 0 } else { (nt - 1) as u32 };
        cx.note(format!("at the end: playback restarts from frame {start}"));
        s.time.frame = start;
    }
    s.time.playing = true;
}

fn advance(cx: &mut Cx<'_>, s: &mut ViewState) {
    let nt = cx.scene.frame_times_s.len();
    // R3: an Advance that arrives after a pause (the playback driver races the user) is a
    // no-op, so a pause is never followed by one more frame.
    if !s.time.playing || nt == 0 {
        return;
    }
    let want = i64::from(s.time.frame) + if s.time.direction >= 0 { 1 } else { -1 };
    if (0..nt as i64).contains(&want) {
        s.time.frame = want as u32;
    } else if s.time.looping {
        s.time.frame = want.rem_euclid(nt as i64) as u32;
    } else {
        // R3: without looping, playback stops at the last frame (design silent).
        s.time.playing = false;
        cx.note("playback reached the end and stopped".into());
    }
}

// ---------------------------------------------------------------------------------------
// slices
// ---------------------------------------------------------------------------------------

fn slice_pos(cx: &Cx<'_>, s: &ViewState, id: u32) -> Result<usize, CommandError> {
    s.slices.iter().position(|sl| sl.id == id).ok_or_else(|| cx.not_found(format!("no slice {id}")))
}

/// An axis slice at a user position, clamped with a note.
fn place_axis(
    cx: &mut Cx<'_>,
    kind: AxisKind,
    position_km: f64,
    id: Option<u32>,
) -> Result<Orientation, CommandError> {
    let p = cx.finite("position_km", position_km)?;
    let sn = geom::index_from_user(cx.scene, kind, p)
        .ok_or_else(|| cx.invalid("position_km must be finite"))?;
    if sn.clamped {
        let got = geom::user_position_km(cx.scene, kind, sn.index);
        cx.note(format!(
            "{}{} slice: {p} km is outside the grid; clamped to {got} km (index {})",
            who(id),
            kind.words(),
            sn.index
        ));
    }
    Ok(kind.orientation(sn.index))
}

fn who(id: Option<u32>) -> String {
    id.map(|i| format!("slice {i}: ")).unwrap_or_default()
}

fn move_slice(
    cx: &mut Cx<'_>,
    id: u32,
    o: Orientation,
    to: SlicePosition,
) -> Result<Orientation, CommandError> {
    if let Some((kind, index)) = AxisKind::of(&o) {
        let n = geom::n_nodes(cx.scene, kind.ijk()) as i64;
        let by_index = |cx: &mut Cx<'_>, want: i64| {
            let got = want.clamp(0, (n - 1).max(0));
            if got != want {
                cx.note(format!("slice {id}: index {want} clamped to {got}"));
            }
            kind.orientation(got as u32)
        };
        return match to {
            SlicePosition::PositionKm(p) => place_axis(cx, kind, p, Some(id)),
            SlicePosition::DeltaKm(d) => {
                let d = cx.finite("delta_km", d)?;
                let p = geom::user_position_km(cx.scene, kind, index) + d;
                place_axis(cx, kind, p, Some(id))
            }
            SlicePosition::Index(i) => Ok(by_index(cx, i64::from(i))),
            SlicePosition::DeltaNodes(d) => Ok(by_index(cx, i64::from(index) + i64::from(d))),
        };
    }
    let Orientation::Oblique { point_km, strike_deg, dip_deg } = o else { unreachable!() };
    let normal = geom::oblique_normal(strike_deg, dip_deg);
    let current = geom::oblique_offset_km(cx.scene, point_km, normal);
    let want = match to {
        SlicePosition::PositionKm(p) => cx.finite("position_km", p)?,
        SlicePosition::DeltaKm(d) => current + cx.finite("delta_km", d)?,
        SlicePosition::Index(_) | SlicePosition::DeltaNodes(_) => {
            return Err(
                cx.invalid(format!("slice {id} is oblique: move it with position_km or delta_km"))
            );
        }
    };
    // R0/R3: an oblique slice's position is the signed offset of its plane from the
    // parallel plane through the domain centre; it clamps to the offsets where the plane
    // still meets the domain box, and the point moves along the normal.
    let (lo, hi) = geom::oblique_offset_range_km(cx.scene, normal);
    let got = want.clamp(lo, hi);
    if got != want {
        cx.note(format!("slice {id}: offset {want} km leaves the domain; clamped to {got} km"));
    }
    let d = got - current;
    let p = [point_km[0] + d * normal[0], point_km[1] + d * normal[1], point_km[2] + d * normal[2]];
    Ok(Orientation::Oblique { point_km: p, strike_deg, dip_deg })
}

/// A validated oblique orientation: finite, dip in [0, 90], strike in [0, 360), point in
/// the domain box.
fn oblique(
    cx: &mut Cx<'_>,
    id: Option<u32>,
    point_km: [f64; 3],
    strike_deg: f64,
    dip_deg: f64,
) -> Result<Orientation, CommandError> {
    let point = cx.finite3("point_km", point_km)?;
    let strike = cx.finite("strike_deg", strike_deg)?;
    let dip = cx.finite("dip_deg", dip_deg)?;
    if !(0.0..=90.0).contains(&dip) {
        return Err(cx.invalid(format!("dip_deg {dip} outside [0, 90]")));
    }
    // R3: strike is an angle; it is stored in [0, 360) without a note (same plane).
    let strike = strike.rem_euclid(360.0);
    // R3: the point clamps into the domain box (a position), with a note.
    let (p, moved) = geom::clamp_to_box(cx.scene, point);
    if moved {
        cx.note(format!(
            "{}oblique point {point:?} km is outside the domain; clamped to {p:?} km",
            who(id)
        ));
    }
    Ok(Orientation::Oblique { point_km: p, strike_deg: strike, dip_deg: dip })
}

fn check_layer(cx: &Cx<'_>, layer: &SliceLayer) -> Result<(), CommandError> {
    if let SliceLayer::WaveOverVs { wave_opacity } = *layer
        && !(0.0..=1.0).contains(&wave_opacity)
    {
        return Err(cx.invalid(format!("wave_opacity {wave_opacity} outside [0, 1]")));
    }
    Ok(())
}

fn rupture_layers_off(cx: &mut Cx<'_>, s: &mut ViewState) {
    if cx.scene.rupture.is_some() {
        return;
    }
    let l = &mut s.layers;
    let mut off = Vec::new();
    for (name, f) in [
        ("rupture", &mut l.rupture),
        ("hypocentre", &mut l.hypocentre),
        ("isochrones", &mut l.isochrones),
    ] {
        if *f {
            *f = false;
            off.push(name);
        }
    }
    if !off.is_empty() {
        cx.note(format!("the store has no rupture: {} turned off", off.join(", ")));
    }
}

// ---------------------------------------------------------------------------------------
// display and camera
// ---------------------------------------------------------------------------------------

fn patch_display(
    cx: &mut Cx<'_>,
    d: &DisplayState,
    p: &DisplayPatch,
) -> Result<DisplayState, CommandError> {
    let mut n = d.clone();
    if let Some(v) = p.kind {
        n.kind = v;
    }
    if let Some(v) = p.scale {
        n.scale = v;
    }
    if let Some(v) = p.vmax {
        n.vmax = v;
    }
    if let Some(v) = p.decades {
        n.decades = v;
    }
    if let Some(v) = p.surface_own_range {
        n.surface_own_range = v;
    }
    if let Some(v) = p.vs_range_m_s {
        n.vs_range_m_s = v;
    }
    if let Some(v) = p.slip_max_m {
        n.slip_max_m = v;
    }
    if let Some(v) = p.face_layer {
        check_layer(cx, &v)?;
        n.face_layer = v;
    }
    if let Some(v) = p.relief_shading {
        if !(0.0..=1.0).contains(&v) {
            return Err(cx.invalid(format!("relief_shading {v} outside [0, 1]")));
        }
        n.relief_shading = v;
    }
    if let Some(v) = p.label_density {
        if !(0.0..=2.0).contains(&v) {
            return Err(cx.invalid(format!("label_density {v} outside [0, 2]")));
        }
        n.label_density = v;
    }
    check_display(cx, &n)?;
    Ok(n)
}

fn check_display(cx: &Cx<'_>, d: &DisplayState) -> Result<(), CommandError> {
    let positive = |what: &str, v: Option<f64>| match v {
        Some(x) if !(x.is_finite() && x > 0.0) => {
            Err(cx.invalid(format!("{what} {x} must be > 0")))
        }
        _ => Ok(()),
    };
    positive("vmax", d.vmax)?;
    positive("decades", d.decades)?;
    positive("slip_max_m", d.slip_max_m)?;
    if let Some([lo, hi]) = d.vs_range_m_s
        && !(lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi)
    {
        return Err(cx.invalid(format!("vs_range_m_s [{lo}, {hi}] must have 0 < lo < hi")));
    }
    Ok(())
}

fn merge_camera(c: &Camera, p: &CameraPatch) -> Camera {
    Camera {
        target_km: p.target_km.unwrap_or(c.target_km),
        yaw_deg: p.yaw_deg.unwrap_or(c.yaw_deg),
        pitch_deg: p.pitch_deg.unwrap_or(c.pitch_deg),
        distance_km: p.distance_km.unwrap_or(c.distance_km),
        projection: p.projection.unwrap_or(c.projection),
        vertical_exaggeration: p.vertical_exaggeration.unwrap_or(c.vertical_exaggeration),
    }
}

/// A validated camera: yaw in [0, 360), pitch clamped to ±90° with a note; non-finite
/// values, distance ≤ 0, field of view outside (0, 180), orthographic height ≤ 0 and
/// vertical exaggeration ≤ 0 are refused. The target is free (panning may leave the box).
fn check_camera(cx: &mut Cx<'_>, mut c: Camera) -> Result<Camera, CommandError> {
    cx.finite3("target_km", c.target_km)?;
    c.yaw_deg = cx.finite("yaw_deg", c.yaw_deg)?.rem_euclid(360.0);
    let pitch = cx.finite("pitch_deg", c.pitch_deg)?;
    c.pitch_deg = pitch.clamp(-MAX_PITCH_DEG, MAX_PITCH_DEG);
    if c.pitch_deg != pitch {
        cx.note(format!("pitch {pitch}° clamped to {}°", c.pitch_deg));
    }
    let d = cx.finite("distance_km", c.distance_km)?;
    if d <= 0.0 {
        return Err(cx.invalid(format!("distance_km {d} must be > 0")));
    }
    match c.projection {
        Projection::Perspective { fov_y_deg: f } => {
            if !(f.is_finite() && f > 0.0 && f < 180.0) {
                return Err(cx.invalid(format!("fov_y_deg {f} outside (0, 180)")));
            }
        }
        Projection::Orthographic { height_km: h } => {
            if !(h.is_finite() && h > 0.0) {
                return Err(cx.invalid(format!("height_km {h} must be > 0")));
            }
        }
    }
    let ve = cx.finite("vertical_exaggeration", c.vertical_exaggeration)?;
    if ve <= 0.0 {
        return Err(cx.invalid(format!("vertical_exaggeration {ve} must be > 0")));
    }
    Ok(c)
}

/// Re-centres the camera on the domain and sets the distance (or orthographic height) so
/// the domain's bounding sphere fits, keeping the viewing direction.
pub(crate) fn frame_all(scene: &SceneInfo, c: &mut Camera) {
    let r = geom::domain_radius_km(scene) * FRAME_MARGIN;
    c.target_km = geom::domain_centre_km(scene);
    match &mut c.projection {
        Projection::Perspective { fov_y_deg } => {
            c.distance_km = r / (0.5 * fov_y_deg.to_radians()).sin();
        }
        Projection::Orthographic { height_km } => {
            *height_km = 2.0 * r;
            // R3: an orthographic eye sits outside the bounding sphere (clipping planes).
            c.distance_km = 2.0 * r;
        }
    }
}

/// WP-TOPO2: the camera of a named view (see [`Command::SetView`]), keeping the vertical
/// exaggeration (and the field of view of a perspective camera), framed on the domain.
/// Map view: at pitch 90° the screen's up is (−sin yaw, −cos yaw, 0) and map north is
/// (−sin az, cos az, 0), so yaw = 180° − azimuth puts north up and east right.
pub(crate) fn view_camera(scene: &SceneInfo, current: &Camera, view: ViewPreset) -> Camera {
    let fov_y_deg = match current.projection {
        Projection::Perspective { fov_y_deg } => fov_y_deg,
        Projection::Orthographic { .. } => svs_core::camera::DEFAULT_FOV_Y_DEG,
    };
    let perspective = Projection::Perspective { fov_y_deg };
    let (yaw_deg, pitch_deg, projection) = match view {
        ViewPreset::Default => {
            let mut c = initial_camera(scene);
            c.vertical_exaggeration = current.vertical_exaggeration;
            return c;
        }
        ViewPreset::Map => (
            (180.0 - scene.georef.azimuth_deg).rem_euclid(360.0),
            90.0,
            Projection::Orthographic { height_km: 1.0 },
        ),
        ViewPreset::X => (270.0, 0.0, perspective),
        ViewPreset::Y => (180.0, 0.0, perspective),
        ViewPreset::Z => (180.0, 90.0, perspective),
    };
    let mut c = Camera { yaw_deg, pitch_deg, projection, ..current.clone() };
    frame_all(scene, &mut c);
    c
}

/// §12.1's initial camera: framing the domain from the south-west at pitch 35°.
pub(crate) fn initial_camera(scene: &SceneInfo) -> Camera {
    let mut c = Camera {
        yaw_deg: DEFAULT_YAW_DEG,
        pitch_deg: DEFAULT_PITCH_DEG,
        projection: Projection::default(),
        vertical_exaggeration: DEFAULT_VERTICAL_EXAGGERATION,
        ..Camera::default()
    };
    frame_all(scene, &mut c);
    c
}

// ---------------------------------------------------------------------------------------
// picks
// ---------------------------------------------------------------------------------------

fn check_target(cx: &Cx<'_>, s: &ViewState, t: &PickTarget) -> Result<(), CommandError> {
    match t {
        PickTarget::Slice { id } => {
            slice_pos(cx, s, *id)?;
        }
        PickTarget::Rupture { segment, cell } => {
            let r = cx
                .scene
                .rupture
                .as_ref()
                .ok_or_else(|| cx.not_found("the store has no rupture"))?;
            let seg = r
                .segments
                .iter()
                .find(|g| &g.name == segment)
                .ok_or_else(|| cx.not_found(format!("no rupture segment {segment:?}")))?;
            if cell[0] >= seg.cell_grid_shape[0] || cell[1] >= seg.cell_grid_shape[1] {
                return Err(cx.invalid(format!(
                    "cell {cell:?} outside segment {segment:?}'s grid {:?}",
                    seg.cell_grid_shape
                )));
            }
        }
        PickTarget::Surface | PickTarget::World => {}
    }
    Ok(())
}

fn describe_target(scene: &SceneInfo, s: &ViewState, t: &PickTarget) -> String {
    match t {
        PickTarget::Slice { id } => match s.slices.iter().find(|sl| sl.id == *id) {
            Some(sl) => match AxisKind::of(&sl.orientation) {
                Some((kind, index)) => {
                    format!("{} {:.1} km", kind.words(), geom::user_position_km(scene, kind, index))
                }
                None => format!("oblique slice {id}"),
            },
            None => format!("slice {id}"),
        },
        PickTarget::Surface => "surface".into(),
        PickTarget::Rupture { segment, cell } => {
            format!("{segment} cell ({}, {})", cell[0], cell[1])
        }
        PickTarget::World => "world".into(),
    }
}

fn add_pick(cx: &mut Cx<'_>, s: &mut ViewState, hit: &PickHit) -> Result<(), CommandError> {
    let shape = cx.scene.grid.shape;
    if (0..3).any(|a| hit.node[a] as usize >= shape[a]) {
        return Err(cx.invalid(format!("node {:?} outside the grid {shape:?}", hit.node)));
    }
    cx.finite3("hit_km", hit.hit_km)?;
    cx.finite3("node_km", hit.node_km)?;
    check_target(cx, s, &hit.target)?;
    // R3: node_km is recomputed from the node (§3) so state is self-consistent; a caller's
    // value that disagrees by more than 1 m is reported.
    let node_km = geom::node_world_km(cx.scene, hit.node);
    if (0..3).any(|a| (node_km[a] - hit.node_km[a]).abs() > 1e-3) {
        cx.note(format!(
            "node_km {:?} does not match node {:?}; using {node_km:?}",
            hit.node_km, hit.node
        ));
    }
    let id = s.next_pick_id;
    s.next_pick_id = id.checked_add(1).ok_or_else(|| cx.invalid("pick ids exhausted"))?;
    if s.picks.len() >= MAX_PICKS {
        let old = s.picks.remove(0);
        cx.note(format!("at most {MAX_PICKS} picks: pick {} dropped", old.id));
    }
    let label = format!(
        "{id}: {}, node ({}, {}, {})",
        describe_target(cx.scene, s, &hit.target),
        hit.node[0],
        hit.node[1],
        hit.node[2]
    );
    s.picks.push(Pick {
        id,
        target: hit.target.clone(),
        node: hit.node,
        node_km,
        hit_km: hit.hit_km,
        colour: pick_colour(s, id),
        label,
    });
    cx.effects.push(Effect::PickCreated(id));
    Ok(())
}

/// R3: a pick takes palette entry (id − 1) mod 8, or the next one not used by another
/// pick, so the (at most 8) picks on screen never share a colour.
fn pick_colour(s: &ViewState, id: u32) -> [u8; 3] {
    let n = PICK_PALETTE.len();
    let start = (id.wrapping_sub(1) as usize) % n;
    (0..n)
        .map(|k| PICK_PALETTE[(start + k) % n])
        .find(|c| !s.picks.iter().any(|p| p.colour == *c))
        .unwrap_or(PICK_PALETTE[start])
}

// ---------------------------------------------------------------------------------------
// load view (§12.5)
// ---------------------------------------------------------------------------------------

fn load_view(
    cx: &mut Cx<'_>,
    current: &ViewState,
    view: &SavedView,
    strict: bool,
) -> Result<ViewState, CommandError> {
    let scene = cx.scene;
    if view.svs_view_version != SVS_VIEW_VERSION {
        return Err(cx.invalid(format!(
            "svs_view_version {} is not {SVS_VIEW_VERSION} (migrate it first)",
            view.svs_view_version
        )));
    }
    let matched = view.store.matches(&scene.fingerprint);
    if !matched {
        if strict {
            let mut e = cx.err(
                ErrorCode::Conflict,
                "the view was saved on another store (strict load refused)",
            );
            e.detail = Some(serde_json::json!({"saved": view.store, "open": scene.fingerprint}));
            return Err(e);
        }
        cx.note(format!(
            "the view was saved on another store ({:?}); positions re-derived",
            view.store.path
        ));
    }
    let mut st = view.state.clone();

    // ids
    let mut seen = std::collections::BTreeSet::new();
    if !st.slices.iter().all(|sl| seen.insert(sl.id)) {
        return Err(cx.invalid("the view has duplicate slice ids"));
    }
    seen.clear();
    if !st.picks.iter().all(|p| seen.insert(p.id)) {
        return Err(cx.invalid("the view has duplicate pick ids"));
    }

    // time
    let t = &st.time;
    if !(t.speed.is_finite() && (MIN_SPEED..=MAX_SPEED).contains(&t.speed)) {
        return Err(cx.invalid(format!("speed {} outside {MIN_SPEED}..={MAX_SPEED}", t.speed)));
    }
    if t.direction != 1 && t.direction != -1 {
        return Err(cx.invalid(format!("direction {} is not +1 or -1", t.direction)));
    }
    let nt = scene.frame_times_s.len();
    if matched {
        let last = nt.saturating_sub(1) as u32;
        if st.time.frame > last {
            cx.note(format!("frame {} clamped to {last}", st.time.frame));
            st.time.frame = last;
        }
    } else {
        let ts = cx.finite("positions.time_s", view.positions.time_s)?;
        let frame = geom::frame_of_time(scene, ts).map(|sn| sn.index).unwrap_or(0);
        if frame != st.time.frame || (geom::frame_time(scene, frame) - ts).abs() > 1e-9 {
            cx.note(format!(
                "time {ts} s: frame {} → {frame} ({} s)",
                st.time.frame,
                geom::frame_time(scene, frame)
            ));
        }
        st.time.frame = frame;
    }

    // slices
    for k in 0..st.slices.len() {
        let id = st.slices[k].id;
        check_layer(cx, &st.slices[k].layer)?;
        let o = st.slices[k].orientation;
        st.slices[k].orientation = match AxisKind::of(&o) {
            Some((kind, index)) => {
                let saved = view.positions.slices.iter().find(|p| p.id == id);
                match (matched, saved) {
                    (false, Some(p)) => {
                        let o2 = place_axis(cx, kind, p.position_km, Some(id))?;
                        let (_, got) = AxisKind::of(&o2).expect("axis");
                        if got != index {
                            cx.note(format!(
                                "slice {id}: {} {} km → index {got} (was {index})",
                                kind.words(),
                                p.position_km
                            ));
                        }
                        o2
                    }
                    (m, _) => {
                        let last = geom::n_nodes(scene, kind.ijk()).saturating_sub(1) as u32;
                        if !m {
                            cx.note(format!("slice {id}: no saved position; index {index} kept"));
                        }
                        if index > last {
                            cx.note(format!("slice {id}: index {index} clamped to {last}"));
                        }
                        kind.orientation(index.min(last))
                    }
                }
            }
            None => {
                let Orientation::Oblique { point_km, strike_deg, dip_deg } = o else {
                    unreachable!()
                };
                oblique(cx, Some(id), point_km, strike_deg, dip_deg)?
            }
        };
    }

    // block (R5: cuts are level-0 indices, clamped to the open grid)
    let cuts = st.block.clamped(scene.grid.shape);
    if !matched && cuts != st.block.cuts && st.block != BlockState::default() {
        cx.note(format!("block cuts {:?} clamped to {cuts:?}", st.block.cuts));
    }
    st.block.cuts = cuts;

    // picks
    if st.picks.len() > MAX_PICKS {
        let drop = st.picks.len() - MAX_PICKS;
        let gone: Vec<u32> = st.picks.drain(..drop).map(|p| p.id).collect();
        cx.note(format!("at most {MAX_PICKS} picks: picks {gone:?} dropped"));
    }
    for k in 0..st.picks.len() {
        let p = &st.picks[k];
        let id = p.id;
        cx.finite3("hit_km", p.hit_km)?;
        let shape = scene.grid.shape;
        let in_grid = (0..3).all(|a| (p.node[a] as usize) < shape[a]);
        if !matched || !in_grid {
            let km = view
                .positions
                .picks
                .iter()
                .find(|q| q.id == id)
                .map(|q| q.node_km)
                .unwrap_or(p.node_km);
            let km = cx.finite3("node_km", km)?;
            let (node, _) = geom::nearest_node(scene, km).expect("finite");
            if node != p.node {
                cx.note(format!("pick {id}: node {:?} → {node:?}", p.node));
            }
            st.picks[k].node = node;
        }
        st.picks[k].node_km = geom::node_world_km(scene, st.picks[k].node);
    }

    // display, layers, camera, lod
    check_display(cx, &st.display)?;
    rupture_layers_off(cx, &mut st);
    st.camera = check_camera(cx, st.camera.clone())?;
    if let LevelChoice::Level(l) = st.lod.play_level
        && usize::from(l) >= scene.levels.len()
    {
        cx.note(format!("play level {l} is not in the store; automatic"));
        st.lod.play_level = LevelChoice::Auto;
    }

    // R3: ids handed out later never collide with the loaded ones nor with ids this
    // session handed out before the load.
    let next = |saved: u32, cur: u32, max_id: Option<u32>| -> Result<u32, CommandError> {
        let after = match max_id {
            Some(m) => m.checked_add(1).ok_or_else(|| cx.invalid("ids exhausted"))?,
            None => 0,
        };
        Ok(saved.max(cur).max(after))
    };
    st.next_slice_id =
        next(st.next_slice_id, current.next_slice_id, st.slices.iter().map(|x| x.id).max())?;
    st.next_pick_id =
        next(st.next_pick_id, current.next_pick_id, st.picks.iter().map(|x| x.id).max())?;
    st.time.time_s = geom::frame_time(scene, st.time.frame);
    Ok(st)
}

// ---------------------------------------------------------------------------------------
// block view (§27.8)
// ---------------------------------------------------------------------------------------

fn set_cut(
    cx: &mut Cx<'_>,
    s: &mut ViewState,
    axis: CutAxis,
    side: CutSide,
    to: SlicePosition,
) -> Result<(), CommandError> {
    let kind = match axis {
        CutAxis::Depth => AxisKind::Depth,
        CutAxis::EastWest => AxisKind::EastWest,
        CutAxis::NorthSouth => AxisKind::NorthSouth,
    };
    let a = axis.ijk();
    let mut cuts = s.block.clamped(cx.scene.grid.shape);
    let (lo, hi) = (cuts[a][0], cuts[a][1]);
    let current = match side {
        CutSide::Lo => lo,
        CutSide::Hi => hi,
    };
    // The same position rules as an axis slice at the face's index (notes renamed).
    let n0 = cx.effects.len();
    let moved = move_slice(cx, 0, kind.orientation(current), to)?;
    let who = format!("{} cut {side:?}", kind.words());
    for e in &mut cx.effects[n0..] {
        if let Effect::Note(n) = e {
            n.message = n.message.replace("slice 0", &who);
        }
    }
    let (_, want) = AxisKind::of(&moved).expect("axis");
    let got = match side {
        CutSide::Lo => want.min(hi),
        CutSide::Hi => want.max(lo),
    };
    if got != want {
        cx.note(format!(
            "{} cut {side:?}: index {want} would pass the other face; clamped to {got}",
            kind.words()
        ));
    }
    cuts[a][match side {
        CutSide::Lo => 0,
        CutSide::Hi => 1,
    }] = got;
    s.block.cuts = cuts;
    Ok(())
}
