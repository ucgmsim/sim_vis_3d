//! The reducer's body (DESIGN.md §12.2); [`crate::reduce`] and [`crate::apply`] are the
//! public entry points.
//!
//! Rules (§12.2):
//! - **positions clamp** (slice positions and indices, times, frame steps, camera pitch) and the clamp is reported as a [`Note`];
//! - **values are refused** with `422 invalid` (vmax ≤ 0, speed outside 0.05..=8, opacity outside [0, 1], non-finite numbers, frame ≥ nt, level ≥
//!   number of levels);
//! - **unknown ids** (slices) are `404 not_found`.

use crate::command::{
    CameraPatch, Command, CommandBatch, DisplayPatch, Effect, Note, SlicePosition,
};
use crate::command::{SliceSpec, StateField, ViewPreset};
use crate::error::{CommandError, ErrorCode};
use crate::geom::{self, AxisKind};
use crate::state::{
    BlockState, CutAxis, CutSide, DisplayState, LevelChoice, MAX_SPEED, MIN_SPEED, Orientation,
    Slice, SliceLayer, ViewState,
};
use svs_core::camera::{DEFAULT_PITCH_DEG, DEFAULT_VERTICAL_EXAGGERATION, DEFAULT_YAW_DEG};
use svs_core::{Camera, Projection, SceneInfo};

/// Framing leaves this factor of margin around the domain's bounding sphere.
pub const FRAME_MARGIN: f64 = 1.1;
/// Pitch limit; larger values clamp with a note. Exactly ±90° is allowed, so a map view is truly top-down (the camera basis stays defined there).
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
                // Speed is a value, not a position, so out of range is refused.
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
        Command::RemoveSlice { id } => {
            let n = slice_pos(cx, s, *id)?;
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
            // Rupture layers stay off on a store without a rupture (a note, not an error, so a generic preset still applies).
            rupture_layers_off(cx, s);
        }
        Command::SetDisplay { display } => {
            s.display = patch_display(cx, &s.display, display)?;
        }
        Command::ResetDisplay => {
            // "Back to the store's display defaults" resets the colour range fields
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
        Command::LoadView { view } => *s = load_view(cx, s, view)?,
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
    // Playing from the end (in the playback direction) without looping starts again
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
    // An Advance that arrives after a pause (the playback driver races the user) is a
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
        // Without looping, playback stops at the last frame.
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
    let (kind, index) = AxisKind::of(&o);
    let n = geom::n_nodes(cx.scene, kind.ijk()) as i64;
    let by_index = |cx: &mut Cx<'_>, want: i64| {
        let got = want.clamp(0, (n - 1).max(0));
        if got != want {
            cx.note(format!("slice {id}: index {want} clamped to {got}"));
        }
        kind.orientation(got as u32)
    };
    match to {
        SlicePosition::PositionKm(p) => place_axis(cx, kind, p, Some(id)),
        SlicePosition::DeltaKm(d) => {
            let d = cx.finite("delta_km", d)?;
            let p = geom::user_position_km(cx.scene, kind, index) + d;
            place_axis(cx, kind, p, Some(id))
        }
        SlicePosition::Index(i) => Ok(by_index(cx, i64::from(i))),
        SlicePosition::DeltaNodes(d) => Ok(by_index(cx, i64::from(index) + i64::from(d))),
    }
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
            // An orthographic eye sits outside the bounding sphere (clipping planes).
            c.distance_km = 2.0 * r;
        }
    }
}

/// The camera of a named view (see [`Command::SetView`]), keeping the vertical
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
// load view (§12.5)
// ---------------------------------------------------------------------------------------

/// Validates a whole state for this scene: values out of range are refused, indices clamp
/// with a note, and slice ids handed out later never collide with loaded ones.
fn load_view(
    cx: &mut Cx<'_>,
    current: &ViewState,
    view: &ViewState,
) -> Result<ViewState, CommandError> {
    let scene = cx.scene;
    let mut st = view.clone();

    let mut seen = std::collections::BTreeSet::new();
    if !st.slices.iter().all(|sl| seen.insert(sl.id)) {
        return Err(cx.invalid("the view has duplicate slice ids"));
    }

    let t = &st.time;
    if !(t.speed.is_finite() && (MIN_SPEED..=MAX_SPEED).contains(&t.speed)) {
        return Err(cx.invalid(format!("speed {} outside {MIN_SPEED}..={MAX_SPEED}", t.speed)));
    }
    if t.direction != 1 && t.direction != -1 {
        return Err(cx.invalid(format!("direction {} is not +1 or -1", t.direction)));
    }
    let last = scene.frame_times_s.len().saturating_sub(1) as u32;
    if st.time.frame > last {
        cx.note(format!("frame {} clamped to {last}", st.time.frame));
        st.time.frame = last;
    }

    for k in 0..st.slices.len() {
        let id = st.slices[k].id;
        check_layer(cx, &st.slices[k].layer)?;
        let (kind, index) = AxisKind::of(&st.slices[k].orientation);
        let last = geom::n_nodes(scene, kind.ijk()).saturating_sub(1) as u32;
        if index > last {
            cx.note(format!("slice {id}: index {index} clamped to {last}"));
        }
        st.slices[k].orientation = kind.orientation(index.min(last));
    }
    st.block.cuts = st.block.clamped(scene.grid.shape);

    check_display(cx, &st.display)?;
    rupture_layers_off(cx, &mut st);
    st.camera = check_camera(cx, st.camera.clone())?;
    if let LevelChoice::Level(l) = st.lod.play_level
        && usize::from(l) >= scene.levels.len()
    {
        cx.note(format!("play level {l} is not in the store; automatic"));
        st.lod.play_level = LevelChoice::Auto;
    }

    let after_max = match st.slices.iter().map(|x| x.id).max() {
        Some(m) => m.checked_add(1).ok_or_else(|| cx.invalid("ids exhausted"))?,
        None => 0,
    };
    st.next_slice_id = st.next_slice_id.max(current.next_slice_id).max(after_max);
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
    let (_, want) = AxisKind::of(&moved);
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
