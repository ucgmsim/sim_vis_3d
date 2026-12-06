//! The view state in km and seconds: what the GUI edits, `svs render --state` reads and
//! `--print-state` and "Copy view state" write.
//!
//! Positions are in the store's units, so numbers read with Python go straight in:
//! `north_km` is world Y (grid north, the i axis), `east_km` is world X (the j axis),
//! `depth_km` is positive down (−world Z, the k axis), `camera.target_km` is world km and
//! `time_s` is on the `/time/frame_s` clock. In `cuts`, `null` is that end of the block.
//!
//! [`load`] builds a state from partial JSON (defaults, then the input-only `"view"` key,
//! then a deep merge, then [`ViewState::clamp`]). `clamp` never fails: it snaps every km
//! value to its node's km ([`index_from_user`], [`user_position_km`]), so
//! `km → index → km` is exact and exported states reproduce, and it reports each change
//! as a note. The engine reads index views of the state: [`ViewState::frame`],
//! [`ViewState::cut_indices`] and [`Slice::axis_index`]. [`Playback`] is the GUI's,
//! never serialised.

use crate::camera::{Camera, Projection};
use crate::camera::{DEFAULT_PITCH_DEG, DEFAULT_VERTICAL_EXAGGERATION, DEFAULT_YAW_DEG};
use crate::colour::Scale;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use svs_store::{Axis, DisplayKind, LineKind, PlaceKind, SceneInfo};

/// The whole view, in km and seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ViewState {
    /// Time (s); snapped to the nearest frame's time by [`ViewState::clamp`].
    pub time_s: f64,
    /// The camera (world km, degrees).
    pub camera: Camera,
    /// The block's faces (user km; `null` = that end of the block).
    pub cuts: Cuts,
    /// Free slices; the GUI selects them by index and labels them index + 1.
    pub slices: Vec<Slice>,
    /// Layer and overlay visibility.
    pub layers: Layers,
    /// Display kind and colour ranges.
    pub display: DisplayState,
}

impl Default for ViewState {
    /// A state with no scene; [`ViewState::initial`] is the one to start from.
    fn default() -> Self {
        ViewState {
            time_s: 0.0,
            camera: Camera::default(),
            cuts: Cuts::default(),
            slices: Vec::new(),
            layers: Layers::default(),
            display: DisplayState::default(),
        }
    }
}

/// The block's faces per axis, `[lo, hi]` in user km; `null` = that end of the block.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Cuts {
    /// Top and bottom, km positive down.
    pub depth_km: [Option<f64>; 2],
    /// South and north faces, world Y km.
    pub north_km: [Option<f64>; 2],
    /// West and east faces, world X km.
    pub east_km: [Option<f64>; 2],
}

/// A free slice: exactly one of `depth_km`, `north_km`, `east_km`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Slice {
    /// A depth slice at this depth (km, positive down).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_km: Option<f64>,
    /// An east–west section at this world Y (km).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub north_km: Option<f64>,
    /// A north–south section at this world X (km).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub east_km: Option<f64>,
    /// What it shows (default `wave`).
    #[serde(skip_serializing_if = "SliceLayer::is_wave")]
    pub layer: SliceLayer,
    /// Whether it is drawn (default true).
    #[serde(skip_serializing_if = "is_true")]
    pub visible: bool,
    /// Label; `None` = generated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl Default for Slice {
    fn default() -> Self {
        Slice {
            depth_km: None,
            north_km: None,
            east_km: None,
            layer: SliceLayer::Wave,
            visible: true,
            label: None,
        }
    }
}

impl Slice {
    /// A visible wave slice normal to `axis` through level-0 node `index` (at its km).
    pub fn at(scene: &SceneInfo, axis: Axis, index: u32) -> Slice {
        let mut s = Slice::default();
        *s.position_mut(axis) = Some(user_position_km(scene, axis, index));
        s
    }

    fn position_mut(&mut self, axis: Axis) -> &mut Option<f64> {
        match axis {
            Axis::Z => &mut self.depth_km,
            Axis::X => &mut self.north_km,
            Axis::Y => &mut self.east_km,
        }
    }

    /// Normal axis and position (km); `None` unless exactly one position is given.
    pub(crate) fn axis_km(&self) -> Option<(Axis, f64)> {
        let mut it = [(Axis::Z, self.depth_km), (Axis::X, self.north_km), (Axis::Y, self.east_km)]
            .into_iter()
            .filter_map(|(a, v)| v.map(|v| (a, v)));
        let first = it.next()?;
        it.next().is_none().then_some(first)
    }

    /// Normal axis and level-0 node index; `None` unless exactly one position is given
    /// and it is finite.
    pub fn axis_index(&self, scene: &SceneInfo) -> Option<(Axis, u32)> {
        let (axis, km) = self.axis_km()?;
        index_from_user(scene, axis, km).map(|s| (axis, s.index))
    }
}

/// Playback, owned by the GUI and the engine's tick; never serialised.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Playback {
    /// Whether playback runs.
    pub playing: bool,
    /// Simulated seconds per wall second, [`MIN_SPEED`]..=[`MAX_SPEED`].
    pub speed: f64,
    /// Whether playback wraps at the end.
    pub looping: bool,
    /// Playback direction, +1 or −1.
    pub direction: i8,
}

/// Slowest playback speed, simulated s per wall s.
pub(crate) const MIN_SPEED: f64 = 0.05;
/// Fastest playback speed.
pub(crate) const MAX_SPEED: f64 = 8.0;

impl Default for Playback {
    /// Paused, speed 1, not looping, forward.
    fn default() -> Self {
        Playback { playing: false, speed: 1.0, looping: false, direction: 1 }
    }
}

impl Playback {
    /// Starts playback. Playing from the end (in the playback direction) without looping
    /// starts again from the other end, as media players do, with a note.
    pub fn play(&mut self, scene: &SceneInfo, s: &mut ViewState) -> Option<String> {
        let nt = scene.nt();
        let frame = s.frame(scene);
        let at_end = if self.direction >= 0 { frame as usize + 1 >= nt } else { frame == 0 };
        let mut note = None;
        if nt > 1 && !self.looping && at_end {
            let start = if self.direction >= 0 { 0 } else { (nt - 1) as u32 };
            note = Some(format!("at the end: playback restarts from frame {start}"));
            s.set_frame(scene, start);
        }
        self.playing = true;
        note
    }

    /// Pauses when playing, else [`Playback::play`].
    pub fn toggle(&mut self, scene: &SceneInfo, s: &mut ViewState) -> Option<String> {
        if self.playing {
            self.playing = false;
            None
        } else {
            self.play(scene, s)
        }
    }

    /// Steps `delta` frames: wraps when looping, else clamps with a note.
    pub fn step_frames(&self, scene: &SceneInfo, s: &mut ViewState, delta: i32) -> Option<String> {
        let n = scene.nt() as i64;
        if n == 0 {
            return None;
        }
        let want = i64::from(s.frame(scene)) + i64::from(delta);
        let got = if self.looping { want.rem_euclid(n) } else { want.clamp(0, n - 1) };
        s.set_frame(scene, got as u32);
        (!self.looping && got != want)
            .then(|| format!("step to frame {want} clamped to frame {got}"))
    }

    /// Makes the playback valid (speed in range, direction ±1), with a note per change.
    pub fn clamp(&mut self) -> Vec<String> {
        let mut notes = Vec::new();
        if !(self.speed.is_finite() && (MIN_SPEED..=MAX_SPEED).contains(&self.speed)) {
            let v =
                if self.speed.is_finite() { self.speed.clamp(MIN_SPEED, MAX_SPEED) } else { 1.0 };
            notes.push(format!("speed {} outside {MIN_SPEED}..={MAX_SPEED}; {v}", self.speed));
            self.speed = v;
        }
        if self.direction != 1 && self.direction != -1 {
            notes.push(format!("direction {} is not +1 or -1; +1", self.direction));
            self.direction = 1;
        }
        notes
    }
}

fn is_true(v: &bool) -> bool {
    *v
}

/// What a slice shows. Blending happens inside one shader (no coplanar quads).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SliceLayer {
    /// The wavefield display kind.
    #[default]
    Wave,
    /// Vs.
    Vs,
    /// The wave over Vs with weight `wave_opacity · s`.
    WaveOverVs {
        /// Wave opacity, 0..=1.
        wave_opacity: f32,
    },
    /// No data, a neutral grey (hill-shaded on a curvilinear store), to show the
    /// bare relief.
    Relief,
}

impl SliceLayer {
    /// Whether this is [`SliceLayer::Wave`].
    pub(crate) fn is_wave(&self) -> bool {
        matches!(self, SliceLayer::Wave)
    }
}

/// Declares [`Layers`] and [`LAYER_TABLE`] from one list of
/// `field = default, GUI label, GUI group, what it draws;`.
macro_rules! layers {
    ($($(#[$m:meta])* $name:ident = $default:literal, $label:literal, $group:ident, $kind:expr;)*) => {
        /// Layer visibility.
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields, default)]
        pub struct Layers {
            $($(#[$m])* pub $name: bool,)*
        }

        impl Default for Layers {
            fn default() -> Self {
                Layers { $($name: $default,)* }
            }
        }

        /// Every layer in field order, for the GUI's checkboxes.
        pub(crate) const LAYER_TABLE: &[LayerRow] = &[$(LayerRow {
            label: $label,
            group: LayerGroup::$group,
            kind: $kind,
            get: |l| l.$name,
            set: |l, v| l.$name = v,
        },)*];
    };
}

layers! {
    /// Free surface.
    surface = true, "surface", Scene, Drawn::Scene;
    /// Rupture mesh.
    rupture = true, "rupture", Scene, Drawn::Scene;
    /// Hypocentre star.
    hypocentre = true, "hypocentre", Scene, Drawn::Scene;
    /// Rupture isochrones.
    isochrones = false, "isochrones", Scene, Drawn::Scene;
    /// Domain box.
    domain_box = true, "box", Scene, Drawn::Scene;
    /// Compass overlay.
    compass = true, "compass", Scene, Drawn::Overlay;
    /// Colour bar overlay.
    colour_bar = true, "colour bar", Scene, Drawn::Overlay;
    /// Slice labels.
    labels = true, "labels", Scene, Drawn::Overlay;
    /// Town markers and labels.
    towns = true, "towns", Context, Drawn::Place(PlaceKind::Town);
    /// Seismic station markers and labels.
    stations = true, "stations", Context, Drawn::Place(PlaceKind::Station);
    /// Lake outlines.
    lakes = true, "lakes", Context, Drawn::Line(LineKind::Lake);
    /// Coastline.
    coast = true, "coast", Context, Drawn::Line(LineKind::Coast);
    /// Rivers.
    rivers = false, "rivers", Context, Drawn::Line(LineKind::River);
    /// Roads.
    roads = false, "roads", Context, Drawn::Line(LineKind::Road);
    /// Named basin outlines.
    basins = true, "basins", Context, Drawn::Line(LineKind::Basin);
    /// Light outlines of each grid's depth range (multi-grid stores only).
    grid_outlines = true, "grid outlines", Context, Drawn::Scene;
    /// The time label overlay (top-left).
    time_label = true, "time label", Scene, Drawn::Overlay;
}

/// What a layer draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Drawn {
    /// Something in the 3D scene.
    Scene,
    /// A 2D overlay painted over the frame.
    Overlay,
    /// A kind of context polyline.
    Line(LineKind),
    /// A kind of context place.
    Place(PlaceKind),
}

/// Which GUI panel a layer's checkbox is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayerGroup {
    /// The scene layers.
    Scene,
    /// The geographic context panel.
    Context,
}

/// One row of [`LAYER_TABLE`].
#[derive(Clone, Copy)]
pub(crate) struct LayerRow {
    /// Checkbox label.
    pub(crate) label: &'static str,
    /// Panel.
    pub(crate) group: LayerGroup,
    /// What it draws.
    pub(crate) kind: Drawn,
    /// The layer's value in a state.
    pub(crate) get: fn(&Layers) -> bool,
    /// Sets the layer.
    pub(crate) set: fn(&mut Layers, bool),
}

impl Layers {
    /// Whether any layer drawing `what` (by [`LAYER_TABLE`]) is on.
    pub(crate) fn any(&self, what: impl Fn(Drawn) -> bool) -> bool {
        LAYER_TABLE.iter().any(|r| what(r.kind) && (r.get)(self))
    }

    /// Whether any geographic context layer is on (the attribution is shown then).
    pub(crate) fn any_context(&self) -> bool {
        self.any(|d| matches!(d, Drawn::Line(_) | Drawn::Place(_)))
    }

    /// Whether any overlay is on (a context layer brings its attribution).
    pub(crate) fn any_overlay(&self) -> bool {
        self.any(|d| d != Drawn::Scene)
    }
}

/// Display kind and colour range. `None` fields mean "the store/kind default".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DisplayState {
    /// Display kind (`mag` or `peak_mag`).
    pub kind: DisplayKind,
    /// Scale; `None` = the kind's default (log).
    pub scale: Option<Scale>,
    /// Colour range top (m/s); `None` = `/display {kind}_vmax`.
    pub vmax: Option<f64>,
    /// Decades for log; `None` = 2.
    pub decades: Option<f64>,
    /// Whether the free surface uses `surface_{kind}_vmax` (default true).
    pub surface_own_range: bool,
    /// Vs colour range (m/s); `None` = `/material/vs` [p1, p99].
    pub(crate) vs_range_m_s: Option<[f64; 2]>,
    /// Slip colour range top (m); `None` = `/rupture` `slip_max_m`.
    pub(crate) slip_max_m: Option<f64>,
    /// What the block's faces show: the wavefield (default), Vs, or the wave over
    /// Vs. Faces that are not `wave` are drawn from the volume, not the surface dataset.
    /// Omitted from JSON while `wave`.
    #[serde(skip_serializing_if = "SliceLayer::is_wave")]
    pub face_layer: SliceLayer,
    /// hill-shading strength of the relief, 0..=1 (0 off; default
    /// [`DEFAULT_RELIEF_SHADING`]). Only curvilinear stores have relief to shade. Omitted
    /// from JSON while at the default.
    #[serde(skip_serializing_if = "is_default_relief_shading")]
    pub relief_shading: f32,
    /// how many context labels to place, 0..=2 (default 1 = up to
    /// [`CONTEXT_LABEL_CAP`] labels; the cap scales with it). Omitted from JSON while 1.
    #[serde(skip_serializing_if = "is_default_label_density")]
    pub label_density: f32,
}

/// default [`DisplayState::relief_shading`].
pub(crate) const DEFAULT_RELIEF_SHADING: f32 = 0.6;

fn is_default_relief_shading(v: &f32) -> bool {
    *v == DEFAULT_RELIEF_SHADING
}

/// default [`DisplayState::label_density`].
pub(crate) const DEFAULT_LABEL_DENSITY: f32 = 1.0;
/// most context labels shown at label density 1.
pub(crate) const CONTEXT_LABEL_CAP: usize = 40;

fn is_default_label_density(v: &f32) -> bool {
    *v == DEFAULT_LABEL_DENSITY
}

impl Default for DisplayState {
    /// `mag`, store defaults, surface own range on.
    fn default() -> Self {
        DisplayState {
            kind: DisplayKind::Mag,
            scale: None,
            vmax: None,
            decades: None,
            surface_own_range: true,
            vs_range_m_s: None,
            slip_max_m: None,
            face_layer: SliceLayer::Wave,
            relief_shading: DEFAULT_RELIEF_SHADING,
            label_density: DEFAULT_LABEL_DENSITY,
        }
    }
}

/// Which end of an axis a cut moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CutSide {
    /// The low-index face (the top face for `depth`).
    Lo,
    /// The high-index face.
    Hi,
}

/// Paths whose objects replace rather than merge (externally tagged enums whose variant
/// may change).
const REPLACE_PATHS: &[&[&str]] = &[&["camera", "projection"]];

/// Builds a state from partial JSON: [`ViewState::initial`], then the input-only `"view"`
/// key (`default|map|x|y|z`) applied to that camera, then the rest deep-merged over it
/// (objects merge, arrays and scalars replace), deserialized (unknown fields are an error)
/// and clamped. Returns the state and the clamp notes.
pub fn load(scene: &SceneInfo, json: Value) -> Result<(ViewState, Vec<String>), String> {
    let mut obj = match json {
        Value::Object(o) => o,
        Value::Null => serde_json::Map::new(),
        _ => return Err("the state must be a JSON object".into()),
    };
    let mut base = ViewState::initial(scene);
    if let Some(v) = obj.remove("view") {
        let preset: ViewPreset = serde_json::from_value(v).map_err(|e| format!("view: {e}"))?;
        base.set_view(scene, preset);
    }
    let mut merged = serde_json::to_value(&base).map_err(|e| e.to_string())?;
    merge(&mut merged, Value::Object(obj), &mut Vec::new());
    let mut s: ViewState = serde_json::from_value(merged).map_err(|e| e.to_string())?;
    let notes = s.clamp(scene);
    Ok((s, notes))
}

fn merge(base: &mut Value, over: Value, path: &mut Vec<String>) {
    let replace =
        REPLACE_PATHS.iter().any(|p| p.iter().copied().eq(path.iter().map(String::as_str)));
    match (base, over) {
        (Value::Object(b), Value::Object(o)) if !replace => {
            for (k, v) in o {
                path.push(k.clone());
                match b.get_mut(&k) {
                    Some(slot) => merge(slot, v, path),
                    None => {
                        b.insert(k, v);
                    }
                }
                path.pop();
            }
        }
        (b, o) => *b = o,
    }
}

/// Sets `dotted.path` (object keys, or array indices) in `v` to `value`, creating missing
/// object keys.
pub fn set_path(v: &mut Value, path: &str, value: Value) -> Result<(), String> {
    let mut cur = v;
    for part in path.split('.') {
        cur = match cur {
            Value::Object(o) => o.entry(part.to_string()).or_insert(Value::Null),
            Value::Array(a) => {
                let i: usize =
                    part.parse().map_err(|_| format!("{path}: {part:?} is not an index"))?;
                let n = a.len();
                a.get_mut(i).ok_or_else(|| format!("{path}: index {i} ≥ length {n}"))?
            }
            Value::Null => {
                *cur = Value::Object(serde_json::Map::new());
                let Value::Object(o) = cur else { unreachable!() };
                o.entry(part.to_string()).or_insert(Value::Null)
            }
            _ => return Err(format!("{path}: {part:?} is inside a value that is not an object")),
        };
    }
    *cur = value;
    Ok(())
}

/// `[north (X, i), east (Y, j), depth (Z, k)]`: the axes in cut-index order.
const AXES: [(Axis, &str); 3] =
    [(Axis::X, "north_km"), (Axis::Y, "east_km"), (Axis::Z, "depth_km")];

impl ViewState {
    /// The initial view of a scene: the first frame, the camera framing the domain from
    /// the south-west, the uncut block, no free slices, default layers (rupture layers
    /// off without a rupture) and display.
    pub fn initial(scene: &SceneInfo) -> ViewState {
        let mut s = ViewState {
            time_s: frame_time_short(scene, 0),
            camera: initial_camera(scene),
            ..ViewState::default()
        };
        let l = &mut s.layers;
        rupture_layers_off(
            scene,
            [&mut l.rupture, &mut l.hypocentre, &mut l.isochrones],
            &mut vec![],
        );
        s
    }

    /// Replaces the camera with a named view of the current one (keeps the vertical
    /// exaggeration), as the `"view"` key does.
    pub fn set_view(&mut self, scene: &SceneInfo, view: ViewPreset) {
        self.camera = view_camera(scene, &self.camera, view);
    }

    /// The cuts of axis `a` (cut-index order).
    fn cut(&self, a: usize) -> [Option<f64>; 2] {
        match a {
            0 => self.cuts.north_km,
            1 => self.cuts.east_km,
            _ => self.cuts.depth_km,
        }
    }

    fn cut_mut(&mut self, a: usize) -> &mut [Option<f64>; 2] {
        match a {
            0 => &mut self.cuts.north_km,
            1 => &mut self.cuts.east_km,
            _ => &mut self.cuts.depth_km,
        }
    }

    /// The frame of `time_s` (0 without frames).
    pub fn frame(&self, scene: &SceneInfo) -> u32 {
        frame_of_time(scene, self.time_s).map_or(0, |s| s.index)
    }

    /// The cuts as level-0 node indices `[lo, hi]` along `[i, j, k]`.
    pub fn cut_indices(&self, scene: &SceneInfo) -> [[u32; 2]; 3] {
        [0, 1, 2].map(|a| {
            let last = scene.grid.shape[a].saturating_sub(1) as u32;
            let [lo, hi] = self.cut(a);
            let at = |km: Option<f64>, end: u32| {
                km.and_then(|p| index_from_user(scene, AXES[a].0, p)).map_or(end, |s| s.index)
            };
            [at(lo, 0), at(hi, last)]
        })
    }

    /// Makes the state valid for `scene`, returning a note per change. Never fails.
    pub fn clamp(&mut self, scene: &SceneInfo) -> Vec<String> {
        let mut notes = Vec::new();

        // time: the frame's time in its short decimal form; asking for that form (or the
        // exact stored time) is not worth a note, anything else that moved is.
        let asked = self.time_s;
        let (frame, clamped) =
            frame_of_time(scene, asked).map_or((0, true), |sn| (sn.index, sn.clamped));
        let t = frame_time_short(scene, frame);
        if t != asked {
            if clamped || asked != frame_time(scene, frame) {
                notes.push(format!("time_s {asked} snapped to frame {frame} ({t} s)"));
            }
            self.time_s = t;
        }

        clamp_camera(scene, &mut self.camera, &mut notes);

        // cuts
        for (a, &(axis, name)) in AXES.iter().enumerate() {
            let last = scene.grid.shape[a].saturating_sub(1) as u32;
            let old = self.cut(a);
            let mut idx = [0, last];
            for e in 0..2 {
                let Some(km) = old[e] else { continue };
                match index_from_user(scene, axis, km) {
                    Some(sn) => idx[e] = sn.index,
                    None => notes.push(format!("cuts.{name}[{e}] {km} is not finite; reset")),
                }
            }
            if idx[0] > idx[1] {
                notes.push(format!("cuts.{name}: lo is past hi; swapped"));
                idx.swap(0, 1);
            }
            let ends = [0, last];
            let new =
                [0, 1].map(|e| (idx[e] != ends[e]).then(|| user_position_km(scene, axis, idx[e])));
            for e in 0..2 {
                if new[e] != old[e] && old[e].is_some_and(f64::is_finite) {
                    let to = new[e].map_or("the block's end".into(), |v| format!("{v} km"));
                    notes.push(format!(
                        "cuts.{name}[{e}] {} km snapped to {to}",
                        old[e].unwrap_or(0.0)
                    ));
                }
            }
            *self.cut_mut(a) = new;
        }

        // slices
        let mut kept = Vec::with_capacity(self.slices.len());
        for (n, mut s) in std::mem::take(&mut self.slices).into_iter().enumerate() {
            let given: Vec<(Axis, &str, f64)> = [
                (Axis::Z, "depth_km", s.depth_km),
                (Axis::X, "north_km", s.north_km),
                (Axis::Y, "east_km", s.east_km),
            ]
            .into_iter()
            .filter_map(|(a, w, v)| v.map(|v| (a, w, v)))
            .collect();
            let [(axis, name, km)] = given[..] else {
                notes.push(format!(
                    "slices[{n}] needs exactly one of depth_km, north_km, east_km; dropped"
                ));
                continue;
            };
            let Some(sn) = index_from_user(scene, axis, km) else {
                notes.push(format!("slices[{n}].{name} {km} is not finite; dropped"));
                continue;
            };
            let got = user_position_km(scene, axis, sn.index);
            if got != km {
                notes.push(format!("slices[{n}].{name} {km} km snapped to {got} km"));
            }
            *match axis {
                Axis::Z => &mut s.depth_km,
                Axis::X => &mut s.north_km,
                Axis::Y => &mut s.east_km,
            } = Some(got);
            if !layer_ok(&s.layer) {
                notes.push(format!("slices[{n}].layer {:?} is invalid; wave", s.layer));
                s.layer = SliceLayer::Wave;
            }
            kept.push(s);
        }
        self.slices = kept;

        let l = &mut self.layers;
        rupture_layers_off(
            scene,
            [&mut l.rupture, &mut l.hypocentre, &mut l.isochrones],
            &mut notes,
        );
        clamp_display(&mut self.display, &mut notes);
        notes
    }

    /// Sets the time to frame `frame`'s (clamped to the last frame).
    pub fn set_frame(&mut self, scene: &SceneInfo, frame: u32) {
        self.time_s = frame_time_short(scene, frame.min(scene.nt().saturating_sub(1) as u32));
    }

    /// Re-centres the camera on the domain, keeping the viewing direction.
    pub(crate) fn frame_all(&mut self, scene: &SceneInfo) {
        frame_all(scene, &mut self.camera);
    }

    /// The uncut block.
    pub fn reset_cuts(&mut self) {
        self.cuts = Cuts::default();
    }

    /// Back to the store's display defaults, keeping the kind shown.
    pub(crate) fn reset_display(&mut self) {
        self.display = DisplayState { kind: self.display.kind, ..DisplayState::default() };
    }

    /// Adds a visible wave slice normal to `axis` at the node nearest `km` (clamped to the
    /// grid with a note).
    pub fn add_slice(&mut self, scene: &SceneInfo, axis: Axis, km: f64) -> Option<String> {
        let (index, note) = place_axis(scene, axis, km)?;
        self.slices.push(Slice::at(scene, axis, index));
        note
    }

    /// Moves slice `n` along its normal to the node nearest `km`.
    pub(crate) fn move_slice(&mut self, scene: &SceneInfo, n: usize, km: f64) -> Option<String> {
        let s = self.slices.get_mut(n)?;
        let (axis, _) = s.axis_km()?;
        let (index, note) = place_axis(scene, axis, km)?;
        *s.position_mut(axis) = Some(user_position_km(scene, axis, index));
        note
    }

    /// Moves the `side` face of the block on `axis` to the node nearest `km`; it cannot
    /// pass the other face (clamped with a note).
    pub fn set_cut(
        &mut self,
        scene: &SceneInfo,
        axis: Axis,
        side: CutSide,
        km: f64,
    ) -> Option<String> {
        let (index, note) = place_axis(scene, axis, km)?;
        self.set_cut_index(scene, axis, side, index).or(note)
    }

    /// [`ViewState::set_cut`] by level-0 node index.
    pub fn set_cut_index(
        &mut self,
        scene: &SceneInfo,
        axis: Axis,
        side: CutSide,
        index: u32,
    ) -> Option<String> {
        let a = cut_axis(axis);
        let [lo, hi] = self.cut_indices(scene)[a];
        let last = scene.grid.shape[a].saturating_sub(1) as u32;
        let want = index.min(last);
        let (e, got) = match side {
            CutSide::Lo => (0, want.min(hi)),
            CutSide::Hi => (1, want.max(lo)),
        };
        let end = [0, last][e];
        self.cut_mut(a)[e] = (got != end).then(|| user_position_km(scene, axis, got));
        (got != want).then(|| {
            format!(
                "{} cut {side:?}: index {want} would pass the other face; clamped to {got}",
                words(axis)
            )
        })
    }
}

/// The index of `axis` in cut order (`[i, j, k]`).
fn cut_axis(axis: Axis) -> usize {
    AXES.iter().position(|&(a, _)| a == axis).unwrap_or(2)
}

/// Frame `frame`'s time, written with the fewest decimals (up to 9) that differ from the
/// stored time by float noise only (1e-6 relative) and snap back to the same frame, so
/// 15.000000223 on a 0.1 s store reads 15.0.
fn frame_time_short(scene: &SceneInfo, frame: u32) -> f64 {
    let exact = frame_time(scene, frame);
    let tol = 1e-6 * exact.abs().max(1.0);
    (0..=9)
        .filter_map(|d| format!("{exact:.d$}").parse::<f64>().ok())
        .find(|r| {
            (r - exact).abs() <= tol && frame_of_time(scene, *r).is_some_and(|s| s.index == frame)
        })
        .unwrap_or(exact)
}

/// The node index nearest a user position along `axis`, with a note when it was clamped
/// to the grid; `None` for a non-finite position.
fn place_axis(scene: &SceneInfo, axis: Axis, km: f64) -> Option<(u32, Option<String>)> {
    let sn = index_from_user(scene, axis, km)?;
    let note = sn.clamped.then(|| {
        let got = user_position_km(scene, axis, sn.index);
        format!(
            "{} slice: {km} km is outside the grid; clamped to {got} km (index {})",
            words(axis),
            sn.index
        )
    });
    Some((sn.index, note))
}

/// Framing leaves this factor of margin around the domain's bounding sphere.
pub(crate) const FRAME_MARGIN: f64 = 1.1;
/// Pitch limit; larger values clamp with a note. Exactly ±90° is allowed, so a map view is
/// truly top-down (the camera basis stays defined there).
pub(crate) const MAX_PITCH_DEG: f64 = 90.0;

/// A named camera: `"default"`, `"map"` (orthographic, straight down, map north up), or
/// along an axis: `"x"` looks along grid east (from the west), `"y"` along grid north
/// (from the south), `"z"` straight down with grid north up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum ViewPreset {
    Map,
    Default,
    X,
    Y,
    Z,
}

/// Whether a slice layer's values are valid (wave opacity in [0, 1]).
pub(crate) fn layer_ok(l: &SliceLayer) -> bool {
    match *l {
        SliceLayer::WaveOverVs { wave_opacity } => (0.0..=1.0).contains(&wave_opacity),
        _ => true,
    }
}

/// Turns the rupture layers off on a store without a rupture, with a note per layer.
pub(crate) fn rupture_layers_off(
    scene: &SceneInfo,
    flags: [&mut bool; 3],
    notes: &mut Vec<String>,
) {
    if scene.rupture.is_some() {
        return;
    }
    for (name, f) in ["rupture", "hypocentre", "isochrones"].into_iter().zip(flags) {
        if *f {
            *f = false;
            notes.push(format!("the store has no rupture: layers.{name} turned off"));
        }
    }
}

/// Resets invalid display values to their defaults, with a note each.
pub(crate) fn clamp_display(d: &mut DisplayState, notes: &mut Vec<String>) {
    for (name, v) in
        [("vmax", &mut d.vmax), ("decades", &mut d.decades), ("slip_max_m", &mut d.slip_max_m)]
    {
        if let Some(x) = *v
            && !(x.is_finite() && x > 0.0)
        {
            notes.push(format!("display.{name} {x} must be > 0; default"));
            *v = None;
        }
    }
    if let Some([lo, hi]) = d.vs_range_m_s
        && !(lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi)
    {
        notes.push(format!("display.vs_range_m_s [{lo}, {hi}] needs 0 < lo < hi; default"));
        d.vs_range_m_s = None;
    }
    if !layer_ok(&d.face_layer) {
        notes.push(format!("display.face_layer {:?} is invalid; wave", d.face_layer));
        d.face_layer = SliceLayer::Wave;
    }
    if !(0.0..=1.0).contains(&d.relief_shading) {
        notes.push(format!("display.relief_shading {} outside [0, 1]; default", d.relief_shading));
        d.relief_shading = DEFAULT_RELIEF_SHADING;
    }
    if !(0.0..=2.0).contains(&d.label_density) {
        notes.push(format!("display.label_density {} outside [0, 2]; default", d.label_density));
        d.label_density = DEFAULT_LABEL_DENSITY;
    }
}

/// A valid camera: yaw in [0, 360), pitch clamped to ±90°; non-finite values, distance ≤ 0,
/// field of view outside (0, 180), orthographic height ≤ 0 and vertical exaggeration ≤ 0
/// reset to the initial camera's. The target is free (panning may leave the box).
pub(crate) fn clamp_camera(scene: &SceneInfo, c: &mut Camera, notes: &mut Vec<String>) {
    let init = initial_camera(scene);
    if !c.target_km.iter().all(|x| x.is_finite()) {
        notes.push(format!("camera.target_km {:?} is not finite; reset", c.target_km));
        c.target_km = init.target_km;
    }
    // Yaw wraps silently (orbiting past north is not worth a note).
    c.yaw_deg = if c.yaw_deg.is_finite() { c.yaw_deg.rem_euclid(360.0) } else { init.yaw_deg };
    let pitch = if c.pitch_deg.is_finite() {
        c.pitch_deg.clamp(-MAX_PITCH_DEG, MAX_PITCH_DEG)
    } else {
        init.pitch_deg
    };
    if pitch != c.pitch_deg {
        notes.push(format!("camera.pitch_deg {} → {pitch}", c.pitch_deg));
        c.pitch_deg = pitch;
    }
    if !(c.distance_km.is_finite() && c.distance_km > 0.0) {
        notes.push(format!("camera.distance_km {} must be > 0; reset", c.distance_km));
        c.distance_km = init.distance_km;
    }
    let projection_ok = match c.projection {
        Projection::Perspective { fov_y_deg: f } => f.is_finite() && f > 0.0 && f < 180.0,
        Projection::Orthographic { height_km: h } => h.is_finite() && h > 0.0,
    };
    if !projection_ok {
        notes.push(format!("camera.projection {:?} is invalid; reset", c.projection));
        c.projection = init.projection;
    }
    let ve = c.vertical_exaggeration;
    if !(ve.is_finite() && ve > 0.0) {
        notes.push(format!("camera.vertical_exaggeration {ve} must be > 0; reset"));
        c.vertical_exaggeration = init.vertical_exaggeration;
    }
}

/// Re-centres the camera on the domain and sets the distance (or orthographic height) so
/// the domain's bounding sphere fits, keeping the viewing direction.
pub(crate) fn frame_all(scene: &SceneInfo, c: &mut Camera) {
    let r = domain_radius_km(scene) * FRAME_MARGIN;
    c.target_km = domain_centre_km(scene);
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

/// The camera of a named view, keeping the vertical exaggeration (and the field of view
/// of a perspective camera), framed on the domain.
/// Map view: at pitch 90° the screen's up is (−sin yaw, −cos yaw, 0) and map north is
/// (−sin az, cos az, 0), so yaw = 180° − azimuth puts north up and east right.
pub(crate) fn view_camera(scene: &SceneInfo, current: &Camera, view: ViewPreset) -> Camera {
    let fov_y_deg = match current.projection {
        Projection::Perspective { fov_y_deg } => fov_y_deg,
        Projection::Orthographic { .. } => crate::camera::DEFAULT_FOV_Y_DEG,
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

/// The initial camera: framing the domain from the south-west at pitch 35°.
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

// The snapping helpers `clamp` uses (DESIGN.md §3): km ↔ level-0 index (multi-grid aware,
// with the clamp flag the notes report), axis names and the axis ↔ world mapping, the
// domain box, and time ↔ frame.

/// The kind of an axis plane, for notes and labels: "depth", "E–W" (fixed i), "N–S".
pub(crate) fn words(axis: Axis) -> &'static str {
    match axis {
        Axis::Z => "depth",
        Axis::X => "E–W",
        Axis::Y => "N–S",
    }
}

/// What an axis plane's user position means (§3).
pub(crate) fn axis_meaning(axis: Axis) -> &'static str {
    match axis {
        Axis::X => "grid north",
        Axis::Y => "grid east",
        Axis::Z => "depth",
    }
}

/// World component along an axis plane's normal: X (fixed i) is world Y, Y (fixed j) is
/// world X, Z is world Z.
pub(crate) fn world_component(axis: Axis) -> usize {
    match axis {
        Axis::X => 1,
        Axis::Y => 0,
        Axis::Z => 2,
    }
}

/// The user position (km: grid north, grid east, or depth positive down) of a world point
/// along an axis.
pub fn user_position_of(axis: Axis, p: glam::DVec3) -> f64 {
    let v = p[world_component(axis)];
    if axis == Axis::Z { -v } else { v }
}

/// A world point whose coordinate along `axis` is the user position.
fn world_at(axis: Axis, position_km: f64) -> [f64; 3] {
    let mut p = [0.0; 3];
    p[world_component(axis)] = if axis == Axis::Z { -position_km } else { position_km };
    p
}

/// Result of snapping a coordinate to a node index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snapped {
    /// The clamped index.
    pub index: u32,
    /// Whether the rounded index was outside `[0, n − 1]`.
    pub(crate) clamped: bool,
}

/// Whether svs-store's clamped index differs from the unclamped `floor(u + 0.5)`.
fn was_clamped(u: f64, index: usize) -> bool {
    (u + 0.5).floor() != index as f64
}

/// User position (km) of an axis plane (svs-store `user_position_km` at level 0).
///
/// Uses the checked `try_user_position_km`. Clamped states only ever hold clamped
/// indices, so the unchecked fallback (svs-store's linear extrapolation) is unreachable
/// from them; it exists so this function stays total.
pub(crate) fn user_position_km(scene: &SceneInfo, axis: Axis, index: u32) -> f64 {
    let i = index as usize;
    // A multi-grid scene's k is the stacked scene layer; its depth is the owning
    // grid's (mean) layer depth.
    if scene.multi_grid() && axis == Axis::Z {
        let k = i.min(scene.grid.shape[2].saturating_sub(1));
        return svs_store::stack::depth_of_scene_k(&scene.grids, k) / 1000.0;
    }
    scene
        .grid
        .try_user_position_km(axis, i)
        .unwrap_or_else(|_| scene.grid.user_position_km(axis, i))
}

/// Index of the plane nearest a user position (svs-store `index_from_user` at level 0),
/// with the clamp flag; `None` for non-finite input.
pub(crate) fn index_from_user(scene: &SceneInfo, axis: Axis, position_km: f64) -> Option<Snapped> {
    // A depth snaps to the nearest layer of the grid that owns it.
    if scene.multi_grid() && axis == Axis::Z {
        if !position_km.is_finite() {
            return None;
        }
        let z = position_km * 1000.0;
        let grids = &scene.grids;
        let k = svs_store::stack::scene_k_of_depth(grids, z);
        let last = grids.last().expect("grids");
        let bottom = last.layer_depth_m.last().copied().unwrap_or(0.0);
        let half = |g: &svs_store::GridInfo| 0.5 * g.h_m();
        let clamped = z < grids[0].layer_depth_m[0] - half(&grids[0]) || z > bottom + half(last);
        return Some(Snapped { index: k as u32, clamped });
    }
    let index = scene.grid.index_from_user(axis, position_km).ok()?;
    let u = scene.grid.fractional_index(axis, world_at(axis, position_km));
    Some(Snapped { index: index as u32, clamped: was_clamped(u, index) })
}

/// World bounding box of the level-0 nodes, (min, max) km.
pub(crate) fn domain_box_km(scene: &SceneInfo) -> ([f64; 3], [f64; 3]) {
    let last = scene.grid.shape.map(|n| n.saturating_sub(1) as u32);
    let (lo, hi) = crate::render::geom::node_box_km(&scene.grid, [0, 1, 2].map(|a| [0, last[a]]));
    (lo.to_array(), hi.to_array())
}

/// Centre of the domain box (km).
pub(crate) fn domain_centre_km(scene: &SceneInfo) -> [f64; 3] {
    let (lo, hi) = domain_box_km(scene);
    [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]
}

/// Half the diagonal of the domain box (km); at least 1 m so framing never divides by 0.
pub(crate) fn domain_radius_km(scene: &SceneInfo) -> f64 {
    let (lo, hi) = domain_box_km(scene);
    let d2: f64 = (0..3).map(|d| (hi[d] - lo[d]).powi(2)).sum();
    (0.5 * d2.sqrt()).max(1e-3)
}

/// `floor(u + 0.5)` clamped to `[0, n − 1]`, with the clamp flag.
fn snap_u(u: f64, n: usize) -> Option<Snapped> {
    if !u.is_finite() {
        return None;
    }
    let r = (u + 0.5).floor();
    let c = r.clamp(0.0, n.saturating_sub(1) as f64);
    Some(Snapped { index: c as u32, clamped: c != r })
}

/// Frame of a time ( floor(u + 0.5) on the frame index), clamped. `None` for a
/// non-finite time or a scene without frames.
///
/// Frames are uniform (t_n = t_first + n·dt), so u = (t − t_0)/dt with
/// dt = (t_last − t_0)/(nt − 1). With one frame every time maps to it.
pub fn frame_of_time(scene: &SceneInfo, time_s: f64) -> Option<Snapped> {
    let ft = &scene.frame_times_s;
    if !time_s.is_finite() || ft.is_empty() {
        return None;
    }
    if ft.len() == 1 {
        return Some(Snapped { index: 0, clamped: time_s != ft[0] });
    }
    let dt = (ft[ft.len() - 1] - ft[0]) / (ft.len() - 1) as f64;
    snap_u((time_s - ft[0]) / dt, ft.len())
}

/// Time of a frame (s); 0 for a scene without frames.
pub(crate) fn frame_time(scene: &SceneInfo, frame: u32) -> f64 {
    scene.frame_times_s.get(frame as usize).copied().unwrap_or(0.0)
}
