//! The view state in km and seconds: what `svs render --state` reads and `--print-state`
//! writes.
//!
//! Positions are in the store's units, so numbers read with Python go straight in:
//! `north_km` is world Y (grid north, the i axis), `east_km` is world X (the j axis),
//! `depth_km` is positive down (−world Z, the k axis), `camera.target_km` is world km and
//! `time_s` is on the `/time/frame_s` clock. In `cuts`, `null` is that end of the block.
//!
//! [`load`] builds a state from partial JSON (defaults, then the input-only `"view"` key,
//! then a deep merge, then [`ViewState::clamp`]). `clamp` never fails: it snaps every km
//! value to its node's km with the reducer's own [`geom::index_from_user`] and
//! [`geom::user_position_km`], so `km → index → km` is exact and exported states
//! reproduce, and it reports each change as a note.
//!
//! [`ViewState::to_view_state`] converts to the session's index-based
//! [`crate::ViewState`] (temporary, until the engine reads this state directly).

use crate::command::ViewPreset;
use crate::geom;
use crate::reduce::{MAX_PITCH_DEG, initial_camera, view_camera};
use crate::state::{
    self, BlockState, DEFAULT_LABEL_DENSITY, DEFAULT_RELIEF_SHADING, DisplayState, FIRST_ID,
    Orientation, SliceLayer,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use svs_core::{Axis, Camera, Projection, SceneInfo};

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
    /// Free slices.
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

fn is_true(v: &bool) -> bool {
    *v
}

/// Declares [`Layers`] from the session's layer fields plus `time_label`.
macro_rules! spec_layers {
    ($($name:ident),* $(,)?) => {
        /// Layer visibility: the session's [`state::Layers`] plus `time_label` (the time
        /// overlay). Defaults as there; `time_label` defaults to true.
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields, default)]
        #[allow(missing_docs)]
        pub struct Layers {
            $(pub $name: bool,)*
            pub time_label: bool,
        }

        impl Layers {
            /// The session's layers (without `time_label`).
            pub fn to_state(&self) -> state::Layers {
                state::Layers { $($name: self.$name,)* }
            }

            fn from_state(l: &state::Layers) -> Layers {
                Layers { $($name: l.$name,)* time_label: true }
            }
        }
    };
}

spec_layers!(
    surface,
    rupture,
    hypocentre,
    isochrones,
    domain_box,
    compass,
    colour_bar,
    labels,
    towns,
    stations,
    lakes,
    coast,
    rivers,
    roads,
    basins,
    grid_outlines,
);

impl Default for Layers {
    fn default() -> Self {
        Layers::from_state(&state::Layers::default())
    }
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
            time_s: geom::frame_time(scene, 0),
            camera: initial_camera(scene),
            ..ViewState::default()
        };
        if scene.rupture.is_none() {
            s.layers.rupture = false;
            s.layers.hypocentre = false;
            s.layers.isochrones = false;
        }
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
        geom::frame_of_time(scene, self.time_s).map_or(0, |s| s.index)
    }

    /// The cuts as level-0 node indices `[lo, hi]` along `[i, j, k]`.
    pub fn cut_indices(&self, scene: &SceneInfo) -> [[u32; 2]; 3] {
        [0, 1, 2].map(|a| {
            let last = geom::n_nodes(scene, a).saturating_sub(1) as u32;
            let [lo, hi] = self.cut(a);
            let at = |km: Option<f64>, end: u32| {
                km.and_then(|p| geom::index_from_user(scene, AXES[a].0, p)).map_or(end, |s| s.index)
            };
            [at(lo, 0), at(hi, last)]
        })
    }

    /// Makes the state valid for `scene`, returning a note per change. Never fails.
    pub fn clamp(&mut self, scene: &SceneInfo) -> Vec<String> {
        let mut notes = Vec::new();
        let mut note = |m: String| notes.push(m);

        // time
        let t = match geom::frame_of_time(scene, self.time_s) {
            Some(sn) => geom::frame_time(scene, sn.index),
            None => geom::frame_time(scene, 0),
        };
        if t != self.time_s {
            note(format!("time_s {} snapped to frame {} ({t} s)", self.time_s, self.frame(scene)));
            self.time_s = t;
        }

        // camera
        let init = initial_camera(scene);
        let c = &mut self.camera;
        if !c.target_km.iter().all(|x| x.is_finite()) {
            note(format!("camera.target_km {:?} is not finite; reset", c.target_km));
            c.target_km = init.target_km;
        }
        let yaw = if c.yaw_deg.is_finite() { c.yaw_deg.rem_euclid(360.0) } else { init.yaw_deg };
        if yaw != c.yaw_deg {
            note(format!("camera.yaw_deg {} → {yaw}", c.yaw_deg));
            c.yaw_deg = yaw;
        }
        let pitch = if c.pitch_deg.is_finite() {
            c.pitch_deg.clamp(-MAX_PITCH_DEG, MAX_PITCH_DEG)
        } else {
            init.pitch_deg
        };
        if pitch != c.pitch_deg {
            note(format!("camera.pitch_deg {} → {pitch}", c.pitch_deg));
            c.pitch_deg = pitch;
        }
        if !(c.distance_km.is_finite() && c.distance_km > 0.0) {
            note(format!("camera.distance_km {} must be > 0; reset", c.distance_km));
            c.distance_km = init.distance_km;
        }
        let projection_ok = match c.projection {
            Projection::Perspective { fov_y_deg: f } => f.is_finite() && f > 0.0 && f < 180.0,
            Projection::Orthographic { height_km: h } => h.is_finite() && h > 0.0,
        };
        if !projection_ok {
            note(format!("camera.projection {:?} is invalid; reset", c.projection));
            c.projection = init.projection;
        }
        let ve = c.vertical_exaggeration;
        if !(ve.is_finite() && ve > 0.0) {
            note(format!("camera.vertical_exaggeration {ve} must be > 0; reset"));
            c.vertical_exaggeration = init.vertical_exaggeration;
        }

        // cuts
        for (a, &(axis, name)) in AXES.iter().enumerate() {
            let last = geom::n_nodes(scene, a).saturating_sub(1) as u32;
            let old = self.cut(a);
            let mut idx = [0, last];
            for e in 0..2 {
                let Some(km) = old[e] else { continue };
                match geom::index_from_user(scene, axis, km) {
                    Some(sn) => idx[e] = sn.index,
                    None => note(format!("cuts.{name}[{e}] {km} is not finite; reset")),
                }
            }
            if idx[0] > idx[1] {
                note(format!("cuts.{name}: lo is past hi; swapped"));
                idx.swap(0, 1);
            }
            let ends = [0, last];
            let new = [0, 1]
                .map(|e| (idx[e] != ends[e]).then(|| geom::user_position_km(scene, axis, idx[e])));
            for e in 0..2 {
                if new[e] != old[e] && old[e].is_some_and(f64::is_finite) {
                    let to = new[e].map_or("the block's end".into(), |v| format!("{v} km"));
                    note(format!("cuts.{name}[{e}] {} km snapped to {to}", old[e].unwrap_or(0.0)));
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
                note(format!(
                    "slices[{n}] needs exactly one of depth_km, north_km, east_km; dropped"
                ));
                continue;
            };
            let Some(sn) = geom::index_from_user(scene, axis, km) else {
                note(format!("slices[{n}].{name} {km} is not finite; dropped"));
                continue;
            };
            let got = geom::user_position_km(scene, axis, sn.index);
            if got != km {
                note(format!("slices[{n}].{name} {km} km snapped to {got} km"));
            }
            *match axis {
                Axis::Z => &mut s.depth_km,
                Axis::X => &mut s.north_km,
                Axis::Y => &mut s.east_km,
            } = Some(got);
            if !layer_ok(&s.layer) {
                note(format!("slices[{n}].layer {:?} is invalid; wave", s.layer));
                s.layer = SliceLayer::Wave;
            }
            kept.push(s);
        }
        self.slices = kept;

        // layers
        if scene.rupture.is_none() {
            let l = &mut self.layers;
            for (name, f) in [
                ("rupture", &mut l.rupture),
                ("hypocentre", &mut l.hypocentre),
                ("isochrones", &mut l.isochrones),
            ] {
                if *f {
                    *f = false;
                    note(format!("the store has no rupture: layers.{name} turned off"));
                }
            }
        }

        // display
        let d = &mut self.display;
        for (name, v) in
            [("vmax", &mut d.vmax), ("decades", &mut d.decades), ("slip_max_m", &mut d.slip_max_m)]
        {
            if let Some(x) = *v
                && !(x.is_finite() && x > 0.0)
            {
                note(format!("display.{name} {x} must be > 0; default"));
                *v = None;
            }
        }
        if let Some([lo, hi]) = d.vs_range_m_s
            && !(lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi)
        {
            note(format!("display.vs_range_m_s [{lo}, {hi}] needs 0 < lo < hi; default"));
            d.vs_range_m_s = None;
        }
        if !layer_ok(&d.face_layer) {
            note(format!("display.face_layer {:?} is invalid; wave", d.face_layer));
            d.face_layer = SliceLayer::Wave;
        }
        if !(0.0..=1.0).contains(&d.relief_shading) {
            note(format!("display.relief_shading {} outside [0, 1]; default", d.relief_shading));
            d.relief_shading = DEFAULT_RELIEF_SHADING;
        }
        if !(0.0..=2.0).contains(&d.label_density) {
            note(format!("display.label_density {} outside [0, 2]; default", d.label_density));
            d.label_density = DEFAULT_LABEL_DENSITY;
        }
        notes
    }

    /// The session's index-based state for this view (temporary, for the current engine).
    /// `layers.time_label` has no counterpart there; the caller passes it as an overlay
    /// flag.
    pub fn to_view_state(&self, scene: &SceneInfo) -> state::ViewState {
        let mut v = state::ViewState::initial(scene);
        v.time.frame = self.frame(scene);
        v.time.time_s = geom::frame_time(scene, v.time.frame);
        v.camera = self.camera.clone();
        v.block = BlockState { cuts: self.cut_indices(scene) };
        v.layers = self.layers.to_state();
        v.display = self.display.clone();
        v.slices = self
            .slices
            .iter()
            .filter_map(|s| s.axis_index(scene).map(|ai| (s, ai)))
            .zip(FIRST_ID..)
            .map(|((s, (axis, index)), id)| state::Slice {
                id,
                orientation: Orientation::at(axis, index),
                visible: s.visible,
                layer: s.layer,
                label: s.label.clone(),
            })
            .collect();
        v.next_slice_id = FIRST_ID + v.slices.len() as u32;
        v
    }
}

impl Slice {
    /// Normal axis and level-0 node index; `None` unless exactly one position is given
    /// and it is finite.
    pub fn axis_index(&self, scene: &SceneInfo) -> Option<(Axis, u32)> {
        let mut it = [(Axis::Z, self.depth_km), (Axis::X, self.north_km), (Axis::Y, self.east_km)]
            .into_iter()
            .filter_map(|(a, v)| v.map(|v| (a, v)));
        let (axis, km) = it.next()?;
        if it.next().is_some() {
            return None;
        }
        geom::index_from_user(scene, axis, km).map(|s| (axis, s.index))
    }
}

fn layer_ok(l: &SliceLayer) -> bool {
    match *l {
        SliceLayer::WaveOverVs { wave_opacity } => (0.0..=1.0).contains(&wave_opacity),
        _ => true,
    }
}
