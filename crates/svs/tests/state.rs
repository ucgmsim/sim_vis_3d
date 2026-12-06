//! The km/seconds view state (`svs::state`): merge, clamp, its edits and playback, on the analytic scenes and both fixture stores.

mod common;

use common::{coarse_scene, scene};
use proptest::prelude::*;
use serde_json::{Value, json};
use std::sync::LazyLock;
use svs::camera::Projection;
use svs::state::ViewPreset;
use svs::state::{self as spec, ViewState as Spec};
use svs::state::{CutSide, DisplayState, Playback, Slice, SliceLayer};
use svs_store::{Axis, SceneInfo};

static SCENES: LazyLock<Vec<(&'static str, SceneInfo)>> = LazyLock::new(|| {
    vec![
        ("analytic", scene()),
        ("coarse", coarse_scene()),
        ("fake_single", (**common::single_store().scene()).clone()),
        ("fake_multigrid", (**common::multigrid_store().scene()).clone()),
    ]
});

fn scenes() -> &'static [(&'static str, SceneInfo)] {
    &SCENES
}

fn load(scene: &SceneInfo, v: Value) -> (Spec, Vec<String>) {
    spec::load(scene, v).unwrap_or_else(|e| panic!("load refused: {e}"))
}

/// `(axis, field)` for each slice axis.
const AXES: [(Axis, &str); 3] =
    [(Axis::Z, "depth_km"), (Axis::X, "north_km"), (Axis::Y, "east_km")];

/// A km along an axis: `(at_node, f)` is the node at fraction `f` of the axis, else the
/// position at fraction `f` of a range from two cells before the grid to two past it.
type Pos = (bool, f64);

fn km_of(sc: &SceneInfo, axis: Axis, (at_node, f): Pos) -> f64 {
    let n = sc.grid.shape[axis.index()];
    if at_node {
        let index = (f.clamp(0.0, 1.0) * (n - 1) as f64).round() as u32;
        let s = Slice::at(sc, axis, index);
        return s.depth_km.or(s.north_km).or(s.east_km).unwrap();
    }
    let h = sc.grid.h_m[axis.index()] / 1000.0;
    let top = if sc.multi_grid() && axis == Axis::Z {
        sc.grids.last().unwrap().layer_depth_m.last().unwrap() / 1000.0
    } else {
        n as f64 * h
    };
    -2.0 * h + (top + 4.0 * h) * f
}

/// Raw choices for one partial view state; [`partial_state`] turns them into JSON.
#[derive(Debug, Clone)]
struct Raw {
    scene: usize,
    time: Option<(bool, f64)>,
    cuts: [Option<[Option<Pos>; 2]>; 3],
    slices: Vec<(usize, Pos)>,
    view: Option<usize>,
    camera: (Option<f64>, Option<f64>, Option<f64>, Option<f64>),
    rupture: Option<bool>,
    vmax: Option<f64>,
    label_density: Option<i8>,
}

fn raw() -> impl Strategy<Value = Raw> {
    let pos = || (any::<bool>(), -0.1f64..1.1);
    let cut = proptest::option::of([proptest::option::of(pos()), proptest::option::of(pos())]);
    (
        (0..4usize, proptest::option::of((any::<bool>(), -0.1f64..1.1))),
        [cut.clone(), cut.clone(), cut],
        proptest::collection::vec((0..3usize, pos()), 0..3),
        (
            proptest::option::of(0..5usize),
            proptest::option::of(0.0f64..360.0),
            proptest::option::of(-100.0f64..100.0),
            proptest::option::of(-1.0f64..50.0),
            proptest::option::of(-0.5f64..5.0),
        ),
        (
            proptest::option::of(any::<bool>()),
            proptest::option::of(-0.5f64..1.0),
            proptest::option::of(-4i8..12),
        ),
    )
        .prop_map(
            |((scene, time), cuts, slices, (view, yaw, pitch, dist, ve), (r, vmax, ld))| Raw {
                scene,
                time,
                cuts,
                slices,
                view,
                camera: (yaw, pitch, dist, ve),
                rupture: r,
                vmax,
                label_density: ld,
            },
        )
}

/// The JSON of `r` on `sc`: a frame's own time or any time, cut ends and slices at nodes or
/// anywhere, camera, layer and display fields, valid or not.
fn partial_state(sc: &SceneInfo, r: &Raw) -> Value {
    let mut v = json!({});
    if let Some((at_frame, f)) = r.time {
        let ft = &sc.frame_times_s;
        let t = if at_frame {
            let mut s = Spec::initial(sc);
            s.set_frame(sc, (f.clamp(0.0, 1.0) * (ft.len() - 1) as f64).round() as u32);
            s.time_s
        } else {
            ft[0] + (ft[ft.len() - 1] - ft[0]) * f
        };
        v["time_s"] = json!(t);
    }
    for (c, &(axis, field)) in r.cuts.iter().zip(&AXES) {
        if let Some(ends) = c {
            v["cuts"][field] = json!(ends.map(|e| e.map(|p| km_of(sc, axis, p))));
        }
    }
    if !r.slices.is_empty() {
        let slices: Vec<Value> =
            r.slices.iter().map(|&(a, p)| json!({ AXES[a].1: km_of(sc, AXES[a].0, p) })).collect();
        v["slices"] = json!(slices);
    }
    if let Some(p) = r.view {
        v["view"] = json!(["default", "map", "x", "y", "z"][p]);
    }
    let (yaw, pitch, dist, ve) = r.camera;
    for (name, x) in [
        ("yaw_deg", yaw),
        ("pitch_deg", pitch),
        ("distance_km", dist),
        ("vertical_exaggeration", ve),
    ] {
        if let Some(x) = x {
            v["camera"][name] = json!(x);
        }
    }
    if let Some(b) = r.rupture {
        v["layers"]["rupture"] = json!(b);
    }
    if let Some(x) = r.vmax {
        v["display"]["vmax"] = json!(x);
    }
    if let Some(q) = r.label_density {
        v["display"]["label_density"] = json!(f64::from(q) * 0.25);
    }
    v
}

/// Whether every value given in `input` is in `out` unchanged (objects by key, arrays
/// element by element; `"view"` is input-only).
fn given_unchanged(input: &Value, out: &Value) -> bool {
    match (input, out) {
        (Value::Object(i), Value::Object(o)) => {
            i.iter().all(|(k, v)| k == "view" || o.get(k).is_some_and(|w| given_unchanged(v, w)))
        }
        (Value::Array(i), Value::Array(o)) => {
            i.len() == o.len() && i.iter().zip(o).all(|(v, w)| given_unchanged(v, w))
        }
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (a, b) => a == b,
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 192, failure_persistence: None, ..ProptestConfig::default() })]

    /// For any partial state on any scene: clamping is idempotent; the clamped state
    /// reloads to itself without notes (km → node → km is stable); each slice and cut lands
    /// on the node the GUI edits (`add_slice`, `set_cut`) pick; and there are notes exactly
    /// when some given value did not survive unchanged.
    #[test]
    fn clamp_is_idempotent_and_notes_mark_changes(r in raw()) {
        let (name, sc) = &scenes()[r.scene];
        let input = partial_state(sc, &r);
        let (s, notes) = load(sc, input.clone());

        let mut again = s.clone();
        prop_assert!(again.clamp(sc).is_empty(), "{name}: clamp of a clamped state");
        prop_assert_eq!(&again, &s);
        let out = serde_json::to_value(&s).unwrap();
        let (back, back_notes) = load(sc, out.clone());
        prop_assert_eq!(&back, &s, "{}", name);
        prop_assert!(back_notes.is_empty(), "{name}: {back_notes:?}");

        let init = Spec::initial(sc);
        for (n, &(a, p)) in r.slices.iter().enumerate() {
            let mut gui = init.clone();
            gui.add_slice(sc, AXES[a].0, km_of(sc, AXES[a].0, p));
            prop_assert_eq!(&s.slices[n], &gui.slices[0], "{} slice {}", name, n);
        }
        for (c, &(axis, field)) in r.cuts.iter().zip(&AXES) {
            let Some(ends) = c else { continue };
            let km = ends.map(|e| e.map(|p| km_of(sc, axis, p)));
            if let [Some(lo), Some(hi)] = km && lo > hi {
                continue; // swapped: the GUI cannot make that
            }
            let mut gui = init.clone();
            for (e, side) in [(0, CutSide::Lo), (1, CutSide::Hi)] {
                if let Some(x) = km[e] {
                    gui.set_cut(sc, axis, side, x);
                }
            }
            let a = axis.index();
            prop_assert_eq!(s.cut_indices(sc)[a], gui.cut_indices(sc)[a], "{} {}", name, field);
            let km = |c: &spec::Cuts| serde_json::to_value(c).unwrap()[field].clone();
            prop_assert_eq!(km(&s.cuts), km(&gui.cuts), "{} {}", name, field);
        }

        // The default label density is left out of the JSON; compare the value held.
        let mut out = out;
        out["display"]["label_density"] = json!(s.display.label_density);
        let unchanged = given_unchanged(&input, &out);
        prop_assert_eq!(notes.is_empty(), unchanged, "{} {} -> {}: {:?}", name, input, out, notes);
    }
}

/// A km exactly half-way between two nodes snaps up (to the deeper or further node), as a
/// slice and as a cut end (moved from the store's `round_clamp_rules`).
#[test]
fn half_way_km_snaps_up() {
    let sc = scene();
    // h = 200 m, origin 0: 0.5 km is u = 2.5 exactly on every axis.
    for (axis, field) in AXES {
        let (s, notes) = load(&sc, json!({"slices": [{field: 0.5}], "cuts": {field: [0.5, null]}}));
        assert_eq!(s.slices[0].axis_index(&sc), Some((axis, 3)), "{field}");
        assert_eq!(s.cut_indices(&sc)[axis.index()][0], 3, "{field}");
        assert_eq!(notes.len(), 2, "{notes:?}");
    }
}

/// A non-finite km cannot come through JSON, but a state edited in memory can hold one:
/// clamp drops such a slice and resets such a cut end to the block's end, with a note each
/// (moved from the store's `node_positions_and_plane_indices` / `round_clamp_rules`).
#[test]
fn non_finite_km_is_dropped_or_reset_with_a_note() {
    for (name, sc) in scenes() {
        let mut s = Spec::initial(sc);
        s.slices = vec![
            Slice { depth_km: Some(f64::NAN), ..Slice::default() },
            Slice { north_km: Some(f64::INFINITY), ..Slice::default() },
        ];
        s.cuts.east_km = [Some(f64::NEG_INFINITY), Some(f64::NAN)];
        let notes = s.clamp(sc);
        assert!(s.slices.is_empty(), "{name}");
        assert_eq!(s.cuts, spec::Cuts::default(), "{name}");
        assert_eq!(notes.len(), 4, "{name}: {notes:?}");
    }
}

#[test]
fn cuts_are_ordered_and_ends_written_back_as_null() {
    let sc = scene();
    let (s, notes) = load(&sc, json!({"cuts": {"north_km": [6.0, 2.0], "east_km": [0.0, 7.0]}}));
    assert_eq!(s.cuts.north_km, [Some(2.0), Some(6.0)]);
    assert_eq!(s.cuts.east_km, [None, None]);
    assert!(notes.iter().any(|n| n.contains("swapped")), "{notes:?}");
    assert_eq!(s.cut_indices(&sc), [[10, 30], [0, 35], [0, 20]]);
}

#[test]
fn unknown_fields_are_refused() {
    let sc = scene();
    for bad in [
        json!({"foo": 1}),
        json!({"layers": {"river": true}}),
        json!({"slices": [{"depth": 1.0}]}),
        json!({"camera": {"yaw": 3.0}}),
        json!({"cuts": {"up_km": [null, 1.0]}}),
        json!({"view": "sideways"}),
        json!([1, 2]),
    ] {
        assert!(spec::load(&sc, bad.clone()).is_err(), "{bad}");
    }
}

#[test]
fn view_then_camera_fields_override() {
    for (name, sc) in scenes() {
        let (s, notes) = load(sc, json!({"view": "map", "camera": {"vertical_exaggeration": 3.0}}));
        assert!(notes.is_empty(), "{notes:?}");
        let mut old = Spec::initial(sc);
        old.set_view(sc, ViewPreset::Map);
        let mut want = old.camera;
        want.vertical_exaggeration = 3.0;
        assert_eq!(s.camera, want, "{name}");
        // A projection of another variant replaces rather than merges.
        let (p, _) =
            load(sc, json!({"camera": {"projection": {"orthographic": {"height_km": 5.0}}}}));
        assert_eq!(p.camera.projection, Projection::Orthographic { height_km: 5.0 });
    }
}

#[test]
fn no_rupture_store_turns_the_rupture_layers_off() {
    let sc = coarse_scene();
    assert!(!Spec::initial(&sc).layers.rupture);
    let (s, notes) = load(&sc, json!({"layers": {"rupture": true, "hypocentre": true}}));
    assert!(!s.layers.rupture && !s.layers.hypocentre);
    assert_eq!(notes.len(), 2, "{notes:?}");
    let (with, notes) = load(&scene(), json!({"layers": {"rupture": true}}));
    assert!(with.layers.rupture && notes.is_empty());
}

#[test]
fn invalid_values_reset_with_a_note() {
    let sc = scene();
    let init = Spec::initial(&sc);
    let (s, notes) = load(
        &sc,
        json!({
            "time_s": 1e9,
            "camera": {"pitch_deg": 120.0, "distance_km": -1.0, "yaw_deg": -90.0,
                       "projection": {"perspective": {"fov_y_deg": 200.0}}},
            "display": {"vmax": -1.0, "decades": 0.0, "vs_range_m_s": [3000.0, 1000.0],
                        "face_layer": {"wave_over_vs": {"wave_opacity": 2.0}},
                        "relief_shading": 3.0, "label_density": -1.0},
            "slices": [{"depth_km": 1.0, "layer": {"wave_over_vs": {"wave_opacity": -1.0}}},
                       {"depth_km": 1.0, "north_km": 2.0}, {}],
        }),
    );
    assert_eq!(s.time_s, *sc.frame_times_s.last().unwrap());
    assert_eq!(s.camera.pitch_deg, 90.0);
    assert_eq!(s.camera.yaw_deg, 270.0);
    assert_eq!(s.camera.distance_km, init.camera.distance_km);
    assert_eq!(s.camera.projection, init.camera.projection);
    assert_eq!(s.display, DisplayState::default());
    assert_eq!(s.slices.len(), 1);
    assert_eq!(s.slices[0].layer, SliceLayer::Wave);
    // A note per change, except the yaw, which wraps silently.
    assert_eq!(notes.len(), 13, "{notes:#?}");
}

#[test]
fn set_path_edits_nested_values() {
    let sc = scene();
    let mut v = serde_json::to_value(Spec::initial(&sc)).unwrap();
    spec::set_path(&mut v, "display.vmax", json!(0.3)).unwrap();
    spec::set_path(&mut v, "display.face_layer", json!("vs")).unwrap();
    spec::set_path(&mut v, "slices", json!([{"depth_km": 1.0}])).unwrap();
    spec::set_path(&mut v, "slices.0.label", json!("one")).unwrap();
    spec::set_path(&mut v, "cuts.depth_km.1", json!(2.0)).unwrap();
    assert!(spec::set_path(&mut v, "time_s.x", json!(1)).is_err());
    let s: Spec = serde_json::from_value(v).unwrap();
    assert_eq!(s.display.vmax, Some(0.3));
    assert_eq!(s.display.face_layer, SliceLayer::Vs);
    assert_eq!(s.slices[0].label.as_deref(), Some("one"));
    assert_eq!(s.cuts.depth_km, [None, Some(2.0)]);
}

#[test]
fn play_at_the_end_restarts_and_steps_clamp_or_wrap() {
    let sc = scene();
    let last = (sc.nt() - 1) as u32;
    let mut s = Spec::initial(&sc);
    let mut p = Playback::default();
    s.set_frame(&sc, last);
    // Play at the last frame (forward, not looping) restarts from the first.
    assert!(p.play(&sc, &mut s).is_some_and(|n| n.contains("restarts")));
    assert_eq!((s.frame(&sc), p.playing), (0, true));
    // Toggle pauses; toggling again plays from where it is.
    assert!(p.toggle(&sc, &mut s).is_none());
    assert!(!p.playing);
    s.set_frame(&sc, 5);
    assert!(p.toggle(&sc, &mut s).is_none());
    assert_eq!((s.frame(&sc), p.playing), (5, true));
    // Backwards: the end is frame 0.
    p = Playback { direction: -1, ..Playback::default() };
    s.set_frame(&sc, 0);
    p.play(&sc, &mut s);
    assert_eq!(s.frame(&sc), last);
    // Looping never restarts.
    p = Playback { looping: true, ..Playback::default() };
    s.set_frame(&sc, last);
    assert!(p.play(&sc, &mut s).is_none());
    assert_eq!(s.frame(&sc), last);
    // Steps wrap when looping, else clamp with a note.
    assert_eq!(p.step_frames(&sc, &mut s, 1), None);
    assert_eq!(s.frame(&sc), 0);
    p.looping = false;
    assert!(p.step_frames(&sc, &mut s, -5).is_some());
    assert_eq!(s.frame(&sc), 0);
    // Bad speed or direction reset with a note.
    p.speed = 100.0;
    p.direction = 0;
    assert_eq!(p.clamp().len(), 2);
    assert_eq!((p.speed, p.direction), (8.0, 1));
}

#[test]
fn a_cut_cannot_pass_the_other_face_and_ends_are_null() {
    let sc = scene();
    let mut s = Spec::initial(&sc);
    assert!(s.set_cut_index(&sc, Axis::X, CutSide::Hi, 10).is_none());
    let note = s.set_cut_index(&sc, Axis::X, CutSide::Lo, 20);
    assert!(note.is_some_and(|n| n.contains("pass")));
    assert_eq!(s.cut_indices(&sc)[0], [10, 10]);
    assert_eq!(s.cuts.north_km, [Some(2.0), Some(2.0)]);
    // Back to the ends: null, and nothing for clamp to change.
    s.set_cut_index(&sc, Axis::X, CutSide::Lo, 0);
    s.set_cut_index(&sc, Axis::X, CutSide::Hi, 40);
    assert_eq!(s.cuts, spec::Cuts::default());
    assert!(s.clone().clamp(&sc).is_empty());
}
