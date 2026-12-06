//! The km/seconds view state (`svs::state`): merge, clamp, its edits and playback, on the analytic scenes and both fixture stores.

mod common;

use common::{coarse_scene, scene};
use serde_json::json;
use svs::camera::Projection;
use svs::state::{self as spec, ViewState as Spec};
use svs::state::{CutSide, DisplayState, Playback, SliceLayer};
use svs::state::{ViewPreset, frame_of_time};
use svs_store::{Axis, SceneInfo};

fn fixture(name: &str) -> SceneInfo {
    let p = format!("{}/../../testdata/stores/{name}.svs.h5", env!("CARGO_MANIFEST_DIR"));
    let store = svs_store::Hdf5Store::open(std::path::Path::new(&p)).expect("fixture store");
    svs_store::scene_info(&store)
}

fn scenes() -> Vec<(&'static str, SceneInfo)> {
    vec![
        ("analytic", scene()),
        ("coarse", coarse_scene()),
        ("fake_single", fixture("fake_single")),
        ("fake_multigrid", fixture("fake_multigrid")),
    ]
}

fn load(scene: &SceneInfo, v: serde_json::Value) -> (Spec, Vec<String>) {
    spec::load(scene, v).unwrap_or_else(|e| panic!("load refused: {e}"))
}

/// `(axis, field, spec)` for each slice axis.
const AXES: [(Axis, &str); 3] =
    [(Axis::Z, "depth_km"), (Axis::X, "north_km"), (Axis::Y, "east_km")];

/// Positions along an axis from before the grid to past it.
fn sweep(scene: &SceneInfo, axis: Axis) -> Vec<f64> {
    let n = scene.grid.shape[axis.index()] as f64;
    let h = scene.grid.h_m[axis.index()] / 1000.0;
    let top = if scene.multi_grid() && axis == Axis::Z {
        scene.grids.last().unwrap().layer_depth_m.last().unwrap() / 1000.0
    } else {
        n * h
    };
    (0..=60).map(|s| -2.0 * h + (top + 4.0 * h) * f64::from(s) / 60.0).collect()
}

#[test]
fn canonical_state_round_trips() {
    for (name, sc) in scenes() {
        let s = Spec::initial(&sc);
        let (back, notes) = load(&sc, serde_json::to_value(&s).unwrap());
        assert_eq!(back, s, "{name}");
        assert!(notes.is_empty(), "{name}: {notes:?}");
        let text = serde_json::to_string_pretty(&s).unwrap();
        assert_eq!(serde_json::from_str::<Spec>(&text).unwrap(), s, "{name}");
        assert_eq!(s.cuts, spec::Cuts::default(), "{name}: uncut block is all null");
    }
}

#[test]
fn each_km_snaps_to_its_node_as_the_edits_do_and_resnaps_to_itself() {
    for (name, sc) in scenes() {
        let v0 = Spec::initial(&sc);
        for (axis, field) in AXES {
            for km in sweep(&sc, axis) {
                // Slices: the same node as `add_slice`.
                let (s, _) = load(&sc, json!({"slices": [{field: km}]}));
                let mut old = v0.clone();
                old.add_slice(&sc, axis, km);
                assert_eq!(s.slices, old.slices, "{name} {field} {km}");
                let (a, index) = s.slices[0].axis_index(&sc).unwrap();
                assert_eq!(a, axis);
                assert!((index as usize) < sc.grid.shape[axis.index()]);
                // km → index → km is exact: re-loading the snapped state changes nothing.
                let (again, notes) = load(&sc, serde_json::to_value(&s).unwrap());
                assert_eq!(again, s, "{name} {field} {km}");
                assert!(notes.is_empty(), "{name} {field} {km}: {notes:?}");

                // Cuts: the same as `set_cut` on the uncut block.
                for (e, side) in [(0, CutSide::Lo), (1, CutSide::Hi)] {
                    let mut ends = [serde_json::Value::Null, serde_json::Value::Null];
                    ends[e] = json!(km);
                    let (c, _) = load(&sc, json!({"cuts": {field: ends}}));
                    let mut old = v0.clone();
                    old.set_cut(&sc, axis, side, km);
                    assert_eq!(c.cuts, old.cuts, "{name} {field} {km}");
                    assert_eq!(c.cut_indices(&sc), old.cut_indices(&sc));
                    let (again, notes) = load(&sc, serde_json::to_value(&c).unwrap());
                    assert_eq!(again, c);
                    assert!(notes.is_empty(), "{notes:?}");
                }
            }
        }
    }
}

#[test]
fn time_snaps_to_the_nearest_frame() {
    for (name, sc) in scenes() {
        let last = *sc.frame_times_s.last().unwrap();
        for k in -3..=43 {
            let t = last * f64::from(k) / 40.0;
            let (s, _) = load(&sc, json!({ "time_s": t }));
            let want = frame_of_time(&sc, t).unwrap().index;
            assert_eq!(s.frame(&sc), want, "{name} {t}");
            let exact = sc.frame_times_s[want as usize];
            assert!((s.time_s - exact).abs() <= 1e-6 * exact.abs().max(1.0), "{name} {t}");
            let (again, notes) = load(&sc, json!({ "time_s": s.time_s }));
            assert_eq!(again.time_s, s.time_s);
            assert!(notes.is_empty());
        }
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
        let (s, notes) =
            load(&sc, json!({"view": "map", "camera": {"vertical_exaggeration": 3.0}}));
        assert!(notes.is_empty(), "{notes:?}");
        let mut old = Spec::initial(&sc);
        old.set_view(&sc, ViewPreset::Map);
        let mut want = old.camera;
        want.vertical_exaggeration = 3.0;
        assert_eq!(s.camera, want, "{name}");
        // A projection of another variant replaces rather than merges.
        let (p, _) =
            load(&sc, json!({"camera": {"projection": {"orthographic": {"height_km": 5.0}}}}));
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
fn partial_agent_json() {
    let sc = fixture("fake_multigrid");
    let t = sc.frame_times_s[sc.frame_times_s.len() / 2];
    let (s, _) = load(&sc, json!({"time_s": t, "view": "map", "layers": {"rivers": true}}));
    assert_eq!(s.time_s, t);
    assert!(s.layers.rivers && s.layers.towns && s.layers.time_label);
    assert_eq!(s.camera.pitch_deg, 90.0);
    assert!(matches!(s.camera.projection, Projection::Orthographic { .. }));
    assert_eq!(s.cuts, spec::Cuts::default());
    // Past the last frame: clamped, with a note.
    let (late, notes) = load(&sc, json!({"time_s": 1e6, "view": "map"}));
    assert_eq!(late.time_s, *sc.frame_times_s.last().unwrap());
    assert_eq!(notes.len(), 1);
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
fn time_note_only_when_the_time_really_moves() {
    for (name, sc) in scenes() {
        let ft = &sc.frame_times_s;
        let n = ft.len() / 2;
        let canonical = load(&sc, json!({"time_s": ft[n]})).0.time_s;
        // The short decimal form snaps back to the same frame and is written as is.
        assert_eq!(frame_of_time(&sc, canonical).unwrap().index as usize, n, "{name}");
        assert!((canonical - ft[n]).abs() <= 1e-6 * ft[n].abs().max(1.0), "{name}");
        // Asking for the short form or the exact stored time: no note, canonical value.
        for asked in [canonical, ft[n]] {
            let (s, notes) = load(&sc, json!({ "time_s": asked }));
            assert!(notes.is_empty(), "{name} {asked}: {notes:?}");
            assert_eq!(s.time_s, canonical, "{name}");
        }
        // A time between frames, or outside the record, moves with a note.
        let dt = ft[1] - ft[0];
        for asked in [ft[n] + 0.3 * dt, ft[0] - 5.0 * dt, ft[ft.len() - 1] + 5.0 * dt] {
            let (_, notes) = load(&sc, json!({ "time_s": asked }));
            assert!(notes.iter().any(|m| m.contains("time_s")), "{name} {asked}: {notes:?}");
        }
    }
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
