//! The km/seconds view state (`svs_session::spec`): merge, clamp, and agreement with the
//! reducer's snapping (the old commands), on the analytic scenes and both fixture stores.

mod common;

use common::{coarse_scene, ok, scene};
use serde_json::json;
use svs_session::spec::{self, ViewState as Spec};
use svs_session::*;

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

fn initial_snap(scene: &SceneInfo) -> Snapshot {
    Snapshot { revision: 0, state: ViewState::initial(scene), last_origin: Origin::Gui }
}

fn load(scene: &SceneInfo, v: serde_json::Value) -> (Spec, Vec<String>) {
    spec::load(scene, v).unwrap_or_else(|e| panic!("load refused: {e}"))
}

/// `(axis, field, spec)` for each slice axis.
const AXES: [(Axis, &str); 3] =
    [(Axis::Z, "depth_km"), (Axis::X, "north_km"), (Axis::Y, "east_km")];

fn slice_spec(axis: Axis, km: f64) -> SliceSpec {
    match axis {
        Axis::Z => SliceSpec::Depth { depth_km: km },
        Axis::X => SliceSpec::EastWest { north_km: km },
        Axis::Y => SliceSpec::NorthSouth { east_km: km },
    }
}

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
        // The default view is today's initial state.
        assert_eq!(s.to_view_state(&sc), ViewState::initial(&sc), "{name}");
        assert_eq!(s.cuts, spec::Cuts::default(), "{name}: uncut block is all null");
    }
}

#[test]
fn km_snaps_to_the_node_as_the_old_commands_did_and_resnaps_exactly() {
    for (name, sc) in scenes() {
        let snap0 = initial_snap(&sc);
        for (axis, field) in AXES {
            for km in sweep(&sc, axis) {
                // Slices: the same index as `add_slice`.
                let (s, _) = load(&sc, json!({"slices": [{field: km}]}));
                let old = ok(
                    &sc,
                    &snap0,
                    vec![Command::AddSlice { spec: slice_spec(axis, km), label: None }],
                );
                let want = old.0.state.slices[0].orientation.axis_index();
                assert_eq!(s.slices[0].axis_index(&sc), Some(want), "{name} {field} {km}");
                assert_eq!(s.to_view_state(&sc).slices[0].orientation.axis_index(), want);
                // km → index → km is exact: re-loading the snapped state changes nothing.
                let (again, notes) = load(&sc, serde_json::to_value(&s).unwrap());
                assert_eq!(again, s, "{name} {field} {km}");
                assert!(notes.is_empty(), "{name} {field} {km}: {notes:?}");

                // Cuts: the same indices as `set_cut` on the uncut block.
                for (e, side) in [(0, CutSide::Lo), (1, CutSide::Hi)] {
                    let mut ends = [serde_json::Value::Null, serde_json::Value::Null];
                    ends[e] = json!(km);
                    let (c, _) = load(&sc, json!({"cuts": {field: ends}}));
                    let to = SlicePosition::PositionKm(km);
                    let old = ok(&sc, &snap0, vec![Command::SetCut { axis, side, to }]);
                    assert_eq!(c.cut_indices(&sc), old.0.state.block.cuts, "{name} {field} {km}");
                    assert_eq!(c.to_view_state(&sc).block, old.0.state.block);
                    let (again, notes) = load(&sc, serde_json::to_value(&c).unwrap());
                    assert_eq!(again, c);
                    assert!(notes.is_empty(), "{notes:?}");
                }
            }
        }
    }
}

#[test]
fn time_snaps_as_set_time() {
    for (name, sc) in scenes() {
        let snap0 = initial_snap(&sc);
        let last = *sc.frame_times_s.last().unwrap();
        for k in -3..=43 {
            let t = last * f64::from(k) / 40.0;
            let (s, _) = load(&sc, json!({ "time_s": t }));
            let old = ok(&sc, &snap0, vec![Command::SetTime { time_s: t }]);
            assert_eq!(s.frame(&sc), old.0.state.time.frame, "{name} {t}");
            assert_eq!(s.to_view_state(&sc).time, old.0.state.time, "{name} {t}");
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
        let old = ok(&sc, &initial_snap(&sc), vec![Command::SetView { view: ViewPreset::Map }]);
        let mut want = old.0.state.camera;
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
    assert_eq!(notes.len(), 14, "{notes:#?}");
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
