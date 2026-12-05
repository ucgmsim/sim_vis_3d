//! Saved views (DESIGN.md §12.5): capture, JSON, migration, and `LoadView` on the same
//! store and on another one.

mod common;

use common::*;
use serde_json::json;
use svs_session::*;

/// A session with every part of the state away from its defaults.
fn busy(scene: &SceneInfo) -> Snapshot {
    let s0 = snap(scene);
    let (s, _) = ok(
        scene,
        &s0,
        vec![
            Command::SetTime { time_s: 5.0 },
            Command::SetSpeed { speed: 2.0 },
            Command::SetLooping { looping: true },
            Command::AddSlice {
                spec: SliceSpec::Oblique {
                    point_km: [3.0, 4.0, -2.0],
                    strike_deg: 59.0,
                    dip_deg: 60.0,
                },
                label: Some("fault".into()),
            },
            Command::RemoveSlice { id: 1 },
            Command::AddSlice { spec: SliceSpec::Depth { depth_km: 2.0 }, label: None },
            Command::SetSliceLayer { id: 2, layer: SliceLayer::WaveOverVs { wave_opacity: 0.25 } },
            Command::SetSliceVisible { id: 3, visible: false },
            Command::SetLayers {
                layers: LayersPatch { isochrones: Some(true), ..Default::default() },
            },
            Command::SetDisplay {
                display: DisplayPatch {
                    kind: Some(DisplayKind::PeakMag),
                    vmax: Some(Some(0.05)),
                    scale: Some(Some(Scale::Asinh)),
                    ..Default::default()
                },
            },
            Command::SetCamera {
                camera: CameraPatch {
                    yaw_deg: Some(200.0),
                    pitch_deg: Some(30.0),
                    ..Default::default()
                },
            },
            Command::AddPick { hit: hit([10, 15, 10], PickTarget::Slice { id: 5 }) },
            Command::AddPick {
                hit: hit(
                    [20, 15, 12],
                    PickTarget::Rupture { segment: "seg0".into(), cell: [3, 4] },
                ),
            },
            Command::SetPlot { plot: PlotPatch { moment_curve: Some(MomentCurve::Generator) } },
            Command::SetLod {
                lod: LodPolicy { play_level: LevelChoice::Level(2), pause_full_resolution: false },
            },
        ],
    );
    s
}

fn load(view: SavedView, strict: bool) -> Command {
    Command::LoadView { view: Box::new(view), strict }
}

#[test]
fn same_store_round_trip() {
    let scene = scene();
    let s = busy(&scene);
    let view = SavedView::capture(&scene, &s.state);
    assert_eq!(view.svs_view_version, 1);
    assert_eq!(view.store, scene.fingerprint);
    assert_eq!(view.positions.time_s, 5.0);
    // Axis slices 2, 3, 5 have positions; oblique 4 has none.
    let ids: Vec<u32> = view.positions.slices.iter().map(|p| p.id).collect();
    assert_eq!(ids, vec![2, 3, 5]);
    assert_eq!(view.positions.slices[2].position_km, 2.0);
    assert_eq!(view.positions.picks.len(), 2);

    // Through JSON (as a file or `GET /state` body) and back.
    let text = serde_json::to_string_pretty(&view).unwrap();
    let back = saved::migrate(serde_json::from_str(&text).unwrap()).unwrap();
    assert_eq!(back, view);

    // Loading onto a fresh session of the same store reproduces the state, with no notes,
    // strict or not.
    for strict in [false, true] {
        let fresh = snap(&scene);
        let (s1, a) = ok(&scene, &fresh, vec![load(back.clone(), strict)]);
        assert_eq!(s1.state, s.state, "strict = {strict}");
        assert!(a.notes.is_empty(), "{:?}", a.notes);
        assert_eq!(s1.revision, 1);
        assert_eq!(a.ops, vec!["load_view"]);
        check_invariants(&scene, &s1.state);
    }
}

#[test]
fn informational_fields_do_not_break_a_match() {
    let scene = scene();
    let s = busy(&scene);
    let mut view = SavedView::capture(&scene, &s.state);
    view.store.path = "/elsewhere/re-prepared.svs.h5".into();
    view.store.format_version = 2;
    let (s1, a) = ok(&scene, &snap(&scene), vec![load(view, true)]);
    assert_eq!(s1.state, s.state);
    assert!(a.notes.is_empty());
}

#[test]
fn get_state_body_loads_verbatim() {
    let scene = scene();
    let s = busy(&scene);
    let view = SavedView::capture(&scene, &s.state);
    let body = StateResponse { view: view.clone(), revision: 17, status: Status::default() };
    let v = serde_json::to_value(&body).unwrap();
    assert_eq!(saved::migrate(v.clone()).unwrap(), view);
    // And as a `load_view` command inside `POST /commands`.
    let cmd: Command = serde_json::from_value(json!({"op": "load_view", "view": v})).unwrap();
    let (s1, _) = ok(&scene, &snap(&scene), vec![cmd]);
    assert_eq!(s1.state, s.state);
}

#[test]
fn migrate_errors() {
    let scene = scene();
    let v = serde_json::to_value(SavedView::capture(&scene, &ViewState::with_sections(&scene)))
        .unwrap();
    let mut bad = v.clone();
    bad["svs_view_version"] = json!(2);
    assert_eq!(saved::migrate(bad).unwrap_err().code, ErrorCode::Invalid);
    let mut bad = v.clone();
    bad.as_object_mut().unwrap().remove("svs_view_version");
    assert_eq!(saved::migrate(bad).unwrap_err().code, ErrorCode::BadRequest);
    let mut bad = v.clone();
    bad["state"]["tiem"] = json!({});
    assert_eq!(saved::migrate(bad).unwrap_err().code, ErrorCode::BadRequest);
    let mut bad = v.clone();
    bad["state"]["slices"][0]["colour"] = json!(1);
    assert_eq!(saved::migrate(bad).unwrap_err().code, ErrorCode::BadRequest);
    // Missing optional parts take defaults.
    let mut thin = v.clone();
    thin["state"] = json!({"time": {"frame": 3}});
    thin.as_object_mut().unwrap().remove("positions");
    let view = saved::migrate(thin).unwrap();
    assert_eq!(view.state.time.frame, 3);
    assert_eq!(view.state.layers, Layers::default());
}

#[test]
fn load_view_errors() {
    let scene = scene();
    let fresh = snap(&scene);
    let good = SavedView::capture(&scene, &busy(&scene).state);

    let mut v = good.clone();
    v.svs_view_version = 2;
    assert_eq!(run(&scene, &fresh, vec![load(v, false)]).unwrap_err().code, ErrorCode::Invalid);

    let mut v = good.clone();
    let dup = v.state.slices[0].clone();
    v.state.slices.push(dup);
    assert_eq!(run(&scene, &fresh, vec![load(v, false)]).unwrap_err().code, ErrorCode::Invalid);

    let mut v = good.clone();
    v.state.display.vmax = Some(-1.0); // R9: no signed kind to refuse a log scale on
    assert_eq!(run(&scene, &fresh, vec![load(v, false)]).unwrap_err().code, ErrorCode::Invalid);

    let mut v = good.clone();
    v.state.time.direction = 0;
    assert_eq!(run(&scene, &fresh, vec![load(v, false)]).unwrap_err().code, ErrorCode::Invalid);

    let mut v = good.clone();
    v.state.slices[0].orientation =
        Orientation::Oblique { point_km: [1.0, 1.0, -1.0], strike_deg: 0.0, dip_deg: 100.0 };
    assert_eq!(run(&scene, &fresh, vec![load(v, false)]).unwrap_err().code, ErrorCode::Invalid);

    // Another store and strict: 409 conflict, naming both fingerprints.
    let mut v = good.clone();
    v.store = fingerprint("different");
    let e = run(&scene, &fresh, vec![load(v, true)]).unwrap_err();
    assert_eq!(e.code, ErrorCode::Conflict);
    assert_eq!(e.command, Some(0));
    let d = e.detail.unwrap();
    assert_eq!(d["saved"]["ssi_header_sha256"], "different");
    assert_eq!(d["open"]["ssi_header_sha256"], "abc");
}

#[test]
fn load_on_another_store_re_derives() {
    let fine = scene();
    let coarse = coarse_scene();
    let s = busy(&fine);
    let view = SavedView::capture(&fine, &s.state);

    let e = run(&coarse, &snap(&coarse), vec![load(view.clone(), true)]).unwrap_err();
    assert_eq!(e.code, ErrorCode::Conflict);

    let (s1, a) = ok(&coarse, &snap(&coarse), vec![load(view.clone(), false)]);
    let st = &s1.state;
    check_invariants(&coarse, st);
    let o = |id: u32| st.slices.iter().find(|x| x.id == id).unwrap().orientation;
    // E–W i = 22 at 4.4 km → coarse u = 11; N–S j = 16 at 3.2 km → u = 8; depth 2 km → 5.
    assert_eq!(o(2), Orientation::EastWest { i: 11 });
    assert_eq!(o(3), Orientation::NorthSouth { j: 8 });
    assert_eq!(o(5), Orientation::Depth { k: 5 });
    assert_eq!(o(4), view.state.slices.iter().find(|x| x.id == 4).unwrap().orientation);
    // 5.0 s: coarse frames at 0.5 (n + 1) → frame 9.
    assert_eq!(st.time.frame, 9);
    assert_eq!(st.time.time_s, 5.0);
    // Picks re-snap from node_km: (3.0, 2.0, −2.0) km → u = (5, 7.5, 5) → (5, 8, 5).
    assert_eq!(st.picks[0].node, [5, 8, 5]);
    assert_eq!(st.picks[0].node_km, [3.2, 2.0, -2.0]);
    // No rupture: its layers off. Explicit vmax and the camera are kept.
    assert!(!st.layers.rupture && !st.layers.hypocentre && !st.layers.isochrones);
    assert_eq!(st.display.vmax, Some(0.05));
    assert_eq!(st.camera, s.state.camera);
    // Level 2 is not in the coarse store.
    assert_eq!(st.lod.play_level, LevelChoice::Auto);
    // Every adjustment is a note of command 0.
    assert!(a.notes.iter().all(|n| n.command == 0));
    let text: Vec<&str> = a.notes.iter().map(|n| n.message.as_str()).collect();
    let has = |needle: &str| text.iter().any(|t| t.contains(needle));
    assert!(has("another store"), "{text:#?}");
    assert!(has("slice 2"), "{text:#?}");
    assert!(has("slice 3"), "{text:#?}");
    assert!(has("frame 19 → 9"), "{text:#?}");
    assert!(has("pick 1"), "{text:#?}");
    assert!(has("no rupture"), "{text:#?}");
    assert!(has("play level 2"), "{text:#?}");
}

#[test]
fn format_1_display_fields_are_refused() {
    // R9 (§26): the viewer has one wavefield kind (`mag`, `peak_mag`) and no quantity; a
    // view saved with a format-1 kind or a `quantity` field does not parse (400).
    let ok = serde_json::from_value::<DisplayState>(serde_json::json!({"kind": "peak_mag"}));
    assert_eq!(ok.unwrap().kind, DisplayKind::PeakMag);
    for bad in [
        serde_json::json!({"kind": "up"}),
        serde_json::json!({"kind": "hmag"}),
        serde_json::json!({"quantity": "velocity"}),
    ] {
        assert!(serde_json::from_value::<DisplayState>(bad.clone()).is_err(), "{bad}");
    }
    assert!(serde_json::from_value::<Layers>(serde_json::json!({"receivers": true})).is_err());
}

#[test]
fn ids_are_never_reused_across_a_load() {
    let scene = scene();
    let early = SavedView::capture(&scene, &ViewState::with_sections(&scene)); // next_slice_id 4
    // The session hands out slice ids 4..=9 and pick ids 1..=3, then loads the early view.
    let mut cmds: Vec<Command> = (0..6)
        .map(|_| Command::AddSlice { spec: SliceSpec::Depth { depth_km: 1.0 }, label: None })
        .collect();
    cmds.extend((0..3).map(|n| Command::AddPick { hit: hit([n, 0, 0], PickTarget::World) }));
    let (s, _) = ok(&scene, &snap(&scene), cmds);
    assert_eq!((s.state.next_slice_id, s.state.next_pick_id), (10, 4));
    let (s1, a) = ok(
        &scene,
        &s,
        vec![
            load(early, false),
            Command::AddSlice { spec: SliceSpec::Depth { depth_km: 1.0 }, label: None },
            Command::AddPick { hit: hit([0, 0, 0], PickTarget::World) },
        ],
    );
    assert_eq!(a.created.slices, vec![10]);
    assert_eq!(a.created.picks, vec![4]);
    check_invariants(&scene, &s1.state);
}

#[test]
fn time_s_in_a_loaded_state_is_ignored() {
    let scene = scene();
    let mut view = SavedView::capture(&scene, &busy(&scene).state);
    view.state.time.time_s = -42.0;
    let (s1, _) = ok(&scene, &snap(&scene), vec![load(view, false)]);
    assert_eq!(s1.state.time.time_s, 5.0);
}
