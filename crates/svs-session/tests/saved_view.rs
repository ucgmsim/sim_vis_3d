//! `LoadView` (DESIGN.md §12.5): a whole state, as `--state FILE` and `GET /state` carry it,
//! round-trips through JSON and loads validated against the scene.

mod common;

use common::*;
use svs_session::*;

/// A session with most parts of the state away from their defaults.
fn busy(scene: &SceneInfo) -> Snapshot {
    let (s, _) = ok(
        scene,
        &snap(scene),
        vec![
            Command::SetTime { time_s: 5.0 },
            Command::SetSpeed { speed: 2.0 },
            Command::AddSlice { spec: SliceSpec::Depth { depth_km: 2.0 }, label: Some("d".into()) },
            Command::SetSliceLayer { id: 4, layer: SliceLayer::WaveOverVs { wave_opacity: 0.25 } },
            Command::SetLayers {
                layers: LayersPatch { isochrones: Some(true), ..Default::default() },
            },
            Command::SetDisplay {
                display: DisplayPatch { kind: Some(DisplayKind::PeakMag), ..Default::default() },
            },
            Command::SetCamera {
                camera: CameraPatch { yaw_deg: Some(200.0), ..Default::default() },
            },
        ],
    );
    s
}

#[test]
fn a_state_round_trips_and_loads() {
    let scene = scene();
    let s = busy(&scene);
    let text = serde_json::to_string(&s.state).unwrap();
    let view: ViewState = serde_json::from_str(&text).unwrap();
    assert_eq!(view, s.state);
    // Loading it into a fresh session reproduces it.
    let (loaded, _) = ok(&scene, &snap(&scene), vec![Command::LoadView { view: Box::new(view) }]);
    assert_eq!(loaded.state, s.state);
}

#[test]
fn indices_clamp_and_values_are_refused() {
    let scene = scene();
    let mut view = busy(&scene).state;
    view.slices[0].orientation = Orientation::Depth { k: 999 };
    view.time.frame = 9999;
    let (s, a) =
        ok(&scene, &snap(&scene), vec![Command::LoadView { view: Box::new(view.clone()) }]);
    let nk = scene.grid.shape[2] as u32;
    assert_eq!(s.state.slices[0].orientation, Orientation::Depth { k: nk - 1 });
    assert_eq!(s.state.time.frame as usize, scene.nt() - 1);
    assert_eq!(a.notes.len(), 2, "{:?}", a.notes);
    // Ids handed out later stay above the loaded ones.
    assert!(s.state.next_slice_id > s.state.slices.iter().map(|x| x.id).max().unwrap());
    view.time.speed = 100.0;
    let e = run(&scene, &snap(&scene), vec![Command::LoadView { view: Box::new(view) }]);
    assert_eq!(e.unwrap_err().code, ErrorCode::Invalid);
}
