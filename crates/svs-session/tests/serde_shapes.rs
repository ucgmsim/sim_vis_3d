//! WP-R0 acceptance: the frozen types serialise with the field names and JSON shapes of
//! DESIGN.md §12–§13. WP-R3 extends these into the full table-driven suite (§18.3).

use serde_json::{Value, json};
use svs_session::*;

fn keys(v: &Value) -> Vec<String> {
    let mut k: Vec<String> = v.as_object().expect("object").keys().cloned().collect();
    k.sort();
    k
}

fn sorted(names: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

#[test]
fn default_state_round_trips() {
    let state = ViewState::default();
    let text = serde_json::to_string_pretty(&state).unwrap();
    let back: ViewState = serde_json::from_str(&text).unwrap();
    assert_eq!(back, state);

    // §12.1 field names.
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        keys(&v),
        sorted(&[
            "time",
            "slices",
            "layers",
            "display",
            "camera",
            "picks",
            "plot",
            "lod",
            "block",
            "next_slice_id",
            "next_pick_id"
        ])
    );
    assert_eq!(
        keys(&v["time"]),
        sorted(&["frame", "playing", "speed", "looping", "direction", "time_s"])
    );
    assert_eq!(
        keys(&v["layers"]),
        sorted(&[
            "surface",
            "rupture",
            "hypocentre",
            "isochrones",
            "pick_markers",
            "domain_box",
            "compass",
            "colour_bar",
            "labels",
            "towns",
            "stations",
            "lakes",
            "coast",
            "rivers",
            "roads",
            "basins"
        ])
    );
    assert_eq!(
        keys(&v["display"]),
        sorted(&[
            "kind",
            "scale",
            "vmax",
            "decades",
            "surface_own_range",
            "vs_range_m_s",
            "slip_max_m"
        ])
    );
    assert_eq!(
        keys(&v["camera"]),
        sorted(&[
            "target_km",
            "yaw_deg",
            "pitch_deg",
            "distance_km",
            "projection",
            "vertical_exaggeration"
        ])
    );
    assert_eq!(keys(&v["plot"]), sorted(&["moment_curve"]));
    assert_eq!(keys(&v["lod"]), sorted(&["play_level", "pause_full_resolution"]));

    // Defaults the design states (§12.1).
    assert_eq!(v["layers"]["isochrones"], json!(false));
    assert_eq!(v["layers"]["surface"], json!(true));
    assert_eq!(v["display"]["kind"], json!("mag"));
    assert_eq!(v["display"]["surface_own_range"], json!(true));
    assert_eq!(v["display"]["vmax"], Value::Null);
    assert_eq!(v["camera"]["projection"], json!({"perspective": {"fov_y_deg": 30.0}}));
    assert_eq!(v["camera"]["pitch_deg"], json!(35.0));
    assert_eq!(v["camera"]["vertical_exaggeration"], json!(1.0));
    assert_eq!(v["plot"]["moment_curve"], json!("sw4_mu_prefiltered"));
    assert_eq!(v["lod"]["play_level"], json!("auto"));
    assert_eq!(v["time"]["speed"], json!(1.0));
    assert_eq!(v["time"]["direction"], json!(1));

    // Missing fields take defaults; unknown fields are refused (§12.5).
    let partial: ViewState = serde_json::from_value(json!({"time": {"frame": 3}})).unwrap();
    assert_eq!(partial.time.frame, 3);
    assert_eq!(partial.layers, Layers::default());
    assert!(serde_json::from_value::<ViewState>(json!({"tiem": {}})).is_err());
    assert!(serde_json::from_value::<ViewState>(json!({"layers": {"surfce": true}})).is_err());
}

#[test]
fn state_parts_have_design_shapes() {
    let mut state = ViewState {
        slices: vec![
            Slice {
                id: 1,
                orientation: Orientation::Depth { k: 10 },
                visible: true,
                layer: SliceLayer::Wave,
                label: None,
            },
            Slice {
                id: 2,
                orientation: Orientation::EastWest { i: 80 },
                visible: true,
                layer: SliceLayer::Vs,
                label: Some("2".into()),
            },
            Slice {
                id: 3,
                orientation: Orientation::Oblique {
                    point_km: [21.568, 17.45, -5.9],
                    strike_deg: 59.0,
                    dip_deg: 60.0,
                },
                visible: false,
                layer: SliceLayer::WaveOverVs { wave_opacity: 0.5 },
                label: None,
            },
        ],
        ..ViewState::default()
    };
    state.picks.push(Pick {
        id: 1,
        target: PickTarget::Rupture { segment: "seg0".into(), cell: [40, 61] },
        node: [87, 78, 30],
        node_km: [21.6, 17.4, -6.0],
        hit_km: [21.55, 17.46, -5.91],
        colour: [255, 0, 0],
        label: "1".into(),
    });
    state.lod.play_level = LevelChoice::Level(2);
    let v = serde_json::to_value(&state).unwrap();
    assert_eq!(v["slices"][0]["orientation"], json!({"depth": {"k": 10}}));
    assert_eq!(v["slices"][1]["orientation"], json!({"east_west": {"i": 80}}));
    assert_eq!(v["slices"][0]["layer"], json!("wave"));
    assert_eq!(v["slices"][2]["layer"], json!({"wave_over_vs": {"wave_opacity": 0.5}}));
    assert_eq!(v["picks"][0]["target"], json!({"rupture": {"segment": "seg0", "cell": [40, 61]}}));
    assert_eq!(v["lod"]["play_level"], json!({"level": 2}));
    let back: ViewState = serde_json::from_value(v).unwrap();
    assert_eq!(back, state);
}

/// The `Command` JSON examples of §13.2, verbatim.
#[test]
fn command_examples_parse() {
    let examples = [
        r#"{"op": "set_time", "time_s": 5.3}"#,
        r#"{"op": "add_slice", "spec": {"depth": {"depth_km": 4.0}}, "label": "4 km"}"#,
        r#"{"op": "move_slice", "id": 2, "to": {"position_km": 18.0}}"#,
        r#"{"op": "add_slice", "spec": {"oblique": {"point_km": [21.568, 17.45, -5.9], "strike_deg": 59, "dip_deg": 60}}}"#,
        r#"{"op": "set_layers", "layers": {"isochrones": true, "surface": false}}"#,
        r#"{"op": "set_display", "display": {"kind": "peak_mag", "vmax": 0.05, "scale": "asinh"}}"#,
        r#"{"op": "set_camera", "camera": {"yaw_deg": 200, "pitch_deg": 30}}"#,
    ];
    let parsed: Vec<Command> = examples.iter().map(|e| serde_json::from_str(e).unwrap()).collect();
    assert_eq!(parsed[0], Command::SetTime { time_s: 5.3 });
    assert_eq!(
        parsed[1],
        Command::AddSlice { spec: SliceSpec::Depth { depth_km: 4.0 }, label: Some("4 km".into()) }
    );
    assert_eq!(parsed[2], Command::MoveSlice { id: 2, to: SlicePosition::PositionKm(18.0) });
    assert_eq!(
        parsed[3],
        Command::AddSlice {
            spec: SliceSpec::Oblique {
                point_km: [21.568, 17.45, -5.9],
                strike_deg: 59.0,
                dip_deg: 60.0
            },
            label: None
        }
    );
    assert_eq!(
        parsed[4],
        Command::SetLayers {
            layers: LayersPatch {
                isochrones: Some(true),
                surface: Some(false),
                ..Default::default()
            }
        }
    );
    assert_eq!(
        parsed[5],
        Command::SetDisplay {
            display: DisplayPatch {
                kind: Some(DisplayKind::PeakMag),
                vmax: Some(Some(0.05)),
                scale: Some(Some(Scale::Asinh)),
                ..Default::default()
            }
        }
    );
    assert_eq!(
        parsed[6],
        Command::SetCamera {
            camera: CameraPatch {
                yaw_deg: Some(200.0),
                pitch_deg: Some(30.0),
                ..Default::default()
            }
        }
    );
    // Serialising gives back the same JSON objects (numbers compared as f64).
    for (text, cmd) in examples.iter().zip(&parsed) {
        let original: Value = serde_json::from_str(text).unwrap();
        let again = serde_json::to_value(cmd).unwrap();
        assert_eq!(normalise(&again), normalise(&original), "{text}");
        assert_eq!(again["op"], json!(cmd.op_name()));
    }
    // Unknown ops and fields are refused (400 bad_request).
    assert!(serde_json::from_str::<Command>(r#"{"op": "fly"}"#).is_err());
    assert!(serde_json::from_str::<Command>(r#"{"op": "set_time", "time_s": 1, "x": 2}"#).is_err());
    // `null` resets a display field to its default; absent leaves it alone.
    let reset: Command =
        serde_json::from_str(r#"{"op": "set_display", "display": {"vmax": null}}"#).unwrap();
    assert_eq!(
        reset,
        Command::SetDisplay { display: DisplayPatch { vmax: Some(None), ..Default::default() } }
    );
    assert_eq!(
        serde_json::to_value(&reset).unwrap(),
        json!({"op": "set_display", "display": {"vmax": null}})
    );
    // Unit commands.
    assert_eq!(serde_json::from_str::<Command>(r#"{"op": "play"}"#).unwrap(), Command::Play);
}

fn normalise(v: &Value) -> Value {
    match v {
        Value::Number(n) => json!(n.as_f64().unwrap()),
        Value::Array(a) => Value::Array(a.iter().map(normalise).collect()),
        Value::Object(o) => {
            Value::Object(o.iter().map(|(k, v)| (k.clone(), normalise(v))).collect())
        }
        other => other.clone(),
    }
}

#[test]
fn pick_hit_example_parses() {
    let text = r#"{"target": {"rupture": {"segment": "seg0", "cell": [40, 61]}}, "hit_km": [21.55, 17.46, -5.91],
 "node": [87, 78, 30], "node_km": [21.6, 17.4, -6.0],
 "rupture": {"onset_s": 2.11, "slip_so_far_m": 0.42, "final_slip_m": 0.57}}"#;
    let hit: PickHit = serde_json::from_str(text).unwrap();
    assert_eq!(hit.node, [87, 78, 30]);
    // R9 (§26.2): a pick carries no value; the old `value` key is refused.
    let with_value = text
        .replace(r#""rupture": {"onset_s""#, r#""value": {"time_s": 5.3}, "rupture": {"onset_s""#);
    assert!(serde_json::from_str::<PickHit>(&with_value).is_err());
    let add = Command::AddPick { hit };
    let v = serde_json::to_value(&add).unwrap();
    assert_eq!(serde_json::from_value::<Command>(v).unwrap(), add);
}

#[test]
fn origins_events_errors_and_requests() {
    assert_eq!(serde_json::to_value(Origin::Gui).unwrap(), json!("gui"));
    assert_eq!(
        serde_json::to_value(Origin::Api { client: "claude".into() }).unwrap(),
        json!({"api": {"client": "claude"}})
    );
    // §12.4's state event.
    let ev = Event::State(StateEvent {
        revision: 42,
        origin: Origin::Api { client: "claude".into() },
        ops: vec!["move_slice".into()],
        changed: vec![StateField::Slices],
    });
    assert_eq!(ev.name(), "state");
    let data: Value = serde_json::from_str(&ev.data_json()).unwrap();
    assert_eq!(
        data,
        json!({"revision": 42, "origin": {"api": {"client": "claude"}}, "ops": ["move_slice"], "changed": ["slices"]})
    );
    // §13.3 error body.
    let body = ApiErrorBody { error: ApiError::new(ErrorCode::NotFound, "no slice 9") };
    assert_eq!(
        serde_json::to_value(&body).unwrap(),
        json!({"error": {"code": "not_found", "message": "no slice 9"}})
    );
    assert_eq!(ErrorCode::Invalid.http_status(), 422);
    // §13.2 POST /commands body with defaults.
    let req: CommandsRequest = serde_json::from_str(
        r#"{"commands": [{"op": "pause"}], "if_revision": 41, "wait": "ready"}"#,
    )
    .unwrap();
    assert_eq!(req.wait, WaitMode::Ready);
    assert_eq!(req.timeout_ms, 30_000);
    // §13.4 pick bodies.
    let p: PickRequest = serde_json::from_str(r#"{"world_km": [16, 16, 0]}"#).unwrap();
    assert!(p.add);
    assert!(matches!(p.at, PickAt::World { .. }));
    let p: PickRequest =
        serde_json::from_str(r#"{"screen_px": [10, 20], "view": "gui", "add": false}"#).unwrap();
    assert!(matches!(p.at, PickAt::Screen { view: PickView::Gui(GuiView::Gui), .. }));
    // §13.5 screenshot body.
    let s: ScreenshotRequest = serde_json::from_str(
        r#"{"width": 1600, "height": 1000, "camera": null, "time_s": null,
            "overlays": {"colour_bar": true, "compass": true, "time": true, "labels": true, "picks": true},
            "resolution": "target", "wait": "ready", "timeout_ms": 30000, "msaa": 1, "background": "dark"}"#,
    )
    .unwrap();
    assert_eq!(s, ScreenshotRequest::default());
}

#[test]
fn saved_view_and_state_response() {
    let view = SavedView {
        svs_view_version: SVS_VIEW_VERSION,
        store: StoreFingerprint::default(),
        state: ViewState::default(),
        positions: SavedPositions::default(),
    };
    let resp = StateResponse { view: view.clone(), revision: 7, status: Status::default() };
    let v = serde_json::to_value(&resp).unwrap();
    for k in ["svs_view_version", "store", "revision", "state", "status", "positions"] {
        assert!(v.get(k).is_some(), "GET /state lacks {k}");
    }
    // POST /state accepts a GET /state body verbatim (revision and status ignored).
    let back: SavedView = serde_json::from_value(v).unwrap();
    assert_eq!(back, view);
}

#[test]
fn api_schema_covers_the_api() {
    let s = schema::api_schema();
    for t in [
        "ViewState",
        "Command",
        "CommandsRequest",
        "StateResponse",
        "Status",
        "Event",
        "PickHit",
        "ScreenshotRequest",
    ] {
        assert!(s["types"].get(t).is_some(), "api_schema lacks {t}");
    }
}
