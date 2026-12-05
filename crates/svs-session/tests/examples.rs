//! Every example JSON of DESIGN.md §12.4 and §13 that names a type of this crate
//! deserialises into it and re-serialises to the same JSON (numbers compared as f64, so
//! `59` and `59.0` are equal), and unknown ops and fields are refused.
//!
//! Examples with elided parts in the design (`{...}`, `[...]`) are completed with
//! concrete values; the alternatives written `"none"|"ready"` are tested one by one.

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use svs_session::*;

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

/// Parses `text` as `T`, serialises it, and checks the JSON is unchanged.
fn round_trip<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(text: &str) -> T {
    let original: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"));
    let parsed: T = serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"));
    let again = serde_json::to_value(&parsed).unwrap();
    assert_eq!(normalise(&again), normalise(&original), "{text}");
    let twice: T = serde_json::from_value(again).unwrap();
    assert_eq!(twice, parsed);
    parsed
}

const COMMAND_EXAMPLES: [&str; 7] = [
    r#"{"op": "set_time", "time_s": 5.3}"#,
    r#"{"op": "add_slice", "spec": {"depth": {"depth_km": 4.0}}, "label": "4 km"}"#,
    r#"{"op": "move_slice", "id": 2, "to": {"position_km": 18.0}}"#,
    r#"{"op": "add_slice", "spec": {"oblique": {"point_km": [21.568, 17.45, -5.9], "strike_deg": 59, "dip_deg": 60}}}"#,
    r#"{"op": "set_layers", "layers": {"isochrones": true, "surface": false}}"#,
    r#"{"op": "set_display", "display": {"kind": "peak_mag", "vmax": 0.05, "scale": "asinh"}}"#,
    r#"{"op": "set_camera", "camera": {"yaw_deg": 200, "pitch_deg": 30}}"#,
];

const PICK_HIT: &str = r#"{"target": {"rupture": {"segment": "seg0", "cell": [40, 61]}}, "hit_km": [21.55, 17.46, -5.91],
 "node": [87, 78, 30], "node_km": [21.6, 17.4, -6.0],
 "rupture": {"onset_s": 2.11, "slip_so_far_m": 0.42, "final_slip_m": 0.57}}"#;

#[test]
fn command_examples() {
    for text in COMMAND_EXAMPLES {
        let c: Command = round_trip(text);
        let v: Value = serde_json::from_str(text).unwrap();
        assert_eq!(v["op"], json!(c.op_name()));
    }
    // The other ops of §12.2, in the same style (the design gives no example for them).
    for text in [
        r#"{"op": "set_frame", "frame": 51}"#,
        r#"{"op": "set_cut", "axis": "depth", "side": "hi", "to": {"position_km": 5.0}}"#,
        r#"{"op": "set_cut", "axis": "east_west", "side": "lo", "to": {"index": 3}}"#,
        r#"{"op": "reset_cuts"}"#,
        r#"{"op": "step_frames", "delta": -10}"#,
        r#"{"op": "play"}"#,
        r#"{"op": "pause"}"#,
        r#"{"op": "toggle_play"}"#,
        r#"{"op": "set_speed", "speed": 0.5}"#,
        r#"{"op": "set_looping", "looping": true}"#,
        r#"{"op": "set_direction", "direction": -1}"#,
        r#"{"op": "set_direction", "direction": 1}"#,
        r#"{"op": "add_slice", "spec": {"east_west": {"north_km": 17.4}}}"#,
        r#"{"op": "add_slice", "spec": {"north_south": {"east_km": 21.6}}}"#,
        r#"{"op": "move_slice", "id": 2, "to": {"delta_km": -0.5}}"#,
        r#"{"op": "move_slice", "id": 2, "to": {"index": 80}}"#,
        r#"{"op": "move_slice", "id": 2, "to": {"delta_nodes": 10}}"#,
        r#"{"op": "set_oblique", "id": 4, "strike_deg": 61}"#,
        r#"{"op": "remove_slice", "id": 3}"#,
        r#"{"op": "set_slice_visible", "id": 3, "visible": false}"#,
        r#"{"op": "set_slice_layer", "id": 3, "layer": "vs"}"#,
        r#"{"op": "set_slice_layer", "id": 3, "layer": {"wave_over_vs": {"wave_opacity": 0.5}}}"#,
        r#"{"op": "set_display", "display": {"vmax": null, "surface_own_range": false}}"#,
        r#"{"op": "reset_display"}"#,
        r#"{"op": "set_camera", "camera": {"projection": {"orthographic": {"height_km": 40}}}}"#,
        r#"{"op": "reset_camera"}"#,
        r#"{"op": "frame_all"}"#,
        r#"{"op": "set_view", "view": "map"}"#,
        r#"{"op": "remove_pick", "id": 1}"#,
        r#"{"op": "clear_picks"}"#,
        r#"{"op": "set_plot", "plot": {"moment_curve": "generator"}}"#,
        r#"{"op": "set_lod", "lod": {"play_level": {"level": 1}, "pause_full_resolution": true}}"#,
        r#"{"op": "advance"}"#,
    ] {
        round_trip::<Command>(text);
    }
    let add_pick = format!(r#"{{"op": "add_pick", "hit": {PICK_HIT}}}"#);
    round_trip::<Command>(&add_pick);
}

#[test]
fn unknown_ops_and_fields_are_refused() {
    for text in [
        r#"{"op": "fly"}"#,
        r#"{"op": "set_time"}"#,
        r#"{"time_s": 1}"#,
        r#"{"op": "set_time", "time_s": 1, "x": 2}"#,
        r#"{"op": "move_slice", "id": 2, "to": {"position_km": 1, "index": 2}}"#,
        r#"{"op": "move_slice", "id": 2, "to": {"km": 1}}"#,
        r#"{"op": "add_slice", "spec": {"depth": {"depth_km": 4.0, "k": 1}}}"#,
        r#"{"op": "add_slice", "spec": {"sideways": {"depth_km": 4.0}}}"#,
        r#"{"op": "set_layers", "layers": {"isochrone": true}}"#,
        r#"{"op": "set_display", "display": {"kind": "sideways"}}"#,
        r#"{"op": "set_display", "display": {"vmin": 0.1}}"#,
        r#"{"op": "set_camera", "camera": {"roll_deg": 3}}"#,
        r#"{"op": "set_plot", "plot": {"mode": "picks"}}"#,
        r#"{"op": "set_layers", "layers": {"receivers": true}}"#,
        r#"{"op": "set_display", "display": {"quantity": "velocity"}}"#,
        r#"{"op": "set_display", "display": {"kind": "up"}}"#,
        r#"{"op": "set_frame", "frame": -1}"#,
        r#"{"op": "set_frame", "frame": 1.5}"#,
        r#"{"op": "set_direction", "direction": "backward"}"#,
        r#"{"op": "set_direction", "direction": 1, "speed": 2}"#,
        r#"{"op": "set_direction"}"#,
    ] {
        assert!(serde_json::from_str::<Command>(text).is_err(), "accepted {text}");
    }
    // A batch refuses unknown top-level fields too.
    assert!(serde_json::from_str::<CommandsRequest>(r#"{"commands": [], "if_rev": 3}"#).is_err());
    assert!(serde_json::from_str::<CommandBatch>(r#"{"commands": [], "if_rev": 3}"#).is_err());
}

/// Serde's internally tagged enums ignore unknown keys beside a *unit* variant's tag;
/// `Command`'s hand-written `Deserialize` refuses them (`command::UNIT_OPS`).
#[test]
fn unit_ops_with_extra_fields() {
    let units = [
        Command::Play,
        Command::Pause,
        Command::TogglePlay,
        Command::ResetDisplay,
        Command::ResetCamera,
        Command::FrameAll,
        Command::ClearPicks,
        Command::Advance,
        Command::ResetCuts,
    ];
    let mut names: Vec<&str> = units.iter().map(Command::op_name).collect();
    names.sort();
    let mut listed = command::UNIT_OPS.to_vec();
    listed.sort();
    assert_eq!(names, listed);
    for c in &units {
        let op = c.op_name();
        assert_eq!(serde_json::to_value(c).unwrap(), json!({ "op": op }));
        assert_eq!(&serde_json::from_value::<Command>(json!({ "op": op })).unwrap(), c);
        let r = serde_json::from_value::<Command>(json!({"op": op, "x": 1}));
        assert!(r.is_err(), "{op} with an unknown field was accepted: {r:?}");
    }
    // Non-unit ops are refused by the derive as before.
    assert!(serde_json::from_str::<Command>(r#"{"op": "set_frame", "frame": 1, "x": 1}"#).is_err());
    // Inside a batch too.
    assert!(
        serde_json::from_str::<CommandsRequest>(r#"{"commands": [{"op": "pause", "now": true}]}"#)
            .is_err()
    );
}

/// Every variant has a case in `unit_ops_with_extra_fields` or `command_examples`: if a
/// variant is added, `op_name`'s match makes the compiler point here.
#[test]
fn command_variants_are_covered() {
    let _exhaustive = |c: &Command| match c {
        Command::SetTime { .. }
        | Command::SetFrame { .. }
        | Command::StepFrames { .. }
        | Command::Play
        | Command::Pause
        | Command::TogglePlay
        | Command::SetSpeed { .. }
        | Command::SetLooping { .. }
        | Command::SetDirection { .. }
        | Command::AddSlice { .. }
        | Command::MoveSlice { .. }
        | Command::SetOblique { .. }
        | Command::RemoveSlice { .. }
        | Command::SetSliceVisible { .. }
        | Command::SetSliceLayer { .. }
        | Command::SetLayers { .. }
        | Command::SetDisplay { .. }
        | Command::ResetDisplay
        | Command::SetCamera { .. }
        | Command::ResetCamera
        | Command::FrameAll
        | Command::SetView { .. }
        | Command::AddPick { .. }
        | Command::RemovePick { .. }
        | Command::ClearPicks
        | Command::SetPlot { .. }
        | Command::SetLod { .. }
        | Command::SetCut { .. }
        | Command::ResetCuts
        | Command::LoadView { .. }
        | Command::Advance => (),
    };
}

#[test]
fn pick_hit_example() {
    let hit: PickHit = round_trip(PICK_HIT);
    assert_eq!(hit.target, PickTarget::Rupture { segment: "seg0".into(), cell: [40, 61] });
}

#[test]
fn event_examples() {
    // §12.4 `state` and `ready` data lines.
    let ev: StateEvent = round_trip(
        r#"{"revision": 42, "origin": {"api": {"client": "claude"}}, "ops": ["move_slice"], "changed": ["slices"]}"#,
    );
    assert_eq!(Event::State(ev).name(), "state");
    let ev: ReadyEvent = round_trip(r#"{"revision": 42, "shown_frame": 51}"#);
    assert_eq!(serde_json::to_string(&ev).unwrap(), Event::Ready(ev).data_json());
    // `error` with a detail object.
    round_trip::<ApiError>(
        r#"{"code": "decode_failed", "message": "chunk 3", "detail": {"frame": 2}}"#,
    );
}

#[test]
fn error_body_examples() {
    let codes = [
        ("bad_request", 400),
        ("unauthorised", 401),
        ("forbidden", 403),
        ("not_found", 404),
        ("conflict", 409),
        ("playing", 409),
        ("invalid", 422),
        ("unavailable", 503),
        ("timeout", 504),
    ];
    for (code, http) in codes {
        let text =
            format!(r#"{{"error": {{"code": "{code}", "message": "m", "detail": {{"x": 1}}}}}}"#);
        let body: ApiErrorBody = round_trip(&text);
        assert_eq!(body.error.code.http_status(), http);
    }
}

#[test]
fn request_examples() {
    // §13.2 POST /commands, both wait modes; defaults filled in on output.
    for wait in ["none", "ready"] {
        let text = format!(
            r#"{{"commands": [{}], "if_revision": 41, "wait": "{wait}", "timeout_ms": 30000}}"#,
            COMMAND_EXAMPLES[2]
        );
        round_trip::<CommandsRequest>(&text);
    }
    // §13.2 POST /pick bodies.
    round_trip::<PickRequest>(r#"{"world_km": [16.0, 16.0, 0.0], "add": true}"#);
    round_trip::<PickRequest>(r#"{"screen_px": [800, 500], "view": "gui", "add": false}"#);
    let explicit = serde_json::json!({
        "screen_px": [10.0, 20.0],
        "view": {"camera": serde_json::to_value(Camera::default()).unwrap(), "size": [1600, 1000]},
        "add": true,
    });
    round_trip::<PickRequest>(&explicit.to_string());
    // §13.5 screenshot body, both backgrounds; the design writes `null` for the camera
    // and time overrides.
    for bg in ["dark", "light"] {
        let text = format!(
            r#"{{"width": 1600, "height": 1000, "camera": null, "time_s": null,
               "overlays": {{"colour_bar": true, "compass": true, "time": true, "labels": true, "picks": true}},
               "resolution": "target", "wait": "ready", "timeout_ms": 30000, "msaa": 1, "background": "{bg}"}}"#
        );
        round_trip::<ScreenshotRequest>(&text);
    }
    round_trip::<ScreenshotRequest>(
        r#"{"width": 800, "height": 500, "camera": {"yaw_deg": 90}, "time_s": 5.3,
            "overlays": {"colour_bar": false, "compass": true, "time": true, "labels": false, "picks": true},
            "resolution": "full", "wait": "none", "timeout_ms": 1000, "msaa": 4, "background": "light"}"#,
    );
}

#[test]
fn response_examples() {
    // §13.2 GET /health (gpu elided in the design).
    round_trip::<HealthResponse>(
        r#"{"ok": true, "version": "0.1.0", "store": "/tmp/case.svs.h5",
            "gpu": {"adapter": "llvmpipe", "backend": "vulkan", "driver": "Mesa"}}"#,
    );
    // GET /project.
    round_trip::<ProjectResponse>(r#"{"screen_px": [812.5, 431.0], "visible": true}"#);
    // POST /pick response (hit or null).
    round_trip::<PickResponse>(&format!(r#"{{"hit": {PICK_HIT}, "pick_id": 4, "revision": 43}}"#));
    round_trip::<PickResponse>(r#"{"hit": null, "pick_id": null, "revision": 43}"#);
    // GET /moment-rate.
    round_trip::<MomentRate>(
        r#"{"curve": "sw4_mu_prefiltered", "time_s": [-4.0, -3.995], "rate_nm_s": [0.0, 1.5e14],
            "m0_nm": 8.586e17, "units": "N m/s"}"#,
    );
}

#[test]
fn origin_examples() {
    round_trip::<Origin>(r#""gui""#);
    round_trip::<Origin>(r#""playback""#);
    round_trip::<Origin>(r#"{"api": {"client": "claude"}}"#);
}
