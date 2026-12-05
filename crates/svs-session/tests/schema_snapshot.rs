//! `svs_session::schema::api_schema()` is deterministic and equals the checked-in snapshot
//! `tests/snapshots/api_schema.json` (DESIGN.md §18.3). After an intended change to an API
//! type, regenerate it with `SVS_BLESS=1 cargo test -p svs-session --test schema_snapshot`
//! and review the diff.

use std::path::PathBuf;
use svs_session::schema::api_schema;

fn rendered() -> String {
    let mut s = serde_json::to_string_pretty(&api_schema()).expect("schema serialises");
    s.push('\n');
    s
}

#[test]
fn api_schema_is_deterministic() {
    let a = rendered();
    for _ in 0..3 {
        assert_eq!(rendered(), a);
    }
}

#[test]
fn api_schema_matches_snapshot() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots/api_schema.json");
    let now = rendered();
    if std::env::var_os("SVS_BLESS").is_some_and(|v| v == "1") {
        std::fs::write(&path, &now).expect("write snapshot");
        return;
    }
    let saved = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; create it with SVS_BLESS=1", path.display()));
    if saved != now {
        let line = saved.lines().zip(now.lines()).position(|(a, b)| a != b);
        panic!(
            "api_schema() differs from {} (first differing line: {:?}); if intended, \
             regenerate with SVS_BLESS=1 and review the diff",
            path.display(),
            line.map(|l| l + 1)
        );
    }
}

#[test]
fn command_schema_lists_every_op() {
    let s = api_schema();
    let text =
        serde_json::to_string(&s["$defs"]).unwrap() + &serde_json::to_string(&s["types"]).unwrap();
    for op in [
        "set_time",
        "set_frame",
        "step_frames",
        "play",
        "pause",
        "toggle_play",
        "set_speed",
        "set_looping",
        "set_direction",
        "add_slice",
        "move_slice",
        "set_oblique",
        "remove_slice",
        "set_slice_visible",
        "set_slice_layer",
        "set_layers",
        "set_display",
        "reset_display",
        "set_camera",
        "reset_camera",
        "frame_all",
        "set_view",
        "add_pick",
        "remove_pick",
        "clear_picks",
        "set_plot",
        "set_lod",
        "load_view",
        "advance",
    ] {
        assert!(text.contains(&format!("\"{op}\"")), "schema lacks op {op}");
    }
}
