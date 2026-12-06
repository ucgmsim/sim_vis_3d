//! `svs render` on both fixture stores (needs a GPU adapter, as the other screenshot tests),
//! and the two-command CLI.

use std::path::PathBuf;
use std::process::{Command, Output};

const SVS: &str = env!("CARGO_BIN_EXE_svs");

fn store(name: &str) -> String {
    format!("{}/../../testdata/stores/{name}.svs.h5", env!("CARGO_MANIFEST_DIR"))
}

fn render(args: &[&str]) -> Output {
    Command::new(SVS).arg("render").args(args).output().expect("run svs render")
}

fn ok(out: Output) -> Output {
    assert!(out.status.success(), "svs render failed: {}", String::from_utf8_lossy(&out.stderr));
    out
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("svs-render-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

#[test]
fn renders_a_png_of_the_requested_size_reproducibly() {
    for name in ["fake_single", "fake_multigrid"] {
        let s = store(name);
        let (a, b) = (tmp(&format!("{name}.a.png")), tmp(&format!("{name}.b.png")));
        let state = r#"{"cuts":{"depth_km":[null,0.5]},"slices":[{"north_km":1.0}]}"#;
        for p in [&a, &b] {
            ok(render(&[&s, "--size", "320x200", "--state", state, "-o", p.to_str().unwrap()]));
        }
        let img = image::open(&a).unwrap();
        assert_eq!((img.width(), img.height()), (320, 200), "{name}");
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap(), "{name}: two runs");
    }
}

#[test]
fn print_state_reloads_to_the_same_state_and_set_applies() {
    for name in ["fake_single", "fake_multigrid"] {
        let s = store(name);
        let first = ok(render(&[
            &s,
            "--print-state",
            "--view",
            "map",
            "--time",
            "1e6",
            "--set",
            "display.vmax=0.3",
            "--set",
            r#"slices=[{"depth_km":0.33}]"#,
        ]));
        let text = String::from_utf8(first.stdout).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["display"]["vmax"], 0.3, "{name}");
        assert_eq!(v["camera"]["pitch_deg"], 90.0, "{name}");
        assert_eq!(v["slices"].as_array().unwrap().len(), 1, "{name}");
        assert!(!first.stderr.is_empty(), "{name}: clamp notes on stderr");
        let again = ok(render(&[&s, "--print-state", "--state", &text]));
        assert_eq!(String::from_utf8(again.stdout).unwrap(), text, "{name}");
        assert!(again.stderr.is_empty(), "{name}: {}", String::from_utf8_lossy(&again.stderr));
    }
}

#[test]
fn unknown_fields_and_bad_stores_are_errors() {
    let s = store("fake_single");
    let out = render(&[&s, "--print-state", "--state", r#"{"layers":{"river":true}}"#]);
    assert_eq!(out.status.code(), Some(1));
    let out = render(&[&s, "--print-state", "--set", "display.colour=1"]);
    assert_eq!(out.status.code(), Some(1));
    let out = render(&["/nonexistent.svs.h5", "-o", tmp("x.png").to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn state_from_a_file_or_stdin_matches_inline_and_changes_the_picture() {
    use std::io::Write;
    let s = store("fake_multigrid");
    let state = r#"{"time_s":1.0,"view":"map","layers":{"labels":false}}"#;
    let file = tmp("state.json");
    std::fs::write(&file, state).unwrap();
    let png = |tag: &str| tmp(&format!("state-{tag}.png"));
    let (inline, from_file, from_stdin, other) =
        (png("inline"), png("file"), png("stdin"), png("other"));
    ok(render(&[&s, "--size", "240x160", "--state", state, "-o", inline.to_str().unwrap()]));
    ok(render(&[
        &s,
        "--size",
        "240x160",
        "--state",
        file.to_str().unwrap(),
        "-o",
        from_file.to_str().unwrap(),
    ]));
    let mut child = Command::new(SVS)
        .args([
            "render",
            &s,
            "--size",
            "240x160",
            "--state",
            "-",
            "-o",
            from_stdin.to_str().unwrap(),
        ])
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(state.as_bytes()).unwrap();
    assert!(child.wait().unwrap().success());
    ok(render(&[
        &s,
        "--size",
        "240x160",
        "--state",
        state,
        "--view",
        "default",
        "-o",
        other.to_str().unwrap(),
    ]));
    let read = |p: &PathBuf| std::fs::read(p).unwrap();
    assert_eq!(read(&inline), read(&from_file));
    assert_eq!(read(&inline), read(&from_stdin));
    assert_ne!(read(&inline), read(&other), "--view after --state changes the camera");
}

#[test]
fn the_binary_has_exactly_view_and_render() {
    let out = Command::new(SVS).arg("--help").output().unwrap();
    assert!(out.status.success());
    let help = String::from_utf8(out.stdout).unwrap();
    let commands: Vec<&str> = help
        .split("Commands:")
        .nth(1)
        .unwrap()
        .lines()
        .skip(1)
        .take_while(|l| !l.trim().is_empty())
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert_eq!(commands, ["view", "render", "help"], "{help}");
    for gone in ["serve", "ctl", "check-store"] {
        let out = Command::new(SVS).arg(gone).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{gone}");
    }
}

#[test]
fn view_refuses_a_bad_state_before_opening_a_window() {
    let s = store("fake_single");
    for state in ["{not json", "/nonexistent/state.json"] {
        let out = Command::new(SVS).args(["view", &s, "--state", state]).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{state}");
        assert!(String::from_utf8_lossy(&out.stderr).starts_with("svs view: "), "{state}");
    }
    let out = Command::new(SVS).args(["view", &s, "--size", "0x10"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}

mod fixpoint {
    use super::{ok, render, store};
    use proptest::prelude::*;
    use serde_json::json;

    proptest! {
        // Each case spawns the binary twice: keep it small.
        #![proptest_config(ProptestConfig { cases: 12, failure_persistence: None, ..ProptestConfig::default() })]

        /// `render --print-state ARGS` prints a state that, given back with `--state`, reprints
        /// itself byte for byte without any note, for arbitrary partial states, `--view`,
        /// `--time` and `--set` on either fixture store.
        #[test]
        fn print_state_fixpoint(
            multigrid in any::<bool>(),
            depth_cut in proptest::option::of(-0.5f64..3.0),
            slice in proptest::option::of((0..3usize, -0.5f64..3.0)),
            view in proptest::option::of(0..5usize),
            time in proptest::option::of(0.0f64..20.0),
            vmax in proptest::option::of(-0.5f64..2.0),
            yaw in proptest::option::of(-400.0f64..400.0),
        ) {
            let s = store(if multigrid { "fake_multigrid" } else { "fake_single" });
            let mut state = json!({});
            if let Some(km) = depth_cut {
                state["cuts"]["depth_km"] = json!([null, km]);
            }
            if let Some((a, km)) = slice {
                state["slices"] = json!([{ ["depth_km", "north_km", "east_km"][a]: km }]);
            }
            if let Some(y) = yaw {
                state["camera"]["yaw_deg"] = json!(y);
            }
            let state = state.to_string();
            let (time, vmax) = (time.map(|t| t.to_string()), vmax.map(|v| format!("display.vmax={v}")));
            let mut args = vec![s.as_str(), "--print-state", "--state", &state];
            if let Some(v) = view {
                args.extend(["--view", ["default", "map", "x", "y", "z"][v]]);
            }
            if let Some(t) = &time {
                args.extend(["--time", t]);
            }
            if let Some(v) = &vmax {
                args.extend(["--set", v]);
            }
            let first = String::from_utf8(ok(render(&args)).stdout).unwrap();
            let again = ok(render(&[&s, "--print-state", "--state", &first]));
            prop_assert_eq!(String::from_utf8(again.stdout).unwrap(), first);
            prop_assert!(again.stderr.is_empty(), "{}", String::from_utf8_lossy(&again.stderr));
        }
    }
}
