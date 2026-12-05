//! `svs render` on both fixture stores (needs a GPU adapter, as the other screenshot tests).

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
