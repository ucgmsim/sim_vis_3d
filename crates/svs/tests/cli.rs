//! CLI tests (WP-R8a): spawn `svs serve --synthetic` on an ephemeral port and drive it
//! with `svs ctl` (through the discovery file and through `--url`/`--token`).

use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

const SVS: &str = env!("CARGO_BIN_EXE_svs");

struct Served {
    child: Child,
    runtime: PathBuf,
    url: String,
    token: String,
    discovery: PathBuf,
}

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.runtime);
    }
}

fn serve(name: &str) -> Served {
    let runtime = std::env::temp_dir().join(format!("svs-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&runtime);
    std::fs::create_dir_all(&runtime).unwrap();
    let mut child = Command::new(SVS)
        .args(["serve", "--synthetic", "--port", "0", "--size", "320x200"])
        .env("XDG_RUNTIME_DIR", &runtime)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn svs serve");
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let v: Value = serde_json::from_str(&line).unwrap_or_else(|e| panic!("{line:?}: {e}"));
    Served {
        child,
        runtime,
        url: v["url"].as_str().unwrap().into(),
        token: v["token"].as_str().unwrap().into(),
        discovery: v["discovery"].as_str().unwrap().into(),
    }
}

fn ctl_in(runtime: &Path, args: &[&str]) -> Output {
    Command::new(SVS)
        .arg("ctl")
        .args(args)
        .env("XDG_RUNTIME_DIR", runtime)
        .output()
        .expect("run svs ctl")
}

fn ok_json(o: &Output) -> Value {
    assert!(
        o.status.success(),
        "exit {:?}\nstdout {}\nstderr {}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(&o.stdout).expect("JSON on stdout")
}

#[test]
fn serve_and_drive_with_ctl() {
    let s = serve("drive");
    assert!(s.url.starts_with("http://127.0.0.1:"));
    assert!(s.discovery.starts_with(&s.runtime));
    let ctl = |args: &[&str]| ctl_in(&s.runtime, args);

    let info = ok_json(&ctl(&["info"]));
    assert_eq!(info["frames"]["n"], 60);
    assert_eq!(ok_json(&ctl(&["state"]))["revision"], 0);
    assert!(ok_json(&ctl(&["status"]))["frame_stats"].is_object());

    let mut rev = 0;
    let mut step = |args: &[&str]| {
        let v = ok_json(&ctl(args));
        rev += 1;
        assert_eq!(v["revision"], rev, "{args:?}: {v}");
        v
    };
    step(&["time", "2.5"]);
    step(&["frame", "7"]);
    step(&["play"]);
    step(&["pause"]);
    step(&["cut", "ew", "lo", "1.0"]);
    step(&["cut", "depth", "hi", "--index", "5"]);
    step(&["reset-cuts"]);
    step(&["camera", "--yaw", "-30", "--pitch", "40", "--distance", "20"]);
    step(&["layer", "rupture", "on"]);
    step(&["display", "--vmax", "0.5", "--decades", "2"]);
    let v = step(&["--wait", "cmd", r#"[{"op":"set_time","time_s":1.0}]"#]);
    assert_eq!(v["ready"], true);
    step(&["cmd", r#"{"op":"set_frame","frame":2}"#]);
    let st = ok_json(&ctl(&["state"]));
    assert_eq!(st["revision"], 12);
    assert_eq!(st["state"]["time"]["frame"], 2);
    assert_eq!(st["state"]["layers"]["rupture"], true);
    ok_json(&ctl(&["wait-ready"]));

    let png = s.runtime.join("shot.png");
    let meta = ok_json(&ctl(&["screenshot", "-o", png.to_str().unwrap(), "--size", "200x120"]));
    assert_eq!(meta["revision"], 12);
    let img = image::open(&png).expect("PNG").to_rgba8();
    assert_eq!(img.dimensions(), (200, 120));
    ok_json(&ctl(&["screenshot", "-o", png.to_str().unwrap(), "--no-overlays"]));
    assert_eq!(image::open(&png).unwrap().to_rgba8().dimensions(), (320, 200));

    // API errors: exit 1 with the server's error JSON on stderr.
    let o = ctl(&["frame", "100000"]);
    assert_eq!(o.status.code(), Some(1));
    let e: Value = serde_json::from_slice(&o.stderr).expect("error JSON");
    assert_eq!(e["error"]["code"], "invalid");
    let o = ctl(&["cmd", r#"{"op":"fly"}"#]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("bad_request"));

    // Explicit --url/--token, from a directory with no discovery file.
    let empty = s.runtime.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let o = ctl_in(&empty, &["--url", &s.url, "--token", &s.token, "info"]);
    assert_eq!(ok_json(&o)["frames"]["n"], 60);
    let o = ctl_in(&empty, &["--url", &s.url, "--token", "wrong", "info"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("unauthorised"));
    // No session: exit 2.
    let o = ctl_in(&empty, &["info"]);
    assert_eq!(o.status.code(), Some(2), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn sigterm_shuts_down_cleanly() {
    let mut s = serve("term");
    assert!(s.discovery.exists());
    let pid = s.child.id().to_string();
    let st = Command::new("kill").args(["-TERM", &pid]).status().unwrap();
    assert!(st.success());
    let status = s.child.wait().unwrap();
    assert!(status.success(), "{status:?}");
    assert!(!s.discovery.exists(), "discovery file removed");
    let o = ctl_in(&s.runtime, &["info"]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn check_store_and_api_schema() {
    let o = Command::new(SVS).arg("api-schema").output().unwrap();
    assert!(o.status.success());
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(v.to_string().contains("CommandsRequest"));
    let o = Command::new(SVS).args(["check-store", "/nonexistent.svs.h5"]).output().unwrap();
    assert!(!o.status.success());
}
