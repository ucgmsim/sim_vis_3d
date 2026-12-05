//! In-process integration tests of the agent API (WP-R7a) on an ephemeral port over the
//! analytic `SyntheticStore`, driven by a blocking ureq client.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use svs_engine::{Budgets, Engine, EngineOptions};
use svs_render::overlay::OverlayFlags;
use svs_server::{RunningServer, ServerOptions, TokenMode};
use svs_session::SessionHandle;
use svs_store::SyntheticStore;

struct Harness {
    rt: tokio::runtime::Runtime,
    server: Option<RunningServer>,
    engine: Arc<Engine>,
    dir: PathBuf,
    agent: ureq::Agent,
}

fn gpu() -> svs_render::GpuContext {
    let gpu = svs_engine::headless_gpu().expect("headless device");
    if let Ok(want) = std::env::var("SVS_EXPECT_ADAPTER") {
        assert!(gpu.info.adapter.contains(&want), "adapter {:?} lacks {want:?}", gpu.info.adapter);
    }
    gpu
}

fn start(with_gpu: bool, name: &str) -> Harness {
    let dir = std::env::temp_dir().join(format!("svs-server-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let opts = EngineOptions {
        budgets: Budgets { ram_bytes: 1 << 30, vram_bytes: 1 << 30, decode_threads: 2 },
        viewport: [320, 200],
        auto_tick: Some(Duration::from_millis(5)),
        ..EngineOptions::default()
    };
    let engine = Engine::start(Arc::new(SyntheticStore::analytic()), with_gpu.then(gpu), opts)
        .expect("engine");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    let server = rt
        .block_on(svs_server::serve(
            engine.clone(),
            ServerOptions {
                listen: "127.0.0.1:0".parse().unwrap(),
                token: TokenMode::Given("t0ken".into()),
                default_size: [320, 200],
                discovery_dir: Some(dir.clone()),
            },
        ))
        .expect("serve");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(60)))
        .build()
        .into();
    Harness { rt, server: Some(server), engine, dir, agent }
}

impl Harness {
    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.server.as_ref().unwrap().url)
    }

    fn get(&self, path: &str) -> (u16, Value) {
        let r = self
            .agent
            .get(self.url(path))
            .header("Authorization", "Bearer t0ken")
            .call()
            .expect("request");
        read(r)
    }

    fn post(&self, path: &str, body: &str) -> (u16, Value) {
        let r = self
            .agent
            .post(self.url(path))
            .header("Authorization", "Bearer t0ken")
            .header("Content-Type", "application/json")
            .send(body)
            .expect("request");
        read(r)
    }

    fn cmd(&self, body: Value) -> (u16, Value) {
        self.post("/commands", &body.to_string())
    }

    fn shot(&self, body: Value) -> (u16, Vec<u8>, ureq::http::HeaderMap) {
        let r = self
            .agent
            .post(self.url("/screenshot"))
            .header("Authorization", "Bearer t0ken")
            .send(body.to_string())
            .expect("request");
        let st = r.status().as_u16();
        let h = r.headers().clone();
        let bytes = r.into_body().with_config().limit(1 << 28).read_to_vec().unwrap();
        (st, bytes, h)
    }

    fn stop(&mut self) {
        if let Some(s) = self.server.take() {
            self.rt.block_on(s.shutdown());
        }
        self.engine.shutdown();
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.stop();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn read(r: ureq::http::Response<ureq::Body>) -> (u16, Value) {
    let st = r.status().as_u16();
    let text = r.into_body().with_config().limit(1 << 28).read_to_string().unwrap();
    (st, serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

fn code(v: &Value) -> &str {
    v["error"]["code"].as_str().unwrap_or("<none>")
}

#[test]
fn auth_is_required_except_health() {
    let h = start(false, "auth");
    let r = h.agent.get(h.url("/health")).call().unwrap();
    let (st, v) = read(r);
    assert_eq!(st, 200);
    assert_eq!(v["ok"], true);
    for path in ["/info", "/state", "/status", "/api-schema", "/moment-rate", "/events"] {
        let (st, v) = read(h.agent.get(h.url(path)).call().unwrap());
        assert_eq!((st, code(&v)), (401, "unauthorised"), "{path} without token");
        let (st, v) =
            read(h.agent.get(h.url(path)).header("Authorization", "Bearer nope").call().unwrap());
        assert_eq!((st, code(&v)), (401, "unauthorised"), "{path} wrong token");
    }
    let (st, v) = read(h.agent.post(h.url("/commands")).send("{}").unwrap());
    assert_eq!((st, code(&v)), (401, "unauthorised"));
    // Foreign Origin and Host are refused even with the token.
    let (st, v) = read(
        h.agent
            .get(h.url("/info"))
            .header("Authorization", "Bearer t0ken")
            .header("Origin", "http://evil.example")
            .call()
            .unwrap(),
    );
    assert_eq!((st, code(&v)), (403, "forbidden"));
    let (st, v) = read(
        h.agent
            .get(h.url("/info"))
            .header("Authorization", "Bearer t0ken")
            .header("Host", "evil.example:80")
            .call()
            .unwrap(),
    );
    assert_eq!((st, code(&v)), (403, "forbidden"));
}

#[test]
fn read_endpoints_happy_path() {
    let h = start(false, "read");
    let (st, info) = h.get("/info");
    assert_eq!(st, 200);
    assert_eq!(info["grid"]["shape"], json!([40, 36, 20]));
    assert_eq!(info["frames"]["n"], 60);
    assert_eq!(info["envelope"], false);
    assert!(!info["levels"].as_array().unwrap().is_empty());
    let (st, state) = h.get("/state");
    assert_eq!(st, 200);
    assert_eq!(state["revision"], 0);
    assert!(state["state"].is_object() && state["status"].is_object());
    let (st, status) = h.get("/status");
    assert_eq!(st, 200);
    assert!(status["frame_stats"].is_object());
    let (st, schema) = h.get("/api-schema");
    assert_eq!(st, 200);
    assert!(schema.to_string().contains("InfoResponse"));
    let (st, mr) = h.get("/moment-rate");
    assert_eq!(st, 200, "{mr}");
    assert_eq!(mr["units"], "N m/s");
    assert_eq!(mr["time_s"].as_array().unwrap().len(), mr["rate_nm_s"].as_array().unwrap().len());
    let (st, v) = h.get("/moment-rate?format=npy");
    assert_eq!((st, code(&v)), (422, "invalid"));
}

#[test]
fn commands_and_error_codes() {
    let h = start(false, "cmds");
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_time", "time_s": 2.0}]}));
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["revision"], 1);
    assert!(v["state"]["time"]["frame"].as_u64().is_some());
    // Batch with if_revision.
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_frame", "frame": 3},
        {"op": "set_camera", "camera": {"yaw_deg": 10}}], "if_revision": 1}));
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["revision"], 2);
    // 409 conflict: stale if_revision; nothing applied.
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_frame", "frame": 4}], "if_revision": 1}));
    assert_eq!((st, code(&v)), (409, "conflict"), "{v}");
    assert_eq!(h.get("/state").1["revision"], 2);
    // 400 bad_request: malformed JSON, unknown op, unknown field.
    let (st, v) = h.post("/commands", "{not json");
    assert_eq!((st, code(&v)), (400, "bad_request"));
    let (st, v) = h.cmd(json!({"commands": [{"op": "fly"}]}));
    assert_eq!((st, code(&v)), (400, "bad_request"));
    let (st, v) = h.cmd(json!({"commands": [], "bogus": 1}));
    assert_eq!((st, code(&v)), (400, "bad_request"));
    // 404 not_found: unknown slice.
    let (st, v) = h.cmd(json!({"commands": [{"op": "remove_slice", "id": 999}]}));
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");
    // 422 invalid: frame ≥ nt.
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_frame", "frame": 100000}]}));
    assert_eq!((st, code(&v)), (422, "invalid"), "{v}");
    // 503 unavailable: screenshot without an adapter.
    let (st, body, _) = h.shot(json!({}));
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!((st, code(&v)), (503, "unavailable"));
    // 504 timeout: waiting for a revision that never comes.
    let (st, v) = h.get("/wait?revision=1000000&timeout_ms=100");
    assert_eq!((st, code(&v)), (504, "timeout"), "{v}");
    // 404 for an unknown route.
    let (st, v) = h.get("/series?node=1,1,1");
    assert_eq!((st, code(&v)), (404, "not_found"));
}

#[test]
fn playing_conflict_and_wait_ready() {
    let h = start(true, "play");
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_time", "time_s": 1.0}],
        "wait": "ready", "timeout_ms": 30000}));
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["status"]["ready"], true);
    assert!(v["status"]["ready_revision"].as_u64().unwrap() >= 1);
    let (st, v) = h.get("/wait?timeout_ms=30000");
    assert_eq!(st, 200, "{v}");
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_looping", "looping": true},
        {"op": "set_speed", "speed": 0.05}, {"op": "play"}], "wait": "ready"}));
    assert_eq!((st, code(&v)), (409, "playing"), "{v}");
    let (st, _) = h.cmd(json!({"commands": [{"op": "pause"}]}));
    assert_eq!(st, 200);
}

#[test]
fn screenshot_png_matches_engine_pixels() {
    let h = start(true, "shot");
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_time", "time_s": 3.0},
        {"op": "set_camera", "camera": {"yaw_deg": 30, "pitch_deg": 35}}], "wait": "ready"}));
    assert_eq!(st, 200, "{v}");
    let (st, png, headers) = h.shot(json!({"width": 256, "height": 160, "timeout_ms": 30000}));
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&png));
    assert_eq!(headers.get("content-type").unwrap(), "image/png");
    assert_eq!(headers.get("x-svs-revision").unwrap(), "1");
    let img = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
        .expect("decodable PNG")
        .to_rgba8();
    assert_eq!(img.dimensions(), (256, 160));
    let all = OverlayFlags { colour_bar: true, compass: true, time: true, labels: true };
    let (direct, meta) = h
        .engine
        .screenshot_rgba_with(256, 160, Some(all), Duration::from_secs(30))
        .expect("engine screenshot");
    assert_eq!(meta.revision, 1);
    assert!(img.as_raw() == &direct, "API PNG pixels differ from Engine::screenshot_rgba_with");
    // The default size is the server's, and overlays can be turned off.
    let (st, png, _) = h.shot(json!({"overlays": {"colour_bar": false, "compass": false,
        "time": false, "labels": false, "picks": false}}));
    assert_eq!(st, 200);
    let off = image::load_from_memory(&png).unwrap().to_rgba8();
    assert_eq!(off.dimensions(), (320, 200));
    // 422 for an absurd size.
    let (st, _, _) = h.shot(json!({"width": 0, "height": 10}));
    assert_eq!(st, 422);
}

fn next_event(lines: &mut impl Iterator<Item = std::io::Result<String>>) -> (String, u64, String) {
    let (mut name, mut id, mut data) = (String::new(), 0, String::new());
    for line in lines {
        let line = line.expect("sse line");
        if line.is_empty() {
            if !name.is_empty() {
                return (name, id, data);
            }
            continue;
        }
        if let Some(v) = line.strip_prefix("event: ") {
            name = v.into();
        } else if let Some(v) = line.strip_prefix("id: ") {
            id = v.parse().unwrap();
        } else if let Some(v) = line.strip_prefix("data: ") {
            data = v.into();
        }
    }
    panic!("stream ended");
}

fn sse(h: &Harness, last: Option<u64>) -> impl Iterator<Item = std::io::Result<String>> {
    let mut r = h.agent.get(h.url("/events")).header("Authorization", "Bearer t0ken");
    if let Some(l) = last {
        r = r.header("Last-Event-ID", l.to_string());
    }
    let resp = r.call().expect("events");
    assert_eq!(resp.status().as_u16(), 200);
    assert!(
        resp.headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    BufReader::new(resp.into_body().into_reader()).lines()
}

#[test]
fn sse_delivers_and_resumes() {
    let h = start(false, "sse");
    let mut lines = sse(&h, None);
    let (st, v) = h.cmd(json!({"commands": [{"op": "set_time", "time_s": 2.0}]}));
    assert_eq!(st, 200, "{v}");
    let ev = loop {
        let e = next_event(&mut lines);
        if e.0 == "state" {
            break e;
        }
    };
    assert_eq!(ev.1, 1);
    let data: Value = serde_json::from_str(&ev.2).unwrap();
    assert_eq!(data["revision"], 1);
    assert_eq!(data["ops"], json!(["set_time"]));
    // Two more revisions while disconnected, then resume after revision 1.
    drop(lines);
    for f in [5, 6] {
        assert_eq!(h.cmd(json!({"commands": [{"op": "set_frame", "frame": f}]})).0, 200);
    }
    let mut lines = sse(&h, Some(1));
    let mut got = Vec::new();
    while got.len() < 2 {
        let e = next_event(&mut lines);
        if e.0 == "state" {
            got.push(e.1);
        }
    }
    assert_eq!(got, vec![2, 3]);
    // `?since=` works too.
    let r = h
        .agent
        .get(h.url("/events?since=2"))
        .header("Authorization", "Bearer t0ken")
        .call()
        .unwrap();
    let mut lines = BufReader::new(r.into_body().into_reader()).lines();
    let e = loop {
        let e = next_event(&mut lines);
        if e.0 == "state" {
            break e;
        }
    };
    assert_eq!(e.1, 3);
}

#[test]
fn discovery_file_lifecycle() {
    let mut h = start(false, "disc");
    let s = h.server.as_ref().unwrap();
    let path = s.discovery_path.clone();
    assert!(path.starts_with(&h.dir));
    assert_eq!(
        path.file_name().unwrap().to_str().unwrap(),
        format!("session-{}.json", std::process::id())
    );
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let d: svs_session::DiscoveryFile =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(d.url, s.url);
    assert!(d.url.starts_with("http://127.0.0.1:") && d.url.ends_with("/api/v1"));
    assert_eq!(d.token.as_deref(), Some("t0ken"));
    assert_eq!(d.pid, std::process::id());
    assert_eq!(d.store, h.engine.scene().store_path);
    assert!(d.started_utc.ends_with('Z') && d.started_utc.len() == 20, "{}", d.started_utc);
    let live = svs_server::discovery::newest_live_in(&h.dir).unwrap().unwrap();
    assert_eq!(live, d);
    let url = s.url.clone();
    h.stop();
    assert!(!path.exists(), "discovery file removed at shutdown");
    assert!(svs_server::discovery::newest_live_in(&h.dir).unwrap().is_none());
    // And nothing listens any more.
    assert!(h.agent.get(format!("{url}/health")).call().is_err());
}

#[test]
fn generated_tokens_are_random_128_bit() {
    let engine = Engine::start(
        Arc::new(SyntheticStore::analytic()),
        None,
        EngineOptions { auto_tick: None, ..EngineOptions::default() },
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let dir = std::env::temp_dir().join(format!("svs-server-test-{}-tok", std::process::id()));
    let mut tokens = Vec::new();
    for _ in 0..2 {
        let s = rt
            .block_on(svs_server::serve(
                engine.clone(),
                ServerOptions {
                    listen: "127.0.0.1:0".parse().unwrap(),
                    discovery_dir: Some(dir.clone()),
                    ..ServerOptions::default()
                },
            ))
            .unwrap();
        assert_eq!(s.token.len(), 32);
        tokens.push(s.token.clone());
        rt.block_on(s.shutdown());
    }
    assert_ne!(tokens[0], tokens[1]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// WP-CTX2: `/info` carries the context counts and attribution; absent without context.
#[test]
fn info_reports_the_context() {
    let opts = EngineOptions { viewport: [64, 48], ..EngineOptions::default() };
    let engine =
        Engine::start(Arc::new(SyntheticStore::analytic().with_context()), None, opts).unwrap();
    let info = serde_json::to_value(svs_server::info_of(&engine)).unwrap();
    let c = &info["context"];
    assert_eq!(c["towns"], 4);
    assert_eq!(c["stations"], 1);
    assert_eq!(c["lines"]["lake"], 1);
    assert_eq!(c["basin_names"], json!(["Wanaka"]));
    assert!(c["attribution"].as_str().unwrap().contains("Synthetic"));
    engine.shutdown();
    let plain = Engine::start(Arc::new(SyntheticStore::analytic()), None, EngineOptions::default())
        .unwrap();
    assert!(serde_json::to_value(svs_server::info_of(&plain)).unwrap().get("context").is_none());
    plain.shutdown();
}
