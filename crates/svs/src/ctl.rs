//! `svs ctl`: one HTTP call per verb (§14.1), via ureq; finds the session through the
//! newest live discovery file unless `--url`/`--token` (or `--discovery FILE`) are given.
//! Exit codes: 0 ok; 1 API error (the server's error JSON on stderr); 2 no running
//! session found.
//!
//! `// R8:` decisions: the verb set is the WP-R8a minimum (info, state, status,
//! screenshot, cmd, time, frame, play, pause, cut, reset-cuts, camera, layer, display,
//! wait-ready); command verbs print `{"revision", "created", "notes", "ready"}` (the full
//! response with `--full`); `--wait` makes a command verb wait for readiness (`wait:
//! ready`); `cut` takes a user position in km (as `/info`'s grid gives) or `--index`.

use clap::{Args, Subcommand};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

/// `svs ctl` arguments.
#[derive(Debug, Args)]
pub struct CtlArgs {
    /// Base URL including `/api/v1` (default: from the discovery file).
    #[arg(long, global = true)]
    pub url: Option<String>,
    /// Bearer token (default: from the discovery file).
    #[arg(long, global = true)]
    pub token: Option<String>,
    /// A discovery file to use instead of the newest live one.
    #[arg(long, global = true)]
    pub discovery: Option<PathBuf>,
    /// Command verbs: wait until the new revision is ready.
    #[arg(long, global = true)]
    pub wait: bool,
    /// Wait / screenshot timeout (ms).
    #[arg(long, global = true, default_value_t = 60_000)]
    pub timeout_ms: u64,
    /// Command verbs: print the whole response (state and status).
    #[arg(long, global = true)]
    pub full: bool,
    /// The verb.
    #[command(subcommand)]
    pub verb: Verb,
}

/// A `svs ctl` verb.
#[derive(Debug, Subcommand)]
pub enum Verb {
    /// `GET /health` (no token needed).
    Health,
    /// `GET /info`: store summary.
    Info,
    /// `GET /state`: the saved view, revision and status.
    State,
    /// `GET /status`: residency and frame statistics.
    Status,
    /// `POST /screenshot`: writes a PNG.
    Screenshot {
        /// Output PNG.
        #[arg(short = 'o', long)]
        output: PathBuf,
        /// `WxH` (default: the server's `--size`).
        #[arg(long, value_parser = crate::serve::parse_size)]
        size: Option<[u32; 2]>,
        /// No colour bar, compass, time or labels.
        #[arg(long)]
        no_overlays: bool,
    },
    /// `POST /commands` with a JSON command, a list of commands or a full request body.
    Cmd {
        /// JSON.
        json: String,
    },
    /// Go to the frame nearest a time (s).
    Time {
        /// SW4 seconds.
        seconds: f64,
    },
    /// Go to a frame.
    Frame {
        /// Frame index.
        n: u32,
    },
    /// Start playback.
    Play,
    /// Stop playback.
    Pause,
    /// Move a block face: `cut <depth|east_west|north_south> <lo|hi> <km>`.
    Cut {
        /// Axis (`depth`, `east_west`/`ew`, `north_south`/`ns`).
        axis: String,
        /// `lo` or `hi`.
        side: String,
        /// User position (km): depth positive down, E–W = world Y, N–S = world X.
        km: Option<f64>,
        /// Level-0 node index instead of km.
        #[arg(long, conflicts_with = "km")]
        index: Option<u32>,
    },
    /// Restore the uncut block.
    ResetCuts,
    /// Patch the camera.
    Camera {
        /// Yaw (deg).
        #[arg(long, allow_hyphen_values = true)]
        yaw: Option<f64>,
        /// Pitch (deg; 90 = straight down, keeping the yaw: use `view map` for map north up).
        #[arg(long, allow_hyphen_values = true)]
        pitch: Option<f64>,
        /// Distance (km).
        #[arg(long)]
        distance: Option<f64>,
        /// Target `X,Y,Z` (km).
        #[arg(long, allow_hyphen_values = true)]
        target: Option<String>,
    },
    /// WP-TOPO2: a named view framed on the domain (the GUI keys): `map` (orthographic,
    /// straight down, map north up), `default`, `x`, `y` (horizontal along world +X / +Y)
    /// or `z` (straight down).
    View {
        /// `map`, `default`, `x`, `y` or `z`.
        #[arg(value_parser = ["map", "default", "x", "y", "z"])]
        name: String,
    },
    /// Turn a layer on or off: `layer rupture on`.
    Layer {
        /// Layer name (`surface`, `rupture`, `hypocentre`, `isochrones`, ...; WP-CTX2:
        /// `towns`, `stations`, `lakes`, `coast`, `rivers`, `roads`, `basins`; WP-MG2:
        /// `grid_outlines`).
        name: String,
        /// `on` or `off`.
        state: String,
    },
    /// Patch the display range.
    Display {
        /// Top of the colour range (m/s).
        #[arg(long)]
        vmax: Option<f64>,
        /// Decades shown below vmax.
        #[arg(long)]
        decades: Option<f64>,
        /// WP-TOPO: hill-shading strength of the relief, 0..1.
        #[arg(long)]
        relief_shading: Option<f32>,
        /// WP-CTX2: context label density, 0..2 (1 = up to 40 labels).
        #[arg(long)]
        label_density: Option<f32>,
        /// What the block faces show: `wave`, `vs`, `relief` or `wave_over_vs:<opacity>`.
        #[arg(long)]
        face_layer: Option<String>,
    },
    /// `GET /wait`: until the current revision is ready.
    WaitReady,
}

struct Client {
    agent: ureq::Agent,
    url: String,
    token: Option<String>,
}

enum Fail {
    Api(String),
    NoSession(String),
}

impl Client {
    fn get(&self, path: &str) -> Result<ureq::http::Response<ureq::Body>, Fail> {
        let mut r = self.agent.get(format!("{}{path}", self.url));
        if let Some(t) = &self.token {
            r = r.header("Authorization", format!("Bearer {t}"));
        }
        r.header(svs_session::HEADER_CLIENT, "svs-ctl").call().map_err(|e| self.transport(e))
    }

    fn post(&self, path: &str, body: &Value) -> Result<ureq::http::Response<ureq::Body>, Fail> {
        let mut r = self.agent.post(format!("{}{path}", self.url));
        if let Some(t) = &self.token {
            r = r.header("Authorization", format!("Bearer {t}"));
        }
        r.header(svs_session::HEADER_CLIENT, "svs-ctl")
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(|e| self.transport(e))
    }

    fn transport(&self, e: ureq::Error) -> Fail {
        match e {
            ureq::Error::Io(_) | ureq::Error::ConnectionFailed | ureq::Error::HostNotFound => {
                Fail::NoSession(format!("{}: {e}", self.url))
            }
            e => Fail::Api(format!("{}: {e}", self.url)),
        }
    }
}

/// Reads a response: JSON on 2xx, the error body as `Fail::Api` otherwise.
fn json_of(resp: ureq::http::Response<ureq::Body>) -> Result<Value, Fail> {
    let status = resp.status();
    let text = resp
        .into_body()
        .with_config()
        .limit(1 << 30)
        .read_to_string()
        .map_err(|e| Fail::Api(e.to_string()))?;
    if !status.is_success() {
        return Err(Fail::Api(if text.is_empty() { status.to_string() } else { text }));
    }
    serde_json::from_str(&text).map_err(|e| Fail::Api(format!("bad JSON from server: {e}")))
}

fn print(v: &Value) {
    println!("{}", serde_json::to_string_pretty(v).expect("serialises"));
}

fn connect(args: &CtlArgs) -> Result<Client, Fail> {
    let (url, token) = match (&args.url, &args.discovery) {
        (Some(u), _) => (u.clone(), args.token.clone()),
        (None, Some(p)) => {
            let d: svs_session::DiscoveryFile = std::fs::read_to_string(p)
                .map_err(|e| e.to_string())
                .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
                .map_err(|e| Fail::NoSession(format!("{}: {e}", p.display())))?;
            (d.url, args.token.clone().or(d.token))
        }
        (None, None) => match svs_server::discovery::newest_live() {
            Ok(Some(d)) => (d.url, args.token.clone().or(d.token)),
            Ok(None) => {
                return Err(Fail::NoSession(format!(
                    "no running session in {} (start `svs serve` or pass --url)",
                    svs_server::discovery::dir().display()
                )));
            }
            Err(e) => return Err(Fail::NoSession(e.to_string())),
        },
    };
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_millis(args.timeout_ms + 30_000)))
        .build()
        .into();
    Ok(Client { agent, url: url.trim_end_matches('/').to_owned(), token })
}

fn cut_axis(s: &str) -> Result<&'static str, Fail> {
    Ok(match s {
        "depth" | "k" | "z" => "depth",
        "east_west" | "ew" | "i" => "east_west",
        "north_south" | "ns" | "j" => "north_south",
        _ => return Err(Fail::Api(format!("unknown cut axis {s:?}"))),
    })
}

fn on_off(s: &str) -> Result<bool, Fail> {
    match s {
        "on" | "true" | "1" => Ok(true),
        "off" | "false" | "0" => Ok(false),
        _ => Err(Fail::Api(format!("expected on|off, got {s:?}"))),
    }
}

fn commands(c: &Client, args: &CtlArgs, mut body: Value) -> Result<(), Fail> {
    if args.wait && body.get("wait").is_none() {
        body["wait"] = json!("ready");
        body["timeout_ms"] = json!(args.timeout_ms);
    }
    let v = json_of(c.post("/commands", &body)?)?;
    if args.full {
        print(&v);
    } else {
        print(&json!({
            "revision": v["revision"],
            "created": v["created"],
            "notes": v["notes"],
            "ready": v["status"]["ready"],
        }));
    }
    Ok(())
}

fn one(c: &Client, args: &CtlArgs, cmd: Value) -> Result<(), Fail> {
    commands(c, args, json!({ "commands": [cmd] }))
}

fn verb(c: &Client, args: &CtlArgs) -> Result<(), Fail> {
    match &args.verb {
        Verb::Health => print(&json_of(c.get("/health")?)?),
        Verb::Info => print(&json_of(c.get("/info")?)?),
        Verb::State => print(&json_of(c.get("/state")?)?),
        Verb::Status => print(&json_of(c.get("/status")?)?),
        Verb::WaitReady => {
            print(&json_of(c.get(&format!("/wait?timeout_ms={}", args.timeout_ms))?)?);
        }
        Verb::Screenshot { output, size, no_overlays } => {
            let mut body = json!({ "timeout_ms": args.timeout_ms });
            if let Some([w, h]) = size {
                body["width"] = json!(w);
                body["height"] = json!(h);
            }
            if *no_overlays {
                body["overlays"] = json!({
                    "colour_bar": false, "compass": false, "time": false,
                    "labels": false, "picks": false
                });
            }
            let resp = c.post("/screenshot", &body)?;
            if !resp.status().is_success() {
                return json_of(resp).map(|_| ());
            }
            let h = |k: &str| {
                resp.headers().get(k).and_then(|v| v.to_str().ok()).unwrap_or("").to_owned()
            };
            let meta = json!({
                "file": output,
                "revision": h(svs_session::HEADER_REVISION).parse::<u64>().ok(),
                "frame": h(svs_session::HEADER_FRAME).parse::<u64>().ok(),
                "levels": serde_json::from_str::<Value>(&h(svs_session::HEADER_LEVELS)).ok(),
                "adapter": h(svs_session::HEADER_ADAPTER),
            });
            let png = resp
                .into_body()
                .with_config()
                .limit(1 << 30)
                .read_to_vec()
                .map_err(|e| Fail::Api(e.to_string()))?;
            std::fs::write(output, &png)
                .map_err(|e| Fail::Api(format!("{}: {e}", output.display())))?;
            print(&meta);
        }
        Verb::Cmd { json } => {
            let v: Value =
                serde_json::from_str(json).map_err(|e| Fail::Api(format!("bad JSON: {e}")))?;
            let body = match v {
                Value::Array(_) => json!({ "commands": v }),
                Value::Object(ref o) if o.contains_key("commands") => v,
                Value::Object(_) => json!({ "commands": [v] }),
                _ => return Err(Fail::Api("expected a command object or list".into())),
            };
            commands(c, args, body)?;
        }
        Verb::Time { seconds } => one(c, args, json!({"op": "set_time", "time_s": seconds}))?,
        Verb::Frame { n } => one(c, args, json!({"op": "set_frame", "frame": n}))?,
        Verb::Play => one(c, args, json!({"op": "play"}))?,
        Verb::Pause => one(c, args, json!({"op": "pause"}))?,
        Verb::ResetCuts => one(c, args, json!({"op": "reset_cuts"}))?,
        Verb::Cut { axis, side, km, index } => {
            let side = match side.as_str() {
                "lo" | "hi" => side.clone(),
                s => return Err(Fail::Api(format!("expected lo|hi, got {s:?}"))),
            };
            let to = match (km, index) {
                (Some(k), _) => json!({"position_km": k}),
                (None, Some(i)) => json!({"index": i}),
                (None, None) => return Err(Fail::Api("cut needs <km> or --index".into())),
            };
            one(
                c,
                args,
                json!({"op": "set_cut", "axis": cut_axis(axis)?, "side": side, "to": to}),
            )?;
        }
        Verb::Camera { yaw, pitch, distance, target } => {
            let mut cam = serde_json::Map::new();
            if let Some(v) = yaw {
                cam.insert("yaw_deg".into(), json!(v));
            }
            if let Some(v) = pitch {
                cam.insert("pitch_deg".into(), json!(v));
            }
            if let Some(v) = distance {
                cam.insert("distance_km".into(), json!(v));
            }
            if let Some(t) = target {
                let xyz: Result<Vec<f64>, _> = t.split(',').map(|s| s.trim().parse()).collect();
                match xyz {
                    Ok(v) if v.len() == 3 => {
                        cam.insert("target_km".into(), json!(v));
                    }
                    _ => return Err(Fail::Api(format!("--target {t:?}: expected X,Y,Z"))),
                }
            }
            one(c, args, json!({"op": "set_camera", "camera": cam}))?;
        }
        Verb::View { name } => one(c, args, json!({"op": "set_view", "view": name}))?,
        Verb::Layer { name, state } => {
            let mut layers = serde_json::Map::new();
            layers.insert(name.clone(), json!(on_off(state)?));
            one(c, args, json!({"op": "set_layers", "layers": layers}))?;
        }
        Verb::Display { vmax, decades, relief_shading, label_density, face_layer } => {
            let mut d = serde_json::Map::new();
            if let Some(v) = vmax {
                d.insert("vmax".into(), json!(v));
            }
            if let Some(v) = decades {
                d.insert("decades".into(), json!(v));
            }
            if let Some(v) = relief_shading {
                d.insert("relief_shading".into(), json!(v));
            }
            if let Some(v) = label_density {
                d.insert("label_density".into(), json!(v));
            }
            if let Some(v) = face_layer {
                let layer = match v.split_once(':') {
                    Some(("wave_over_vs", o)) => {
                        let o: f32 =
                            o.parse().map_err(|_| Fail::Api(format!("bad wave opacity {o:?}")))?;
                        json!({"wave_over_vs": {"wave_opacity": o}})
                    }
                    _ if matches!(v.as_str(), "wave" | "vs" | "relief") => json!(v),
                    _ => return Err(Fail::Api(format!("bad face layer {v:?}"))),
                };
                d.insert("face_layer".into(), layer);
            }
            one(c, args, json!({"op": "set_display", "display": d}))?;
        }
    }
    Ok(())
}

/// Runs one verb.
pub fn run(args: CtlArgs) -> ExitCode {
    let res = connect(&args).and_then(|c| verb(&c, &args));
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(Fail::Api(m)) => {
            eprintln!("{m}");
            ExitCode::from(1)
        }
        Err(Fail::NoSession(m)) => {
            eprintln!("svs ctl: {m}");
            ExitCode::from(2)
        }
    }
}
