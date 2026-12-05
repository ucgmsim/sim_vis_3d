//! The agent API (DESIGN.md §13, revised by §26–§30) on axum: routes under `/api/v1`,
//! bearer-token auth, Host/Origin checks, SSE events, the discovery file.
//!
//! Owner: WP-R7a. Routes: `GET /health` (no token), `GET /info`, `GET /state`,
//! `POST /commands`, `GET /status`, `GET /wait`, `POST /screenshot`, `GET /moment-rate`,
//! `GET /events` (SSE), `GET /api-schema`. No series, receiver or pick-series routes (§26.2).
//!
//! `// R7:` decisions (design silent or overridden):
//! - Flags follow the work package, not §13.7: `--bind ADDR` and `--port N` instead of
//!   `--listen`; any non-loopback bind must be asked for explicitly, `0.0.0.0` included
//!   (no separate `--listen-all`). The token is generated unless given (`TokenMode::Given`).
//! - `/health` is the only route without a token (liveness probes, `svs ctl` discovery).
//! - SSE ids: `state`/`ready` events carry their revision, `status` events the status's
//!   `planned_revision`; resume (`Last-Event-ID` or `?since=`) replays the engine's ring
//!   after that revision, then streams live events (state/ready already replayed skipped).
//! - `POST /screenshot` with no `width`/`height` uses the server's `--size`.
//! - The discovery directory can be overridden ([`ServerOptions::discovery_dir`]) so
//!   in-process tests, which share one pid, do not collide.

use axum::body::Bytes;
use axum::extract::{Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use svs_engine::Engine;
use svs_session::{
    API_PREFIX, ApiError, ApiErrorBody, CommandBatch, CommandsRequest, CommandsResponse,
    DiscoveryFile, ErrorCode, Event, FramesInfo, GridInfo, HealthResponse, InfoResponse,
    LevelSummary, MomentRateQuery, Origin, ReliefInfo, SavedView, SessionHandle, StateResponse,
    WaitMode, WaitQuery, WaitResponse,
};
use tokio::sync::watch;

/// Errors starting the server.
#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    /// Bind or I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Refused configuration.
    #[error("{0}")]
    Config(String),
}

/// Where the token comes from (§13.7).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum TokenMode {
    /// A fresh 128-bit token per run.
    #[default]
    Generate,
    /// Given on the command line (`--token`).
    Given(String),
    /// Read from a file (`--token-file`).
    File(PathBuf),
}

/// Server options.
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// Bind address; port 0 picks a free one. Default `127.0.0.1:7878`.
    pub listen: SocketAddr,
    /// Token source.
    pub token: TokenMode,
    /// Default screenshot size (`--size`).
    pub default_size: [u32; 2],
    /// Directory of the discovery file; `None` = [`discovery::dir`].
    pub discovery_dir: Option<PathBuf>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        ServerOptions {
            listen: svs_session::DEFAULT_LISTEN.parse().expect("default address"),
            token: TokenMode::Generate,
            default_size: [1600, 1000],
            discovery_dir: None,
        }
    }
}

/// A running server.
pub struct RunningServer {
    /// Bound address (actual port).
    pub addr: SocketAddr,
    /// Base URL including `/api/v1`.
    pub url: String,
    /// The bearer token.
    pub token: String,
    /// The discovery file written.
    pub discovery_path: PathBuf,
    stop: watch::Sender<bool>,
    task: Mutex<Option<tokio::task::JoinHandle<std::io::Result<()>>>>,
}

impl RunningServer {
    /// Stops accepting, ends open SSE streams, waits for in-flight requests and removes the
    /// discovery file.
    pub async fn shutdown(&self) {
        let _ = self.stop.send(true);
        let task = self.task.lock().expect("task lock").take();
        if let Some(t) = task {
            let _ = t.await;
        }
        let _ = std::fs::remove_file(&self.discovery_path);
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        let _ = self.stop.send(true);
        let _ = std::fs::remove_file(&self.discovery_path);
    }
}

/// Router configuration.
#[derive(Debug, Clone)]
pub struct RouterConfig {
    /// Required bearer token.
    pub token: String,
    /// Bound address (Host check).
    pub bound: SocketAddr,
    /// Default screenshot size.
    pub default_size: [u32; 2],
}

#[derive(Clone)]
struct AppState {
    engine: Arc<Engine>,
    cfg: Arc<RouterConfig>,
    stop: watch::Receiver<bool>,
}

fn random_token() -> std::io::Result<String> {
    use std::io::Read;
    let mut b = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

/// Binds, writes the discovery file and serves on the caller's tokio runtime until
/// [`RunningServer::shutdown`].
pub async fn serve(
    engine: Arc<Engine>,
    options: ServerOptions,
) -> Result<RunningServer, ServerError> {
    let token = match &options.token {
        TokenMode::Generate => random_token()?,
        TokenMode::Given(t) => t.clone(),
        TokenMode::File(p) => std::fs::read_to_string(p)?.trim().to_owned(),
    };
    if token.is_empty() {
        return Err(ServerError::Config("empty token".into()));
    }
    let listener = tokio::net::TcpListener::bind(options.listen).await?;
    let addr = listener.local_addr()?;
    let url = format!("http://{addr}{API_PREFIX}");
    let (stop_tx, stop_rx) = watch::channel(false);
    let cfg =
        RouterConfig { token: token.clone(), bound: addr, default_size: options.default_size };
    let app = router_with_stop(engine.clone(), cfg, stop_rx.clone());
    let file = DiscoveryFile {
        url: url.clone(),
        token: Some(token.clone()),
        pid: std::process::id(),
        store: engine.scene().store_path.clone(),
        started_utc: discovery::now_utc(),
    };
    let dir = options.discovery_dir.clone().unwrap_or_else(discovery::dir);
    let discovery_path = discovery::write_in(&dir, &file)?;
    let mut stop = stop_rx;
    let task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stop.wait_for(|s| *s).await;
            })
            .await
    });
    Ok(RunningServer {
        addr,
        url,
        token,
        discovery_path,
        stop: stop_tx,
        task: Mutex::new(Some(task)),
    })
}

/// The router (exposed for in-process tests). SSE streams end when the process does.
pub fn router(engine: Arc<Engine>, cfg: RouterConfig) -> Router {
    let (tx, rx) = watch::channel(false);
    std::mem::forget(tx); // never signalled: streams live as long as the router
    router_with_stop(engine, cfg, rx)
}

fn router_with_stop(engine: Arc<Engine>, cfg: RouterConfig, stop: watch::Receiver<bool>) -> Router {
    let state = AppState { engine, cfg: Arc::new(cfg), stop };
    let authed = Router::new()
        .route("/info", get(info))
        .route("/state", get(get_state))
        .route("/commands", post(commands))
        .route("/status", get(status))
        .route("/wait", get(wait))
        .route("/screenshot", post(screenshot))
        .route("/moment-rate", get(moment_rate))
        .route("/events", get(events))
        .route("/api-schema", get(api_schema))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth));
    let api = Router::new().route("/health", get(health)).merge(authed);
    Router::new()
        .nest(API_PREFIX, api)
        .fallback(|| async { err(ErrorCode::NotFound, "no such route") })
        .layer(middleware::from_fn_with_state(state.clone(), host_origin))
        .with_state(state)
}

// ---------------------------------------------------------------------------------------
// errors and guards
// ---------------------------------------------------------------------------------------

struct ApiFail(ApiError);

impl From<ApiError> for ApiFail {
    fn from(e: ApiError) -> Self {
        ApiFail(e)
    }
}

impl IntoResponse for ApiFail {
    fn into_response(self) -> Response {
        let code = StatusCode::from_u16(self.0.code.http_status())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (code, Json(ApiErrorBody { error: self.0 })).into_response()
    }
}

fn err(code: ErrorCode, msg: impl Into<String>) -> ApiFail {
    ApiFail(ApiError::new(code, msg))
}

/// §13.7: refuse a foreign `Host` or `Origin` (DNS rebinding, browsers).
async fn host_origin(State(s): State<AppState>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    let name = host_name(host);
    let bound_ip = s.cfg.bound.ip().to_string();
    let ok_host = name == "localhost"
        || name == "127.0.0.1"
        || name == "::1"
        || name == bound_ip
        || host.is_empty();
    if !ok_host {
        return err(ErrorCode::Forbidden, format!("Host {host:?} refused")).into_response();
    }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let o = origin.to_str().unwrap_or("");
        if o != format!("http://{host}") {
            return err(ErrorCode::Forbidden, format!("Origin {o:?} refused")).into_response();
        }
    }
    next.run(req).await
}

fn host_name(host: &str) -> &str {
    if let Some(rest) = host.strip_prefix('[') {
        return rest.split(']').next().unwrap_or("");
    }
    host.rsplit_once(':').map_or(host, |(h, _)| h)
}

async fn auth(State(s): State<AppState>, req: Request, next: Next) -> Response {
    let got = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer "));
    match got {
        Some(t) if constant_eq(t.as_bytes(), s.cfg.token.as_bytes()) => next.run(req).await,
        Some(_) => err(ErrorCode::Unauthorised, "wrong bearer token").into_response(),
        None => err(ErrorCode::Unauthorised, "missing bearer token").into_response(),
    }
}

fn constant_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn origin_of(headers: &HeaderMap) -> Origin {
    let client = headers
        .get(svs_session::HEADER_CLIENT)
        .and_then(|h| h.to_str().ok())
        .unwrap_or("api")
        .to_owned();
    Origin::Api { client }
}

fn parse_json<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, ApiFail> {
    serde_json::from_slice(body).map_err(|e| err(ErrorCode::BadRequest, e.to_string()))
}

// ---------------------------------------------------------------------------------------
// routes
// ---------------------------------------------------------------------------------------

async fn health(State(s): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        ok: true,
        version: env!("CARGO_PKG_VERSION").into(),
        store: s.engine.scene().store_path.clone(),
        gpu: s.engine.gpu().map(|g| g.info.clone()),
    })
}

/// The world frame of §3 (the store's root `world_frame` attribute).
pub const WORLD_FRAME: &str = "X=y/1000,Y=x/1000,Z=-z/1000 km";

/// `GET /info` body built from the scene and the store's layout attribute.
pub fn info_of(engine: &Engine) -> InfoResponse {
    let sc = engine.scene();
    let layout: serde_json::Value = engine
        .store()
        .meta()
        .layout_json
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or(serde_json::Value::Null);
    let meta = engine.store().meta();
    let envelope = meta.time_aggregate == "max";
    let ts = &sc.frame_times_s;
    let units: BTreeMap<String, String> = [
        ("mag", "m/s"),
        ("position", "km"),
        ("time", "s"),
        ("angle", "deg"),
        ("moment_rate", "N m/s"),
    ]
    .into_iter()
    .map(|(a, b)| (a.to_owned(), b.to_owned()))
    .collect();
    InfoResponse {
        store: sc.store_path.clone(),
        format_version: sc.format_version,
        grid: GridInfo {
            h_m: sc.grid.h_m[0],
            origin_m: sc.grid.origin_m,
            shape: sc.grid.shape.map(|n| n as u32),
            azimuth_deg: sc.georef.azimuth_deg,
        },
        levels: sc
            .levels
            .iter()
            .map(|l| LevelSummary {
                level: l.level,
                factors: l.factors,
                shape: l.shape.map(|n| n as u32),
            })
            .collect(),
        volume_finest_level: sc.volume_finest_level,
        volume_spacing_m: sc.volume_spacing_m(),
        surface_spacing_m: sc.grid.h_m[0],
        frames: FramesInfo {
            n: ts.len() as u32,
            t0_s: ts.first().copied().unwrap_or(0.0),
            dt_s: if ts.len() > 1 {
                (ts[ts.len() - 1] - ts[0]) / (ts.len() - 1) as f64
            } else {
                0.0
            },
        },
        display: sc.display.clone(),
        vs_range_m_s: sc.vs_range_m_s,
        vp_max_m_s: sc.vp_max_m_s,
        rupture: sc.rupture.clone(),
        context: sc.context_summary.clone(),
        units,
        world_frame: WORLD_FRAME.into(),
        layout,
        envelope,
        time_stride: meta.time_stride,
        time_aggregate: meta.time_aggregate.clone(),
        grids: svs_session::GridSummary::of_scene(sc),
        // WP-MG2: a flat multi-grid store's depth-only relief is not reported.
        relief: sc.topography.as_deref().filter(|_| sc.curvilinear).map(|t| ReliefInfo {
            elevation_range_m: t.elevation_range_m(),
            layer_weight: if t.layer_weight_fallback { "linear_fallback" } else { "stored" }.into(),
        }),
    }
}

async fn info(State(s): State<AppState>) -> Json<InfoResponse> {
    Json(info_of(&s.engine))
}

async fn get_state(State(s): State<AppState>) -> Json<StateResponse> {
    let snap = s.engine.snapshot();
    Json(StateResponse {
        view: SavedView::capture(s.engine.scene(), &snap.state),
        revision: snap.revision,
        status: (*s.engine.status()).clone(),
    })
}

async fn status(State(s): State<AppState>) -> Json<svs_session::Status> {
    Json((*s.engine.status()).clone())
}

async fn commands(
    State(s): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<CommandsResponse>, ApiFail> {
    let req: CommandsRequest = parse_json(&body)?;
    let applied = s
        .engine
        .submit(
            origin_of(&headers),
            CommandBatch { commands: req.commands, if_revision: req.if_revision },
        )
        .map_err(ApiError::from)?;
    let status = if req.wait == WaitMode::Ready {
        s.engine.wait_ready(applied.revision, Duration::from_millis(req.timeout_ms), false).await?
    } else {
        s.engine.status()
    };
    Ok(Json(CommandsResponse {
        revision: applied.revision,
        created: applied.created,
        notes: applied.notes,
        state: s.engine.snapshot().state.clone(),
        status: (*status).clone(),
    }))
}

async fn wait(
    State(s): State<AppState>,
    Query(q): Query<WaitQuery>,
) -> Result<Json<WaitResponse>, ApiFail> {
    let revision = q.revision.unwrap_or_else(|| s.engine.snapshot().revision);
    let timeout = Duration::from_millis(q.timeout_ms.unwrap_or(svs_session::DEFAULT_TIMEOUT_MS));
    let st = s.engine.wait_ready(revision, timeout, q.allow_playing).await?;
    Ok(Json(WaitResponse { revision, status: (*st).clone() }))
}

/// Largest screenshot side accepted (px).
pub const MAX_SCREENSHOT_SIDE: u32 = 8192;

async fn screenshot(State(s): State<AppState>, body: Bytes) -> Result<Response, ApiFail> {
    let mut v: serde_json::Value =
        if body.is_empty() { serde_json::json!({}) } else { parse_json(&body)? };
    let obj = v
        .as_object_mut()
        .ok_or_else(|| err(ErrorCode::BadRequest, "screenshot body must be an object"))?;
    let [w, h] = s.cfg.default_size;
    obj.entry("width").or_insert(w.into());
    obj.entry("height").or_insert(h.into());
    let req: svs_session::ScreenshotRequest = serde_json::from_value(v)
        .map_err(|e| ApiFail(ApiError::new(ErrorCode::BadRequest, e.to_string())))?;
    for d in [req.width, req.height] {
        if d == 0 || d > MAX_SCREENSHOT_SIDE {
            return Err(err(
                ErrorCode::Invalid,
                format!("screenshot side {d} outside 1..={MAX_SCREENSHOT_SIDE}"),
            ));
        }
    }
    if s.engine.gpu().is_none() {
        return Err(err(ErrorCode::Unavailable, "headless without a GPU adapter"));
    }
    let shot = s.engine.screenshot(req).await?;
    let mut resp = shot.png.into_response();
    let hd = resp.headers_mut();
    hd.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    let levels = serde_json::to_string(&shot.meta.levels).unwrap_or_default();
    for (k, val) in [
        (svs_session::HEADER_REVISION, shot.meta.revision.to_string()),
        (svs_session::HEADER_FRAME, shot.meta.frame.to_string()),
        (svs_session::HEADER_LEVELS, levels),
        (svs_session::HEADER_ADAPTER, shot.meta.adapter.clone()),
    ] {
        if let Ok(val) = HeaderValue::from_str(&val) {
            hd.insert(k, val);
        }
    }
    Ok(resp)
}

async fn moment_rate(
    State(s): State<AppState>,
    Query(q): Query<MomentRateQuery>,
) -> Result<Response, ApiFail> {
    let curve = q.curve.unwrap_or(s.engine.snapshot().state.plot.moment_curve);
    if matches!(q.format, Some(f) if f != svs_session::DataFormat::Json) {
        return Err(err(ErrorCode::Invalid, "moment-rate: only format=json is served"));
    }
    let r = s
        .engine
        .moment_rate(curve)
        .ok_or_else(|| err(ErrorCode::NotFound, format!("no moment-rate curve {curve:?}")))?;
    Ok(Json((*r).clone()).into_response())
}

async fn api_schema() -> Json<serde_json::Value> {
    Json(svs_session::schema::api_schema())
}

// ---------------------------------------------------------------------------------------
// SSE
// ---------------------------------------------------------------------------------------

/// SSE id of an event (R7, module docs).
pub fn event_id(e: &Event, current: u64) -> u64 {
    match e {
        Event::State(x) => x.revision,
        Event::Ready(x) => x.revision,
        Event::Status(st) => st.planned_revision,
        Event::Error(_) => current,
    }
}

async fn events(
    State(s): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<svs_session::EventsQuery>,
) -> Result<impl IntoResponse, ApiFail> {
    let last = headers
        .get("last-event-id")
        .and_then(|h| h.to_str().ok())
        .map(|h| {
            h.trim().parse::<u64>().map_err(|_| err(ErrorCode::BadRequest, "bad Last-Event-ID"))
        })
        .transpose()?;
    let since = last.or(q.since);
    // Subscribe before reading the ring, so nothing falls between the two.
    let rx = s.engine.subscribe_events();
    let engine = s.engine.clone();
    let replay: Vec<Event> = since.map(|r| engine.events_since(r)).unwrap_or_default();
    let floor = replay
        .iter()
        .filter(|e| matches!(e, Event::State(_) | Event::Ready(_)))
        .map(|e| event_id(e, 0))
        .max()
        .unwrap_or(0)
        .max(since.unwrap_or(0));
    let live = futures_util::stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(e) => return Some((e, rx)),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    })
    .filter(move |e| {
        let keep = match e {
            Event::State(x) => x.revision > floor,
            Event::Ready(x) => x.revision > floor,
            _ => true,
        };
        std::future::ready(keep)
    });
    let mut stop = s.stop.clone();
    let stream = futures_util::stream::iter(replay)
        .chain(live)
        .map(move |e| {
            let id = event_id(&e, engine.snapshot().revision);
            Ok::<_, Infallible>(
                SseEvent::default().event(e.name()).id(id.to_string()).data(e.data_json()),
            )
        })
        .take_until(async move {
            let _ = stop.wait_for(|s| *s).await;
        });
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

// ---------------------------------------------------------------------------------------
// discovery
// ---------------------------------------------------------------------------------------

/// Discovery file helpers (§13.7).
pub mod discovery {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Path, PathBuf};
    use svs_session::DiscoveryFile;

    /// `$XDG_RUNTIME_DIR/sim-vis-3d/` (falls back to `/tmp/sim-vis-3d-<uid>/`).
    pub fn dir() -> PathBuf {
        match std::env::var_os("XDG_RUNTIME_DIR") {
            Some(d) if !d.is_empty() => PathBuf::from(d).join("sim-vis-3d"),
            _ => {
                let uid = std::fs::metadata("/proc/self").map_or(0, |m| {
                    use std::os::unix::fs::MetadataExt;
                    m.uid()
                });
                std::env::temp_dir().join(format!("sim-vis-3d-{uid}"))
            }
        }
    }

    /// Writes `session-<pid>.json` (mode 0600) into [`dir`].
    pub fn write(file: &DiscoveryFile) -> std::io::Result<PathBuf> {
        write_in(&dir(), file)
    }

    /// Writes `session-<pid>.json` (mode 0600) into `dir`, atomically (temp + rename).
    pub fn write_in(dir: &Path, file: &DiscoveryFile) -> std::io::Result<PathBuf> {
        std::fs::create_dir_all(dir)?;
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
        }
        let path = dir.join(format!("session-{}.json", file.pid));
        let tmp = dir.join(format!(".session-{}.json.tmp", file.pid));
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(serde_json::to_string_pretty(file).expect("serialises").as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, &path)?;
        Ok(path)
    }

    /// Whether process `pid` is alive.
    pub fn alive(pid: u32) -> bool {
        Path::new(&format!("/proc/{pid}")).exists()
    }

    /// The newest discovery file in [`dir`] whose process is alive.
    pub fn newest_live() -> std::io::Result<Option<DiscoveryFile>> {
        newest_live_in(&dir())
    }

    /// The newest discovery file in `dir` whose process is alive.
    pub fn newest_live_in(dir: &Path) -> std::io::Result<Option<DiscoveryFile>> {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut best: Option<(std::time::SystemTime, DiscoveryFile)> = None;
        for ent in rd.flatten() {
            let name = ent.file_name();
            let name = name.to_string_lossy();
            if !(name.starts_with("session-") && name.ends_with(".json")) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(ent.path()) else { continue };
            let Ok(df) = serde_json::from_str::<DiscoveryFile>(&text) else { continue };
            if !alive(df.pid) {
                continue;
            }
            let t = ent.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(bt, _)| t > *bt) {
                best = Some((t, df));
            }
        }
        Ok(best.map(|(_, d)| d))
    }

    /// The current time, RFC 3339 UTC, seconds.
    pub fn now_utc() -> String {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()) as i64;
        let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
        // Civil from days (H. Hinnant).
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = yoe + era * 400 + i64::from(m <= 2);
        format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
    }
}
