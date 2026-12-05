//! `svs serve`: the session with no window: open the store, headless device
//! (`GpuContext::shared_headless`), `Engine::start`, `svs_server::serve` on a 2-worker tokio
//! runtime; print the URL, token and discovery file as one JSON line; stop cleanly on
//! SIGINT/SIGTERM (discovery file removed).
//!
//! `--bind` defaults to 127.0.0.1 and `--port` to 7878 (0 = free
//! port); without a GPU adapter the server still starts (screenshots are `503
//! unavailable`) and says so on stderr; `--synthetic` serves the analytic
//! `SyntheticStore` (tests) and then needs no store path.

use clap::Args;
use std::io::Write;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use svs_engine::{Engine, EngineOptions};
use svs_store::SceneStore;

/// `svs serve` arguments.
#[derive(Debug, Args)]
pub(crate) struct ServeArgs {
    /// Store (`*.svs.h5`); omitted with `--synthetic`.
    #[arg(required_unless_present = "synthetic")]
    pub store: Option<PathBuf>,
    /// Port (0 picks a free one).
    #[arg(long, default_value_t = 7878)]
    pub port: u16,
    /// Bind address (default loopback; anything else must be asked for).
    #[arg(long, default_value = "127.0.0.1")]
    pub bind: IpAddr,
    /// Bearer token (default: a fresh random one).
    #[arg(long)]
    pub token: Option<String>,
    /// Offscreen viewport and default screenshot size, `WxH`.
    #[arg(long, default_value = "1600x1000", value_parser = parse_size)]
    pub size: [u32; 2],
    /// Serve the analytic synthetic store instead of a file.
    #[arg(long)]
    pub synthetic: bool,
    /// Initial view (a `ViewState` JSON or a `GET /state` body).
    #[arg(long)]
    pub state: Option<PathBuf>,
}

/// Parses `WxH`.
pub(crate) fn parse_size(s: &str) -> Result<[u32; 2], String> {
    let (w, h) = s.split_once(['x', 'X']).ok_or_else(|| format!("{s:?}: expected WxH"))?;
    let w: u32 = w.trim().parse().map_err(|e| format!("{s:?}: {e}"))?;
    let h: u32 = h.trim().parse().map_err(|e| format!("{s:?}: {e}"))?;
    if w == 0
        || h == 0
        || w > svs_server::MAX_SCREENSHOT_SIDE
        || h > svs_server::MAX_SCREENSHOT_SIDE
    {
        return Err(format!("{s:?}: sides must be 1..={}", svs_server::MAX_SCREENSHOT_SIDE));
    }
    Ok([w, h])
}

fn fail(msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("svs serve: {msg}");
    ExitCode::FAILURE
}

/// Opens the store (or the analytic synthetic one). Shared with `svs view`.
pub(crate) fn open_store(
    synthetic: bool,
    path: Option<&std::path::Path>,
) -> Result<Arc<dyn SceneStore>, String> {
    if synthetic {
        return Ok(Arc::new(svs_store::SyntheticStore::analytic()));
    }
    let path = path.ok_or("a store path is required (or --synthetic)")?;
    match svs_store::Hdf5Store::open(path) {
        Ok(s) => Ok(Arc::new(s)),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Reads `--state`: a `ViewState` JSON, or a `GET /state` body (its `state` is taken).
/// Shared with `svs view`.
pub(crate) fn load_view(
    path: Option<&std::path::Path>,
) -> Result<Option<svs_session::ViewState>, String> {
    let Some(p) = path else { return Ok(None) };
    std::fs::read_to_string(p)
        .map_err(|e| e.to_string())
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).map_err(|e| e.to_string()))
        .and_then(|mut v| {
            let v = v.get_mut("state").map(serde_json::Value::take).unwrap_or(v);
            serde_json::from_value(v).map_err(|e| e.to_string())
        })
        .map(Some)
        .map_err(|e| format!("{}: {e}", p.display()))
}

/// Serves until interrupted.
pub(crate) fn run(args: ServeArgs) -> ExitCode {
    // Open the store while the device is created (each ~0.2 s at production scale).
    let (synthetic, path) = (args.synthetic, args.store.clone());
    let opening = std::thread::spawn(move || open_store(synthetic, path.as_deref()));
    let gpu = match svs_render::GpuContext::shared_headless() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("svs serve: no GPU adapter ({e}); screenshots will be 503 unavailable");
            None
        }
    };
    let store = match opening.join() {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => return fail(e),
        Err(_) => return fail("the store-opening thread panicked"),
    };
    let initial_view = match load_view(args.state.as_deref()) {
        Ok(v) => v,
        Err(e) => return fail(e),
    };
    let options = EngineOptions { viewport: args.size, initial_view, ..EngineOptions::default() };
    let engine = match Engine::start(store, gpu, options) {
        Ok(e) => e,
        Err(e) => return fail(e),
    };
    let rt =
        match tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build() {
            Ok(rt) => rt,
            Err(e) => return fail(e),
        };
    let token = match args.token {
        Some(t) => svs_server::TokenMode::Given(t),
        None => svs_server::TokenMode::Generate,
    };
    let opts = svs_server::ServerOptions {
        listen: SocketAddr::new(args.bind, args.port),
        token,
        default_size: args.size,
        discovery_dir: None,
    };
    let code = rt.block_on(async {
        let server = match svs_server::serve(engine.clone(), opts).await {
            Ok(s) => s,
            Err(e) => return fail(e),
        };
        let line = serde_json::json!({
            "url": server.url,
            "token": server.token,
            "discovery": server.discovery_path,
            "adapter": engine.gpu().map(|g| g.info.adapter.clone()),
        });
        println!("{line}");
        let _ = std::io::stdout().flush();
        let sig = wait_for_signal().await;
        eprintln!("svs serve: {sig}, shutting down");
        server.shutdown().await;
        ExitCode::SUCCESS
    });
    engine.shutdown();
    code
}

pub(crate) async fn wait_for_signal() -> &'static str {
    use tokio::signal::unix::{SignalKind, signal};
    let (Ok(mut int), Ok(mut term)) =
        (signal(SignalKind::interrupt()), signal(SignalKind::terminate()))
    else {
        let _ = tokio::signal::ctrl_c().await;
        return "SIGINT";
    };
    tokio::select! {
        _ = int.recv() => "SIGINT",
        _ = term.recv() => "SIGTERM",
    }
}
