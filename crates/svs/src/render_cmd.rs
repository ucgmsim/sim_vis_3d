//! `svs render`: one picture from a km/seconds view state, no window and no server.
//!
//! The state is built in this order: `--state` (a path, inline JSON starting with `{`, or
//! `-` for stdin; loaded with [`svs_session::spec::load`]), then `--view`, then `--time`,
//! then each `--set dotted.path=JSON`, then [`ViewState::clamp`]. Clamp notes go to
//! stderr; `--print-state` writes the clamped canonical state to stdout. The engine starts
//! headless without a driver thread, from [`ViewState::to_view_state`], while the store
//! opens beside the GPU device as in `svs serve`; the screenshot has every overlay the
//! state's layers allow. Exit 1 on a bad state, store, GPU or timeout error.

use clap::Args;
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};
use svs_engine::{Engine, EngineOptions};
use svs_render::overlay::OverlayFlags;
use svs_session::ViewPreset;
use svs_session::spec::{self, ViewState};

/// `svs render` arguments.
#[derive(Debug, Args)]
pub(crate) struct RenderArgs {
    /// Store (`*.svs.h5`).
    pub store: PathBuf,
    /// View state: a JSON file, inline JSON (starting with `{`), or `-` for stdin.
    #[arg(long)]
    pub state: Option<String>,
    /// Time (s), snapped to the nearest frame.
    #[arg(long)]
    pub time: Option<f64>,
    /// Named camera: default, map, x, y or z.
    #[arg(long, value_parser = parse_view)]
    pub view: Option<ViewPreset>,
    /// `dotted.path=JSON`, applied in order after `--state`, `--view` and `--time`
    /// (e.g. `display.vmax=0.3`, `'slices=[{"depth_km":1}]'`).
    #[arg(long = "set", value_name = "PATH=JSON")]
    pub set: Vec<String>,
    /// Image size, `WxH`.
    #[arg(long, default_value = "1600x1000", value_parser = crate::serve::parse_size)]
    pub size: [u32; 2],
    /// Give up after this many seconds waiting for the data.
    #[arg(long, default_value_t = 60.0)]
    pub timeout_s: f64,
    /// Write the clamped canonical state to stdout.
    #[arg(long)]
    pub print_state: bool,
    /// Output PNG (may be left out with `--print-state`, which then renders nothing).
    #[arg(short = 'o', long = "output", required_unless_present = "print_state")]
    pub output: Option<PathBuf>,
}

fn parse_view(s: &str) -> Result<ViewPreset, String> {
    serde_json::from_value(serde_json::Value::String(s.into()))
        .map_err(|_| format!("{s:?}: expected default, map, x, y or z"))
}

fn fail(msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("svs render: {msg}");
    ExitCode::FAILURE
}

/// Reads `--state` as JSON (`null` when absent).
fn read_state_arg(arg: Option<&str>) -> Result<serde_json::Value, String> {
    let text = match arg {
        None => return Ok(serde_json::Value::Null),
        Some("-") => {
            let mut t = String::new();
            std::io::stdin().read_to_string(&mut t).map_err(|e| format!("stdin: {e}"))?;
            t
        }
        Some(s) if s.trim_start().starts_with('{') => s.to_string(),
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?,
    };
    serde_json::from_str(&text).map_err(|e| format!("--state: {e}"))
}

/// The state from the arguments, in the documented order, with the notes.
fn build_state(
    scene: &svs_core::SceneInfo,
    args: &RenderArgs,
    json: serde_json::Value,
) -> Result<(ViewState, Vec<String>), String> {
    let (mut s, mut notes) = spec::load(scene, json).map_err(|e| format!("--state: {e}"))?;
    if let Some(v) = args.view {
        s.set_view(scene, v);
    }
    if let Some(t) = args.time {
        s.time_s = t;
    }
    if !args.set.is_empty() {
        let mut v = serde_json::to_value(&s).map_err(|e| e.to_string())?;
        for kv in &args.set {
            let (path, val) =
                kv.split_once('=').ok_or_else(|| format!("--set {kv:?}: expected PATH=JSON"))?;
            let val: serde_json::Value =
                serde_json::from_str(val).map_err(|e| format!("--set {kv:?}: {e}"))?;
            spec::set_path(&mut v, path, val).map_err(|e| format!("--set {e}"))?;
        }
        s = serde_json::from_value(v).map_err(|e| format!("--set: {e}"))?;
    }
    notes.extend(s.clamp(scene));
    Ok((s, notes))
}

/// Renders one picture.
pub(crate) fn run(args: RenderArgs) -> ExitCode {
    let json = match read_state_arg(args.state.as_deref()) {
        Ok(j) => j,
        Err(e) => return fail(e),
    };
    // Open the store while the device is created.
    let path = args.store.clone();
    let opening = std::thread::spawn(move || crate::serve::open_store(&path));
    let gpu = match args.output {
        Some(_) => match svs_render::GpuContext::shared_headless() {
            Ok(g) => Some(g),
            Err(e) => return fail(format!("no GPU adapter: {e}")),
        },
        None => None,
    };
    let store = match opening.join() {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => return fail(e),
        Err(_) => return fail("the store-opening thread panicked"),
    };
    let scene = svs_store::scene_info(&*store);
    let (state, notes) = match build_state(&scene, &args, json) {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    for n in &notes {
        eprintln!("svs render: note: {n}");
    }
    if args.print_state {
        match serde_json::to_string_pretty(&state) {
            Ok(t) => println!("{t}"),
            Err(e) => return fail(e),
        }
    }
    let Some(out) = args.output else { return ExitCode::SUCCESS };
    let [w, h] = args.size;
    let options = EngineOptions {
        viewport: args.size,
        initial_view: Some(state.to_view_state(&scene)),
        auto_tick: None,
        ..EngineOptions::default()
    };
    let engine = match Engine::start(store, gpu, options) {
        Ok(e) => e,
        Err(e) => return fail(e),
    };
    let l = &state.layers;
    let flags = OverlayFlags {
        colour_bar: l.colour_bar,
        compass: l.compass,
        time: l.time_label,
        labels: l.labels,
    };
    let timeout = Duration::from_secs_f64(args.timeout_s.max(0.0));
    let deadline = Instant::now() + timeout;
    // Tick (as the driver thread would) until the frame is shown: the time overlay says
    // "loading" until then.
    while !engine.status().ready {
        if Instant::now() >= deadline {
            engine.shutdown();
            return fail(format!("timed out after {} s waiting for the data", args.timeout_s));
        }
        engine.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(2));
    }
    let left = deadline.saturating_duration_since(Instant::now());
    let shot = engine.screenshot_rgba_with(w, h, Some(flags), left);
    engine.shutdown();
    let rgba = match shot {
        Ok((rgba, _)) => rgba,
        Err(e) => return fail(e.message),
    };
    let Some(img) = image::RgbaImage::from_raw(w, h, rgba) else {
        return fail("screenshot size mismatch");
    };
    match img.save_with_format(&out, image::ImageFormat::Png) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(format!("{}: {e}", out.display())),
    }
}
