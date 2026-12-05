//! `svs view`: an eframe window hosting `svs_gui::Gui` over an in-process engine, plus the
//! same HTTP agent API as `svs serve` (token, discovery file, loopback by default), so an
//! agent can drive the visible session (WP-R6).
//!
//! `// R6:` decisions:
//! - Device: eframe creates it (wgpu backend, Vulkan forced unless `WGPU_BACKEND`, the
//!   adapter's limits requested as the engine does) and the engine is started on that
//!   device from the creation context (`GpuContext::from_parts`, the §10.2 fallback): the
//!   window then shows the engine's colour target as a native egui texture, with no copy.
//! - The engine ticks on its own driver thread (16 ms), so playback and API waits work
//!   while the window is hidden; a waker task repaints the window only when the session's
//!   snapshot or status changes (render on demand, no busy loop).
//! - `--port` defaults to 0 (a free port; `svs ctl` finds the session through the
//!   discovery file), unlike `serve`'s 7878, so a window never collides with a server.
//! - Closing the window, SIGINT or SIGTERM stop the server (discovery file removed) and
//!   the engine before the process exits.

use crate::serve::{load_view, open_store, parse_size, wait_for_signal};
use clap::Args;
use eframe::egui;
use egui_wgpu::wgpu;
use std::io::Write;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use svs_engine::{Engine, EngineOptions};

/// `svs view` arguments.
#[derive(Debug, Args)]
pub struct ViewArgs {
    /// Store (`*.svs.h5`); omitted with `--synthetic`.
    #[arg(required_unless_present = "synthetic")]
    pub store: Option<PathBuf>,
    /// Show the analytic synthetic store instead of a file.
    #[arg(long)]
    pub synthetic: bool,
    /// Initial window size (logical points), `WxH`; also the API's default screenshot size.
    #[arg(long, default_value = "1600x1000", value_parser = parse_size)]
    pub size: [u32; 2],
    /// Do not start the HTTP agent API.
    #[arg(long)]
    pub no_api: bool,
    /// API port (0 picks a free one; the discovery file records it).
    #[arg(long, default_value_t = 0)]
    pub port: u16,
    /// API bind address (default loopback; anything else must be asked for).
    #[arg(long, default_value = "127.0.0.1")]
    pub bind: IpAddr,
    /// API bearer token (default: a fresh random one).
    #[arg(long)]
    pub token: Option<String>,
    /// Initial view (a saved view or a `GET /state` body).
    #[arg(long)]
    pub state: Option<PathBuf>,
}

fn fail(msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("svs view: {msg}");
    ExitCode::FAILURE
}

/// What must be stopped when the window closes.
#[derive(Default)]
struct Running {
    engine: Option<Arc<Engine>>,
    server: Option<svs_server::RunningServer>,
}

/// The engine's colour target as an egui texture.
struct EngineHost {
    engine: Arc<Engine>,
    render: egui_wgpu::RenderState,
    texture: Option<(egui::TextureId, wgpu::Texture)>,
}

impl svs_gui::ViewHost for EngineHost {
    fn view_texture(&mut self, size_px: [u32; 2]) -> Option<egui::TextureId> {
        self.engine.set_viewport(size_px);
        let (tex, _, _) = self.engine.frame_texture()?;
        let view = tex.create_view(&Default::default());
        let mut r = self.render.renderer.write();
        match &mut self.texture {
            Some((id, current)) => {
                if *current != tex {
                    r.update_egui_texture_from_wgpu_texture(
                        &self.render.device,
                        &view,
                        wgpu::FilterMode::Linear,
                        *id,
                    );
                    *current = tex;
                }
                Some(*id)
            }
            None => {
                let id =
                    r.register_native_texture(&self.render.device, &view, wgpu::FilterMode::Linear);
                self.texture = Some((id, tex));
                Some(id)
            }
        }
    }

    fn set_view_rect(&mut self, rect_px: Option<[f32; 4]>) {
        self.engine.set_gui_view_rect(rect_px);
    }
}

struct ViewApp {
    gui: svs_gui::Gui,
    host: EngineHost,
}

impl eframe::App for ViewApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.gui.ui(ui, &mut self.host);
    }
}

/// Runs the window until closed.
pub fn run(args: ViewArgs) -> ExitCode {
    // WP-L1: open the store while eframe creates the window and the device; the creation
    // callback joins it.
    let (synthetic, path) = (args.synthetic, args.store.clone());
    let opening = std::thread::spawn(move || open_store(synthetic, path.as_deref()));
    let initial_view = match load_view(args.state.as_deref()) {
        Ok(v) => v,
        Err(e) => return fail(e),
    };
    let rt =
        match tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build() {
            Ok(rt) => Arc::new(rt),
            Err(e) => return fail(e),
        };
    let title = if args.synthetic {
        "svs: synthetic".to_owned()
    } else {
        let p = args.store.as_deref().unwrap_or(std::path::Path::new("store"));
        format!("svs: {}", p.file_name().unwrap_or(p.as_os_str()).to_string_lossy())
    };

    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        setup.instance_descriptor.backends = wgpu::Backends::VULKAN;
    }
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = Arc::new(|adapter: &wgpu::Adapter| wgpu::DeviceDescriptor {
        label: Some("svs"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(&title)
            .with_app_id("svs")
            .with_inner_size([args.size[0] as f32, args.size[1] as f32]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };

    let running = Arc::new(Mutex::new(Running::default()));
    let slot = running.clone();
    let rt2 = rt.clone();
    let size = args.size;
    let (no_api, listen, token) = (args.no_api, SocketAddr::new(args.bind, args.port), args.token);
    let result = eframe::run_native(
        &title.clone(),
        options,
        Box::new(move |cc| {
            let rs = cc.wgpu_render_state.clone().ok_or("eframe gave no wgpu render state")?;
            let store = opening.join().map_err(|_| "the store-opening thread panicked")??;
            let time_aggregate = store.meta().time_aggregate.clone();
            let gpu = svs_render::GpuContext::from_parts(
                rs.instance.clone(),
                rs.adapter.clone(),
                rs.device.clone(),
                rs.queue.clone(),
            );
            let engine_opts = EngineOptions {
                viewport: size,
                initial_view,
                auto_tick: Some(Duration::from_millis(16)),
                ..EngineOptions::default()
            };
            let engine = Engine::start(store, Some(gpu), engine_opts)?;
            slot.lock().unwrap_or_else(|e| e.into_inner()).engine = Some(engine.clone());
            if !no_api {
                let opts = svs_server::ServerOptions {
                    listen,
                    token: match token {
                        Some(t) => svs_server::TokenMode::Given(t),
                        None => svs_server::TokenMode::Generate,
                    },
                    default_size: size,
                    discovery_dir: None,
                };
                let server = rt2.block_on(svs_server::serve(engine.clone(), opts))?;
                let line = serde_json::json!({
                    "url": server.url,
                    "token": server.token,
                    "discovery": server.discovery_path,
                    "adapter": engine.gpu().map(|g| g.info.adapter.clone()),
                });
                println!("{line}");
                let _ = std::io::stdout().flush();
                slot.lock().unwrap_or_else(|e| e.into_inner()).server = Some(server);
            }
            // Repaint on session changes only; close on SIGINT/SIGTERM.
            let ctx = cc.egui_ctx.clone();
            let (mut snaps, mut status) = (engine.subscribe_snapshots(), engine.subscribe_status());
            rt2.spawn(async move {
                loop {
                    tokio::select! {
                        r = snaps.changed() => if r.is_err() { break },
                        r = status.changed() => if r.is_err() { break },
                    }
                    ctx.request_repaint();
                }
            });
            let ctx = cc.egui_ctx.clone();
            rt2.spawn(async move {
                let sig = wait_for_signal().await;
                eprintln!("svs view: {sig}, closing the window");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                ctx.request_repaint();
            });
            let gui = svs_gui::Gui::new(
                engine.clone(),
                svs_gui::GuiOptions {
                    title: title.clone(),
                    luts: engine.luts().clone(),
                    extras: svs_render::overlay::OverlayExtras::of(
                        svs_session::SessionHandle::scene(&*engine),
                        &time_aggregate,
                    ),
                },
            );
            let host = EngineHost { engine, render: rs, texture: None };
            Ok(Box::new(ViewApp { gui, host }))
        }),
    );
    // Window closed (or failed to open): stop the server, then the engine.
    let r = std::mem::take(&mut *running.lock().unwrap_or_else(|e| e.into_inner()));
    if let Some(server) = r.server {
        rt.block_on(server.shutdown());
    }
    if let Some(engine) = r.engine {
        engine.shutdown();
    }
    match Arc::try_unwrap(rt) {
        Ok(rt) => rt.shutdown_timeout(Duration::from_secs(2)),
        Err(rt) => drop(rt),
    }
    match result {
        Ok(()) => {
            eprintln!("svs view: window closed");
            ExitCode::SUCCESS
        }
        Err(e) => fail(e),
    }
}
