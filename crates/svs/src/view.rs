//! `svs view`: an eframe window hosting `svs_gui::Gui` over an in-process engine.
//!
//! Behaviour:
//! - Device: eframe creates it (wgpu backend, Vulkan forced unless `WGPU_BACKEND`, the
//!   adapter's limits requested as the engine does) and the engine is started on that
//!   device from the creation context (`GpuContext::from_parts`, the fallback): the
//!   window then shows the engine's colour target as a native egui texture, with no copy.
//! - The engine ticks on its own driver thread (16 ms), so playback continues while the
//!   window is hidden. Each frame polls `Engine::stats` and `Engine::state`: a change
//!   repaints at once, otherwise the next poll is [`POLL`] later (no busy loop).
//! - `--state` takes the km/seconds view state `svs render` takes (a file or inline JSON).
//! - Closing the window, SIGINT or SIGTERM stops the engine before the process exits (the
//!   signal handler only sets a flag; the next frame asks the window to close).

use crate::{open_store, parse_size};
use clap::Args;
use eframe::egui;
use egui_wgpu::wgpu;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use svs_engine::Stats;
use svs_engine::{Engine, EngineOptions};
use svs_session::ViewState;

/// `svs view` arguments.
#[derive(Debug, Args)]
pub(crate) struct ViewArgs {
    /// Store (`*.svs.h5`).
    pub store: PathBuf,
    /// Initial window size (logical points), `WxH`.
    #[arg(long, default_value = "1600x1000", value_parser = parse_size)]
    pub size: [u32; 2],
    /// Initial view: a km/seconds state file or inline JSON (starting with `{`), as for
    /// `svs render`.
    #[arg(long)]
    pub state: Option<String>,
}

fn fail(msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("svs view: {msg}");
    ExitCode::FAILURE
}

/// How long an idle window waits before polling the engine again.
const POLL: Duration = Duration::from_millis(33);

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
}

struct ViewApp {
    gui: svs_gui::Gui,
    host: EngineHost,
    /// What the last frame saw, to repaint when the engine moves on.
    seen: Option<(Stats, ViewState)>,
}

impl eframe::App for ViewApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if STOP.load(Ordering::Relaxed) {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.gui.ui(ui, &mut self.host);
        // The driver thread advances playback and residency on its own: repaint when its
        // status or state changed since the last frame, otherwise poll again later.
        let now = (self.host.engine.stats(), self.host.engine.state());
        let changed = self.seen.as_ref().is_none_or(|seen| *seen != now);
        self.seen = Some(now);
        if changed {
            ui.ctx().request_repaint();
        } else {
            ui.ctx().request_repaint_after(POLL);
        }
    }
}

/// Set by SIGINT or SIGTERM: the window closes on its next frame.
static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

/// Runs the window until closed.
pub(crate) fn run(args: ViewArgs) -> ExitCode {
    let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
    // SAFETY: the handler only stores to an atomic, which is async-signal-safe.
    unsafe {
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
    }
    // Open the store while eframe creates the window and the device; the creation
    // callback joins it.
    let path = args.store.clone();
    let opening = std::thread::spawn(move || open_store(&path));
    let state_json = match crate::render_cmd::read_state_arg(args.state.as_deref()) {
        Ok(j) => (!j.is_null()).then_some(j),
        Err(e) => return fail(e),
    };
    let p = args.store.as_path();
    let title = format!("svs: {}", p.file_name().unwrap_or(p.as_os_str()).to_string_lossy());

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

    let running: Arc<Mutex<Option<Arc<Engine>>>> = Arc::default();
    let slot = running.clone();
    let size = args.size;
    let result = eframe::run_native(
        &title.clone(),
        options,
        Box::new(move |cc| {
            let rs = cc.wgpu_render_state.clone().ok_or("eframe gave no wgpu render state")?;
            let store = opening.join().map_err(|_| "the store-opening thread panicked")??;
            let time_aggregate = store.meta().time_aggregate.clone();
            let initial_view = match state_json {
                Some(json) => {
                    let scene = svs_store::scene_info(&*store);
                    let (mut s, mut notes) = svs_session::spec::load(&scene, json)
                        .map_err(|e| format!("--state: {e}"))?;
                    notes.extend(s.clamp(&scene));
                    for n in &notes {
                        eprintln!("svs view: note: {n}");
                    }
                    Some(s)
                }
                None => None,
            };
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
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine.clone());
            let gui = svs_gui::Gui::new(
                engine.clone(),
                svs_gui::GuiOptions {
                    title: title.clone(),
                    luts: engine.luts().clone(),
                    extras: svs_render::overlay::OverlayExtras::of(engine.scene(), &time_aggregate),
                },
            );
            let host = EngineHost { engine, render: rs, texture: None };
            Ok(Box::new(ViewApp { gui, host, seen: None }))
        }),
    );
    // Window closed (or failed to open): stop the engine.
    if let Some(engine) = running.lock().unwrap_or_else(|e| e.into_inner()).take() {
        engine.shutdown();
    }
    match result {
        Ok(()) => {
            eprintln!("svs view: window closed");
            ExitCode::SUCCESS
        }
        Err(e) => fail(e),
    }
}
