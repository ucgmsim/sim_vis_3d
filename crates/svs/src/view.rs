//! `svs view`: an eframe window hosting `svs_gui::Gui` over an in-process engine.
//!
//! Behaviour:
//! - Device: eframe creates it (wgpu backend, Vulkan forced unless `WGPU_BACKEND`, the
//!   adapter's limits requested as the engine does) and the engine is started on that
//!   device from the creation context (`GpuContext::from_parts`, the fallback): the
//!   window then shows the engine's colour target as a native egui texture, with no copy.
//! - The GUI owns the engine and ticks it once per egui frame on the GUI thread; it asks
//!   for continuous repaints only while something is changing (playing, decoding, an
//!   incomplete frame), so an idle window uses no CPU.
//! - `--state` takes the km/seconds view state `svs render` takes (a file or inline JSON).
//! - Closing the window, SIGINT or SIGTERM stops the engine before the process exits. The
//!   signal handler sets a flag and writes a byte to a pipe; a thread blocked on the pipe
//!   wakes the (possibly idle) window, whose next frame asks it to close.

use crate::{open_store, parse_size};
use clap::Args;
use eframe::egui;
use egui_wgpu::wgpu;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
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

/// The engine's colour target as an egui texture.
struct EngineHost {
    render: egui_wgpu::RenderState,
    texture: Option<(egui::TextureId, wgpu::Texture)>,
}

impl svs_gui::ViewHost for EngineHost {
    fn view_texture(&mut self, engine: &Engine) -> Option<egui::TextureId> {
        let (tex, _, _) = engine.frame_texture()?;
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
}

impl eframe::App for ViewApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if STOP.load(Ordering::Relaxed) {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
        // Ticks the engine and requests the repaints it needs.
        self.gui.ui(ui, &mut self.host);
    }

    fn on_exit(&mut self) {
        self.gui.engine().shutdown();
    }
}

/// Set by SIGINT or SIGTERM: the window closes on its next frame.
static STOP: AtomicBool = AtomicBool::new(false);
/// The write end of the wake-up pipe (−1 before it exists).
static WAKE_FD: AtomicI32 = AtomicI32::new(-1);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
    let fd = WAKE_FD.load(Ordering::Relaxed);
    if fd >= 0 {
        // SAFETY: write(2) on a pipe is async-signal-safe; the byte is only a wake-up.
        unsafe { libc::write(fd, [1u8].as_ptr().cast(), 1) };
    }
}

/// Wakes the window when the signal handler writes to `fd` (the read end).
fn wake_on_signal(fd: libc::c_int, ctx: egui::Context) {
    let spawned = std::thread::Builder::new().name("svs-signal".into()).spawn(move || {
        let mut b = [0u8; 1];
        // SAFETY: reads into a local buffer of the length given.
        while unsafe { libc::read(fd, b.as_mut_ptr().cast(), 1) } < 0
            && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
        {}
        ctx.request_repaint();
    });
    if let Err(e) = spawned {
        eprintln!("svs view: note: no signal wake-up thread: {e}");
    }
}

/// Runs the window until closed.
pub(crate) fn run(args: ViewArgs) -> ExitCode {
    let mut fds = [-1 as libc::c_int; 2];
    // SAFETY: pipe(2) fills the two descriptors.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } == 0 {
        WAKE_FD.store(fds[1], Ordering::Relaxed);
    }
    let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
    // SAFETY: the handler only stores to atomics and writes to a pipe, both
    // async-signal-safe.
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

    let result = eframe::run_native(
        &title.clone(),
        options,
        Box::new(move |cc| {
            if fds[0] >= 0 {
                wake_on_signal(fds[0], cc.egui_ctx.clone());
            }
            let rs = cc.wgpu_render_state.clone().ok_or("eframe gave no wgpu render state")?;
            let store = opening.join().map_err(|_| "the store-opening thread panicked")??;
            let time_aggregate = store.meta().time_aggregate.clone();
            let scene = svs_store::scene_info(&*store);
            let initial_view = match state_json {
                Some(json) => {
                    let (mut s, mut notes) = svs_session::spec::load(&scene, json)
                        .map_err(|e| format!("--state: {e}"))?;
                    notes.extend(s.clamp(&scene));
                    for n in &notes {
                        eprintln!("svs view: note: {n}");
                    }
                    s
                }
                None => ViewState::initial(&scene),
            };
            let gpu = svs_render::GpuContext::from_parts(
                rs.instance.clone(),
                rs.adapter.clone(),
                rs.device.clone(),
                rs.queue.clone(),
            );
            let engine = Engine::start(store, Some(gpu), EngineOptions::default())?;
            let opts = svs_gui::GuiOptions {
                title: title.clone(),
                luts: engine.luts().clone(),
                extras: svs_render::overlay::OverlayExtras::of(&scene, &time_aggregate),
            };
            let gui = svs_gui::Gui::new(engine, initial_view, opts);
            let host = EngineHost { render: rs, texture: None };
            Ok(Box::new(ViewApp { gui, host }))
        }),
    );
    match result {
        Ok(()) => {
            eprintln!("svs view: window closed");
            ExitCode::SUCCESS
        }
        Err(e) => fail(e),
    }
}
