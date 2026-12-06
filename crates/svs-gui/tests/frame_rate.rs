//! The window's frame rate without a window: `Gui::ui` driven at a 60 Hz "vsync" against
//! a store on the real GPU, with playback on. Ignored; run with
//! `SVS_FRAME_BENCH_STORE=path cargo test --release -p svs-gui --test frame_rate -- --ignored --nocapture`.
//! Prints one JSON line per playback speed: mean and 95th-percentile GUI frame time (ms),
//! frames presented by the engine per second, and GUI frames per second that showed a
//! newly presented frame.

use egui::{Pos2, RawInput, Rect, Vec2};
use std::sync::Arc;
use std::time::{Duration, Instant};
use svs_engine::{Engine, EngineOptions};
use svs_gui::{Gui, GuiOptions, ViewHost};
use svs_session::ViewState;
use svs_store::{Hdf5Store, SceneStore};

const SCREEN: Vec2 = Vec2::new(2200.0, 1400.0);
const VSYNC: Duration = Duration::from_micros(16_667);

struct Host;

impl ViewHost for Host {
    fn view_texture(&mut self, engine: &Engine) -> Option<egui::TextureId> {
        // As `svs view`: fetch the target (the GUI has ticked).
        let _ = engine.frame_texture();
        None
    }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[ignore = "benchmark: needs SVS_FRAME_BENCH_STORE and a GPU"]
fn gui_frame_rate_while_playing() {
    let Some(path) = std::env::var_os("SVS_FRAME_BENCH_STORE") else {
        eprintln!("SVS_FRAME_BENCH_STORE unset");
        return;
    };
    let secs: f64 =
        std::env::var("SVS_FRAME_BENCH_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let store = Arc::new(Hdf5Store::open(std::path::Path::new(&path)).expect("store"));
    let luts = store.meta().luts.clone();
    let gpu = svs_render::GpuContext::shared_headless().expect("device");
    let engine = Engine::start(store, Some(gpu), EngineOptions::default()).expect("engine");
    let state = ViewState::initial(engine.scene());
    let mut gui = Gui::new(
        engine,
        state,
        GuiOptions { title: "bench".into(), luts, extras: Default::default() },
    );
    let mut host = Host;
    let ctx = egui::Context::default();
    let t_start = Instant::now();
    let frame = |gui: &mut Gui, host: &mut Host| {
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(t_start.elapsed().as_secs_f64()),
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut out = ctx.run_ui(raw, |ui| gui.ui(ui, host));
        out.textures_delta.clear();
        t0.elapsed()
    };
    // Settle: the first complete frame.
    let t0 = Instant::now();
    while !gui.engine().stats().ready {
        frame(&mut gui, &mut host);
        std::thread::sleep(VSYNC);
        assert!(t0.elapsed() < Duration::from_secs(120), "first frame");
    }
    for speed in [8.0, 1.0] {
        gui.update(|sc, s, p| {
            p.looping = true;
            p.speed = speed;
            p.play(sc, s);
        });
        let (mut times, mut shown, mut up, mut ren) = (Vec::new(), 0u64, 0.0, 0.0);
        let p0 = gui.engine().stats().frame.presented;
        let mut last = p0;
        let t0 = Instant::now();
        let mut deadline = t0;
        while t0.elapsed().as_secs_f64() < secs {
            times.push(frame(&mut gui, &mut host).as_secs_f64() * 1e3);
            let p = gui.engine().stats().frame.presented;
            if p != last {
                shown += 1;
                let fs = gui.engine().stats().frame;
                (up, ren) = (up + fs.upload_ms, ren + fs.render_ms);
                last = p;
            }
            deadline += VSYNC;
            match deadline.checked_duration_since(Instant::now()) {
                Some(w) => std::thread::sleep(w),
                None => deadline = Instant::now(),
            }
        }
        let wall = t0.elapsed().as_secs_f64();
        gui.update(|_, _, p| p.playing = false);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let n = times.len();
        let p95 = percentile(&mut times, 0.95);
        println!(
            "{{\"speed\": {speed}, \"gui_frames\": {n}, \"frame_ms_mean\": {mean:.3}, \"frame_ms_p95\": {p95:.3}, \"presented_fps\": {:.2}, \"shown_fps\": {:.2}, \"upload_ms\": {:.2}, \"render_ms\": {:.2}}}",
            (last - p0) as f64 / wall,
            shown as f64 / wall,
            up / shown.max(1) as f64,
            ren / shown.max(1) as f64
        );
    }
    gui.engine().shutdown();
}
