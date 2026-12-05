//! WP-TOPO2: GPU frame time of a relief store at 1920×1080 (mean of N frames, each
//! submitted and awaited; no read-back), for the default camera at VE 3 and a low oblique
//! camera at VE 3 and VE 5.
//!
//! `nix develop --command cargo run --release -p svs --example topo_frame_bench -- STORE [N]`

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use svs_render::{
    GpuContext, GpuOptions, RenderTarget, Renderer, ResidentView, ResidentVolume, StaticScene,
    ViewInputs,
};
use svs_session::ViewState;
use svs_store::{Hdf5Store, SceneStore};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: topo_frame_bench STORE [N]");
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(200);
    let gpu = GpuContext::headless(&GpuOptions::default()).expect("device");
    let store = Hdf5Store::open(Path::new(path)).expect("store");
    let scene = svs_store::scene_info(&store);
    let statics = StaticScene {
        luts: store.meta().luts.clone(),
        rupture: store.rupture().cloned().map(Arc::new),
    };
    let renderer = Renderer::new(&gpu, &scene, &statics);
    let frame = scene.frame_times_s.len() / 2;
    let level = scene.levels.len().saturating_sub(1) as u8;
    let f = store.read_frame(level, frame).expect("frame");
    let resident = ResidentView {
        volume: Some(ResidentVolume::upload(&gpu, level, frame as u32, &f).expect("upload")),
        ..Default::default()
    };
    let size = [1920u32, 1080];
    let target = RenderTarget::new(&gpu, size);
    println!(
        "adapter: {}  store: {path}  relief: {}",
        gpu.info.adapter,
        scene.topography.is_some()
    );
    let mut base = ViewState::initial(&scene);
    base.time.frame = frame as u32;
    base.time.time_s = scene.frame_times_s[frame];
    let g = scene.grid;
    let c = g.node_world_km(g.shape.map(|n| n / 2));
    let cases: Vec<(&str, svs_core::Camera)> = {
        let mut d = base.camera.clone();
        d.vertical_exaggeration = 3.0;
        let mut low = d.clone();
        low.target_km = [c.x, c.y, 0.5];
        low.pitch_deg = 12.0;
        low.distance_km *= 0.35;
        let mut low5 = low.clone();
        low5.vertical_exaggeration = 5.0;
        vec![("default VE3", d), ("low oblique VE3", low), ("low oblique VE5", low5)]
    };
    // WP-CTX2: each camera with the context off, at its default layers, and all on.
    type SetLayers = fn(&mut svs_session::Layers);
    let modes: [(&str, SetLayers); 3] = [
        ("ctx off", |l| {
            (l.towns, l.stations, l.lakes, l.coast, l.basins) = (false, false, false, false, false)
        }),
        ("ctx default", |_| {}),
        ("ctx all", |l| (l.rivers, l.roads) = (true, true)),
    ];
    for ((name, cam), (mode, set)) in cases.iter().flat_map(|c| modes.iter().map(move |m| (c, m))) {
        let mut state = base.clone();
        state.camera = cam.clone();
        set(&mut state.layers);
        let p = svs_engine::plan(&scene, &state, size);
        let (drawn, clips) = svs_engine::render_state(&state, &p);
        let view = ViewInputs { state: &drawn, camera: cam, size };
        // WP-L1: the CPU part (encode and submit) separately from the wait for the GPU.
        let cpu = std::cell::Cell::new(0.0f64);
        let draw = || {
            let t = Instant::now();
            renderer.draw_clipped(&gpu, &target, &view, &resident, &clips);
            cpu.set(cpu.get() + t.elapsed().as_secs_f64() * 1000.0);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        };
        for _ in 0..10 {
            draw();
        }
        cpu.set(0.0);
        let t0 = Instant::now();
        for _ in 0..n {
            draw();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        let cpu_ms = cpu.get() / n as f64;
        let step = renderer.relief_mesh_step(cam, size);
        // The overlay's label work (candidates, occlusion), CPU.
        let t1 = Instant::now();
        for _ in 0..20 {
            std::hint::black_box(svs_render::context::label_candidates(&scene, &state, cam, size));
        }
        let label_ms = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
        println!(
            "{name:>18} {mode:>11}: {ms:7.3} ms/frame ({cpu_ms:6.3} CPU) + labels {label_ms:6.3} ms CPU ({} planes, {n} frames, mesh step {step:?})",
            p.planes.len()
        );
    }
}
