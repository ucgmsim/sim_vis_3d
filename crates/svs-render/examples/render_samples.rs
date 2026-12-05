//! Renders representative PNGs of the synthetic scene into `.scratch/render-samples/<adapter>/`
//! and measures frame and upload times.
//!
//! `nix develop --command cargo run -p svs-render --example render_samples`
//! (or `nix develop '.#lavapipe' ...` for lavapipe).

#[path = "../tests/common/mod.rs"]
mod common;

use common::*;
use std::time::Instant;
use svs_core::DisplayKind;
use svs_render::{RenderTarget, ResidentView, ResidentVolume, ViewInputs};
use svs_session::{Orientation, Pick, PickTarget, SliceLayer};
use svs_store::{SceneStore, StaticField};

fn main() {
    let fx = Fixture::new();
    let adapter = if fx.gpu.info.adapter.contains("llvmpipe") { "lavapipe" } else { "nvidia" };
    println!("adapter: {:?}", fx.gpu.info);
    let out = sample_path("x").parent().unwrap().parent().unwrap().join(adapter);
    let frame = 8;
    let (vol, _) = fx.volume(0, frame);
    let (vs, _) = fx.static_field(StaticField::Vs, 0);
    let (peak, _) = fx.static_field(StaticField::PeakMag, 0);
    let resident =
        ResidentView { volume: Some(vol), vs: Some(vs), peak: Some(peak), ..Default::default() };
    let size = [1600u32, 1000u32];

    // 1. Default view: three orthogonal slices, surface, rupture with isochrones, hypocentre.
    let mut state = svs_session::ViewState::with_sections(&fx.scene);
    state.time.frame = frame as u32;
    state.time.time_s = fx.scene.frame_times_s[frame];
    state.layers.isochrones = true;
    let cam = state.camera.clone();
    let save = |name: &str, img: &Image| {
        let p = out.join(name);
        img.save(&p);
        println!("wrote {}", p.display());
    };
    save("01_orthogonal_slices_rupture.png", &fx.render(&state, &cam, size, &resident));

    // 2. Wave over Vs on every slice; peak kind.
    let mut vs_state = state.clone();
    vs_state.display.kind = DisplayKind::PeakMag;
    for s in &mut vs_state.slices {
        s.layer = SliceLayer::WaveOverVs { wave_opacity: 0.9 };
    }
    save("02_wave_over_vs.png", &fx.render(&vs_state, &cam, size, &resident));

    // 3. Oblique slice along the fault through the hypocentre, plus the depth slice.
    let mut ob = state.clone();
    let h = fx.scene.rupture.as_ref().unwrap().hypocentre_km;
    ob.slices.truncate(1);
    ob.slices.push(svs_session::Slice {
        id: 9,
        orientation: Orientation::Oblique { point_km: h, strike_deg: 149.0, dip_deg: 50.0 },
        visible: true,
        layer: SliceLayer::Wave,
        label: None,
    });
    save("03_oblique_slice.png", &fx.render(&ob, &cam, size, &resident));

    // 4. Map view: depth slice at k = 0 with picks, orthographic top-down.
    let mut map = bare_state(&fx.scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Wave)]);
    map.layers.pick_markers = true;
    map.layers.rupture = true;
    map.layers.hypocentre = true;
    map.layers.domain_box = true;
    map.time = state.time.clone();
    for (n, node) in [[8usize, 8, 0], [20, 30, 0], [33, 12, 0]].iter().enumerate() {
        let p = fx.scene.grid.node_world_km(*node).to_array();
        map.picks.push(Pick {
            id: n as u32 + 1,
            target: PickTarget::World,
            node: node.map(|x| x as u32),
            node_km: p,
            hit_km: p,
            colour: svs_session::PICK_PALETTE[n],
            label: String::new(),
        });
    }
    let msize = [900u32, 1000u32];
    let mcam = map_camera(&fx.scene, 0.009, msize);
    save("04_map_view_picks.png", &fx.render(&map, &mcam, msize, &resident));

    // Timing at 1920 × 1080: draw + submit + wait, no readback; then with readback.
    let size = [1920u32, 1080u32];
    let target = RenderTarget::new(&fx.gpu, size);
    let view = ViewInputs { state: &state, camera: &cam, size };
    let wait = || fx.gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    for _ in 0..5 {
        fx.renderer.draw(&fx.gpu, &target, &view, &resident);
        wait();
    }
    let n = 60;
    let t0 = Instant::now();
    for _ in 0..n {
        fx.renderer.draw(&fx.gpu, &target, &view, &resident);
        wait();
    }
    let draw_ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(n);
    let t0 = Instant::now();
    for _ in 0..10 {
        fx.renderer.draw(&fx.gpu, &target, &view, &resident);
        let _ = target.read_rgba(&fx.gpu);
    }
    let read_ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
    println!(
        "1920x1080 default view: {draw_ms:.2} ms/frame (draw+wait), {read_ms:.2} ms with readback"
    );

    // Upload: the analytic L0 frame and a test-case-sized frame (161 × 161 × 71, §16.2).
    let f = fx.store.read_frame(0, frame).unwrap();
    let case_dims = [161usize, 161, 71];
    let case = codes_frame(case_dims, codes(&f).1, |n| ((n[0] * 7 + n[1] * 3 + n[2]) % 256) as u8);
    for (name, t) in [("analytic L0 40x36x20", &f), ("case-size 161x161x71", &case)] {
        let _ = ResidentVolume::upload(&fx.gpu, 0, 0, t).unwrap();
        wait();
        let reps = 20;
        let t0 = Instant::now();
        for _ in 0..reps {
            let _v = ResidentVolume::upload(&fx.gpu, 0, 0, t).unwrap();
            fx.gpu.queue.submit([]);
            wait();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(reps);
        let mb = t.dims.iter().product::<usize>() as f64 / 1e6;
        println!("upload {name} (u8 codes, {mb:.2} MB): {ms:.2} ms");
    }
}
