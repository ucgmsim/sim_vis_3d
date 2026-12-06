//! The engine against a recording, gateable fetch (what to request is the plan's, tested
//! in `pieces.rs`): no store call on the ticking thread, stale requests dropped, the
//! decode-ahead ring, readiness and coarse-first presentation, and (GPU, both adapters)
//! screenshots equal to a direct render of the same textures.

mod common;

use common::*;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};
use svs::engine::Overrides;
use svs::plan::{Face, Owner, Source, planes, values_of};
use svs::render::{RenderTarget, Renderer};
use svs::state::CutSide;
use svs_store::Axis;

fn no_overrides() -> Overrides {
    Overrides::default()
}

#[test]
fn the_render_thread_makes_no_store_calls() {
    let store = Counting::single();
    let mut e = engine(&store, None, 2, [1600, 1000], no_overrides());
    e.edit_playback(|sc, s, p| {
        p.looping = true;
        p.play(sc, s);
    });
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(600) {
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(1));
    }
    let me = std::thread::current().id();
    let calls = store.calls();
    assert!(calls.len() > 10, "playback decoded: {}", calls.len());
    assert!(calls.iter().all(|c| c.1 != me), "a store call ran on the ticking thread");
    assert!(e.engine.stats().frame.presented > 2);
}

#[test]
fn stale_requests_are_dropped_after_a_scrub() {
    let store = Counting::single();
    store.set_open(false);
    let mut e = engine(&store, None, 1, [4000, 3000], no_overrides());
    // Frame 0 requested; the single worker blocks in its first call.
    e.tick(Instant::now());
    let t0 = Instant::now();
    while store.calls().is_empty() {
        assert!(t0.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    let queued = e.engine.stats().pending_decodes;
    assert!(queued >= 3, "frame 0's requests queued: {queued}");
    e.edit(|sc, s| s.set_frame(sc, 30));
    e.tick(Instant::now());
    store.set_open(true);
    e.tick_until_ready();
    let calls = store.calls();
    let static_ = |k: &svs::plan::DataKey| matches!(k.source, Source::Static(_));
    let at0 = calls.iter().filter(|(k, _)| k.frame == 0 && !static_(k)).count();
    assert_eq!(at0, 1, "only the request already running reached the store: {calls:?}");
    assert!(calls.iter().filter(|(k, _)| k.frame == 30).count() >= 3);
    let (pc, discarded) = e.engine.pool_counters();
    assert!(pc.dropped >= u64::from(queued) - 1, "{pc:?}");
    assert_eq!(discarded, 1, "the running frame-0 result was discarded");
    assert!(e.engine.resident_keys().iter().all(|k| k.frame == 30));
}

#[test]
fn decode_ahead_fills_the_ring_in_the_play_direction_within_the_cap() {
    let store = Counting::single();
    // Room for the current frame and four ahead.
    let mut probe = engine(&store, None, 3, [24, 16], no_overrides());
    probe.tick_until_ready();
    let scene = probe.scene();
    let p = probe.engine.current_plan().unwrap();
    let set: u64 = p.keys(0).iter().map(|k| values_of(&scene, k)).sum();
    drop(probe);
    let cap = 5 * set + set / 2;
    let mut e =
        engine(&store, None, 3, [24, 16], Overrides { ring_bytes: Some(cap), ..no_overrides() });
    e.tick_until_ready();
    e.edit_playback(|sc, s, p| {
        s.set_frame(sc, 20);
        p.play(sc, s);
    });
    // The same instant on every tick: one advance (the first is due at once), then the
    // period never elapses and the ring fills behind it.
    let now = Instant::now();
    let check = |e: &mut Session, want: &[u32]| {
        let t0 = Instant::now();
        loop {
            e.tick(now);
            let frames: BTreeSet<u32> = e.engine.resident_keys().iter().map(|k| k.frame).collect();
            if frames.iter().copied().eq(want.iter().copied())
                && e.engine.stats().pending_decodes == 0
            {
                assert!(e.engine.resident_bytes() <= cap, "{} > cap", e.engine.resident_bytes());
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(10), "ring {frames:?}, want {want:?}");
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    check(&mut e, &[21, 22, 23, 24, 25]);
    assert_eq!(e.state.frame(&scene), 21);
    // Backwards.
    e.edit_playback(|_, _, p| p.direction = -1);
    check(&mut e, &[17, 18, 19, 20, 21]);
}

#[test]
fn ready_only_when_planes_are_resident() {
    let store = Counting::single();
    let mut e = engine(&store, None, 2, [4000, 3000], no_overrides());
    e.tick_until_ready();
    store.set_open(false);
    e.edit(|sc, s| s.set_frame(sc, 7));
    for _ in 0..20 {
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(2));
    }
    let st = e.engine.stats();
    assert!(!st.ready, "{st:?}");
    assert_eq!(st.frame.frame, 0, "the last complete frame stays up");
    store.set_open(true);
    e.tick_until_ready();
    let st = e.engine.stats();
    assert_eq!((st.ready, st.frame.frame), (true, 7));
    assert!(st.frame.complete);
    // A camera-only change that keeps the levels is ready at once (no new requests).
    store.clear();
    let before = e.engine.stats().frame.presented;
    e.edit(|_, s| s.camera.distance_km *= 1.001);
    e.tick(Instant::now());
    let st = e.engine.stats();
    assert!(st.ready && st.frame.presented > before, "{st:?}");
    assert!(store.calls().is_empty());
}

const VIEW: [u32; 2] = [400, 300];

/// A top-down close-up of the domain centre, offset by `dx_km` east.
fn close_up(e: &mut Session, dx_km: f64) {
    e.edit(|sc, s| {
        let c = sc.grid.node_world_km(sc.grid.shape.map(|n| n / 2));
        let cam = &mut s.camera;
        cam.target_km = [c.x + dx_km, c.y, 0.0];
        cam.distance_km = 1.5;
        cam.pitch_deg = 90.0;
        cam.yaw_deg = 180.0;
    });
}

#[test]
fn a_scrub_shows_the_coarse_frame_first_then_refines() {
    let store = Counting::single();
    let mut e = engine(&store, None, 2, VIEW, no_overrides());
    close_up(&mut e, 0.0);
    e.tick_until_ready();
    store.set_planes_open(false);
    e.edit(|sc, s| s.set_frame(sc, 7));
    e.tick_until(|e| e.engine.stats().frame.frame == 7);
    let st = e.engine.stats();
    assert!(!st.frame.complete && !st.ready, "{st:?}");
    let coarse = (e.scene().levels.len() - 1) as u8;
    let top = st.frame.levels.iter().find(|l| l.label() == "face:top").unwrap();
    assert_eq!((top.level, top.shown), (0, Some(coarse)), "drawn from the coarse volume");
    store.set_planes_open(true);
    e.tick_until_ready();
    let st = e.engine.stats();
    let top = st.frame.levels.iter().find(|l| l.label() == "face:top").unwrap();
    assert!(st.frame.complete && top.shown == Some(0), "{st:?}");
}

#[test]
fn outside_a_stale_crop_the_coarse_volume_leaves_no_pixel_blank() {
    let store = Counting::single();
    let chunks = Some(uniform_chunks(store.inner.scene(), [4, 4]));
    let mut e = engine(&store, Some(gpu()), 2, VIEW, Overrides { chunks, ..no_overrides() });
    close_up(&mut e, -1.0);
    e.tick_until_ready();
    assert_eq!(e.frame().background_pixels(), 0);
    // The new crop never arrives: the old one is gone and the face is drawn from the
    // coarse volume (whole, then around any resident crop).
    store.set_planes_open(false);
    let before = e.engine.stats().frame.presented;
    close_up(&mut e, 1.5);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(300) {
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(5));
    }
    let st = e.engine.stats();
    assert!(st.frame.presented > before && !st.frame.complete, "{st:?}");
    assert_eq!(e.frame().background_pixels(), 0, "nothing blank");
    store.set_planes_open(true);
    e.tick_until_ready();
    assert!(e.engine.stats().frame.complete);
    assert_eq!(e.frame().background_pixels(), 0);
}

#[test]
fn screenshot_equals_a_direct_render_of_the_same_textures() {
    let store = Counting::single();
    let gpu = gpu();
    let mut e = engine(&store, Some(gpu.clone()), 2, [640, 400], no_overrides());
    // A cut block, so clipped faces and the volume-sourced top face are exercised.
    e.edit(|sc, s| s.set_cut_index(sc, Axis::X, CutSide::Lo, 8));
    let size = [800, 500];
    let me = std::thread::current().id();
    let img = e.screenshot(size, false);
    assert!(store.calls().iter().all(|c| c.1 != me), "the screenshot caller decoded");
    assert!(img.distinct_colours() > 50, "faces drawn ({} colours)", img.distinct_colours());
    let rec = e.engine.last_screenshot_draw().unwrap();
    // The drawn planes (those with a piece).
    let drawn: Vec<_> = (rec.plan.planes.iter())
        .filter(|pl| rec.plan.pieces.iter().any(|pc| pc.owner == pl.owner))
        .map(|pl| pl.owner)
        .collect();
    assert_eq!(drawn.len(), 3, "three faces: {drawn:?}");
    assert_eq!(rec.state, e.state, "drawn for the current state");
    assert_eq!(rec.size, size);
    // Each side face is two pieces: the level-0 slab and the level-1 rest.
    let side = rec.plan.pieces.iter().filter(|p| !p.surface).count();
    assert_eq!(side, 4, "two side faces clipped to the cut block");
    assert!(rec.plan.block.is_some());
    assert!(rec.plan.pieces.last().unwrap().surface, "the top face is the surface, clipped too");
    let scene = e.scene();
    let r = Renderer::new(&gpu, &scene);
    let target = RenderTarget::new(&gpu, size);
    r.draw(&gpu, &target, &rec.view(), &rec.draw_list(&scene), &|k| rec.textures.get(k));
    let direct = target.read_rgba(&gpu);
    let differ = direct.chunks(4).zip(img.rgba.chunks(4)).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} pixels differ from the direct render");

    // With overlays: same scene underneath, overlays on top.
    let with = e.screenshot(size, true);
    let changed = with.rgba.chunks(4).zip(img.rgba.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(changed > 1000, "overlays painted {changed} pixels");
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)).sqrt()
}

/// At vertical exaggeration 2, with a cut on the
/// camera-facing side, the domain box is the cut block's outline (no edge of the uncut
/// domain in front of the cut face, no disagreement in depth extent) and its hidden edges
/// are depth-tested away behind the faces: every box pixel lies on a visible block edge.
#[test]
fn domain_box_outlines_the_cut_block_and_hides_behind_its_faces_at_ve_two() {
    let store = Counting::single();
    let mut e = engine(&store, Some(gpu()), 2, [640, 400], no_overrides());
    let scene = e.scene();
    let g = scene.grid;
    let centre = (g.node_world_km([0, 0, 0]) + g.node_world_km(g.shape.map(|n| n - 1))) / 2.0;
    e.edit(|sc, s| {
        s.set_cut_index(sc, Axis::X, CutSide::Hi, 22);
        s.layers.rupture = false;
        s.layers.hypocentre = false;
        let cam = &mut s.camera;
        cam.target_km = centre.to_array();
        cam.yaw_deg = 25.0;
        cam.pitch_deg = 28.0;
        cam.distance_km = 28.0;
        cam.vertical_exaggeration = 2.0;
    });
    let (w, h) = (800u32, 500u32);
    let img = e.screenshot([w, h], false);
    let rec = e.engine.last_screenshot_draw().unwrap();
    let cam = &rec.state.camera;
    assert_eq!(cam.vertical_exaggeration, 2.0);
    let cuts = rec.state.cut_indices(&scene);
    let (a, b) = (
        g.node_world_km(cuts.map(|c| c[0] as usize)),
        g.node_world_km(cuts.map(|c| c[1] as usize)),
    );
    let (lo, hi) = (a.min(b), a.max(b));
    let corner = |x: bool, y: bool, z: bool| {
        glam::DVec3::new(
            if x { hi.x } else { lo.x },
            if y { hi.y } else { lo.y },
            if z { hi.z } else { lo.z },
        )
    };
    let vis: Vec<Face> = (planes(&scene, &rec.state).iter())
        .filter_map(|p| match p.owner {
            Owner::Face(f) => Some(f),
            Owner::Slice(_) => None,
        })
        .collect();
    let xf = |x: bool| if x { Face::JHi } else { Face::JLo };
    let yf = |y: bool| if y { Face::IHi } else { Face::ILo };
    let zf = |z: bool| if z { Face::Top } else { Face::Bottom };
    let mut edges = Vec::new();
    for s in [false, true] {
        for t in [false, true] {
            edges.push((corner(false, s, t), corner(true, s, t), yf(s), zf(t)));
            edges.push((corner(s, false, t), corner(s, true, t), xf(s), zf(t)));
            edges.push((corner(s, t, false), corner(s, t, true), xf(s), yf(t)));
        }
    }
    let visible_edges: Vec<([f64; 2], [f64; 2])> = edges
        .iter()
        .filter(|e| vis.contains(&e.2) || vis.contains(&e.3))
        .map(|e| (cam.project([w, h], e.0.to_array()).0, cam.project([w, h], e.1.to_array()).0))
        .collect();
    assert_eq!(visible_edges.len(), 9, "three visible faces have nine edges");
    let bx = svs::render::BOX_RGB;
    let mut n = 0;
    for (i, px) in img.rgba.chunks(4).enumerate() {
        if (0..3).any(|c| (i32::from(px[c]) - i32::from(bx[c])).abs() > 2) {
            continue;
        }
        n += 1;
        let p = [(i as u32 % w) as f64, (i as u32 / w) as f64];
        let d = visible_edges.iter().map(|(a, b)| seg_dist(p, *a, *b)).fold(f64::MAX, f64::min);
        assert!(d <= 1.5, "box pixel {p:?} is {d:.1} px from every visible block edge");
    }
    assert!(n > 200, "the box is drawn ({n} px)");
}
