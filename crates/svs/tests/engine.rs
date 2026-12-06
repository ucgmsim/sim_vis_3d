//! The engine against a recording, gateable fetch: no store call on the ticking thread,
//! stale requests dropped, the decode-ahead ring, readiness and coarse-first presentation,
//! what reaches the store (stored levels, grids in view, no key twice), and (GPU) hidden
//! slices and the domain box in pixels.

mod common;

use common::*;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};
use svs::engine::Overrides;
use svs::plan::{Face, Owner, Source, planes, values_of};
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

/// The peak map follows the wavefield's level rule at the fetch seam: a close-up of a
/// depth cut inside grid 0's slab reads the level-0 slab peak (after the coarse peak); with
/// the cut below the slab nothing at level 0 is read.
#[test]
fn peak_map_reads_the_level0_slab_peak_only_inside_the_slab() {
    let peak = Source::Static(svs_store::StaticField::PeakMag);
    for (k_lo, inside) in [(2u32, true), (5, false)] {
        let store = Counting::of(multigrid_store());
        let scene = store.inner.scene().clone();
        assert_eq!((k_lo as usize) < scene.grids[0].level0_nk, inside);
        let mut e = engine(&store, None, 2, [4000, 3000], no_overrides());
        e.edit(|sc, s| {
            s.display.kind = svs_store::DisplayKind::PeakMag;
            drop(s.set_cut_index(sc, Axis::Z, CutSide::Lo, k_lo));
        });
        e.tick_until_ready();
        let keys: Vec<_> = store.calls().into_iter().map(|c| c.0).collect();
        let pos = |level: u8| {
            keys.iter().position(|k| k.grid == 0 && k.source == peak && k.level == level)
        };
        let coarse = pos(scene.grids[0].levels.len() as u8 - 1);
        assert!(coarse.is_some(), "the coarse peak: {keys:?}");
        if inside {
            assert!(pos(0).is_some(), "the level-0 slab peak: {keys:?}");
        } else {
            let l0: Vec<_> = keys.iter().filter(|k| k.grid == 0 && k.level == 0).collect();
            assert!(l0.is_empty(), "grid 0 level 0 below its slab: {l0:?}");
        }
    }
}

/// What reaches the store, on both fixtures: level 0 only for the surface and the planes of
/// grid 0's slab (never a level-0 volume or static where a slab exists), no key twice (the
/// pieces of one crop share its request); on the stack, no lower grid that is cut away or
/// out of view.
#[test]
fn requests_name_only_stored_levels_and_grids_in_view() {
    type Edit = fn(&svs_store::SceneInfo, &mut svs::state::ViewState);
    let edits: [Edit; 4] = [
        |_, _| {},
        |sc, s| drop(s.set_cut_index(sc, Axis::Z, CutSide::Lo, 2)),
        |sc, s| drop(s.set_cut_index(sc, Axis::Z, CutSide::Lo, 5)),
        |_, s| s.display.face_layer = svs::state::SliceLayer::Vs,
    ];
    for store in [single_store(), multigrid_store()] {
        let store = Counting::of(store);
        let scene = store.inner.scene().clone();
        let chunks = Some(uniform_chunks(&scene, [4, 4]));
        let mut e = engine(&store, None, 2, [4000, 3000], Overrides { chunks, ..no_overrides() });
        for edit in edits {
            e.edit(edit);
            e.tick_until_ready();
        }
        let keys: Vec<_> = store.calls().into_iter().map(|c| c.0).collect();
        let unique: std::collections::HashSet<_> = keys.iter().collect();
        assert_eq!(unique.len(), keys.len(), "a key read twice: {keys:?}");
        let g0 = &scene.grids[0];
        assert!(g0.has_slab());
        let slab_l0 = keys.iter().filter(|k| k.grid == 0 && k.level == 0);
        assert!(slab_l0.clone().any(|k| matches!(k.source, Source::Plane { .. })), "{keys:?}");
        for k in slab_l0 {
            match k.source {
                Source::Plane { axis: Axis::Z, index, .. } => {
                    assert!((index as usize) < g0.k_offset + g0.level0_nk, "below the slab: {k:?}")
                }
                Source::Plane { .. } | Source::Surface { .. } => {}
                _ => panic!("no level-0 volume or static: {k:?}"),
            }
        }
    }
    let away: [Edit; 2] =
        [|sc, s| drop(s.set_cut(sc, Axis::Z, CutSide::Hi, 0.5)), |_, s| s.camera.pitch_deg = 90.0];
    for edit in away {
        let store = Counting::of(multigrid_store());
        let mut e = engine(&store, None, 2, [4000, 3000], no_overrides());
        e.edit(edit);
        e.tick_until_ready();
        let calls = store.calls();
        assert!(calls.iter().all(|c| c.0.grid == 0), "{calls:?}");
    }
}

/// A slice inside the closed block is hidden: adding it leaves the picture byte-identical
/// and reads nothing more; with the block cut open it shows.
#[test]
fn hidden_slices_change_no_pixel_and_read_nothing() {
    let store = Counting::single();
    let size = [320, 240];
    let mut e = engine(&store, Some(gpu()), 2, size, no_overrides());
    let scene = e.scene();
    let shot = |e: &mut Session| {
        store.clear();
        let img = e.screenshot(size, false);
        let mut keys: Vec<_> = store.calls().into_iter().map(|c| c.0).collect();
        keys.sort_by_key(|k| format!("{k:?}"));
        (img.rgba, keys)
    };
    shot(&mut e);
    let (before, read) = shot(&mut e);
    let k = scene.grid.shape[2] as u32 / 2;
    e.edit(|sc, s| s.slices = vec![svs::state::Slice::at(sc, Axis::Z, k)]);
    let (hidden, read_hidden) = shot(&mut e);
    assert!(hidden == before, "a hidden slice changed the picture");
    assert_eq!(read_hidden, read, "a hidden slice was read");
    let ni = scene.grid.shape[0] as u32;
    e.edit(|sc, s| cut_at(sc, s, 0, 1, ni / 2));
    let (shown, _) = shot(&mut e);
    e.edit(|_, s| s.slices.clear());
    let (cut_only, _) = shot(&mut e);
    assert!(shown != cut_only, "the cut block shows the slice");
}
