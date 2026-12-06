//! Residency against a counting store, without a GPU: what is
//! requested, from which thread, what is dropped, the decode-ahead ring and ready_revision.

mod common;

use common::*;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};
use svs_core::Axis;
use svs_engine::{Source, values_of};
use svs_session::{Command, SliceSpec};

/// A camera from the south-west (the initial one): faces i = lo, j = lo and the top.
#[test]
fn back_faces_and_hidden_slices_are_never_requested() {
    let store = Counting::single();
    let e = engine(store.clone(), None, options(3, [4000, 3000]));
    let scene = e.scene().clone();
    // A hidden free slice and a visible one inside the uncut block.
    submit(
        &e,
        vec![
            Command::AddSlice { spec: SliceSpec::Depth { depth_km: 1.0 }, label: None },
            Command::AddSlice { spec: SliceSpec::Depth { depth_km: 2.0 }, label: None },
            Command::SetSliceVisible { id: 1, visible: false },
        ],
    );
    tick_until_ready(&e);
    let p = e.current_plan().unwrap();
    let labels: Vec<String> = p.pieces.iter().map(|p| p.label()).collect();
    // Each side face is two pieces: the level-0 slab and the level-1 rest below it.
    assert_eq!(labels, ["face:i_lo", "face:i_lo", "face:j_lo", "face:j_lo", "face:top"]);
    let slab = scene.grids[0].level0_nk as f64 - 0.5;
    for pl in &p.pieces {
        let want = if pl.part.k_range[0] < slab { 0 } else { scene.volume_finest_level };
        assert_eq!(pl.level, want, "a 4000 px view needs level 0 where it exists: {}", pl.label());
    }
    let calls = store.calls();
    assert!(!calls.is_empty());
    for c in &calls {
        assert_eq!(c.frame, 0, "{c:?}");
        match c.kind {
            Kind::Plane(Axis::X, i) => assert_eq!(i, 0, "only the i = 0 face: {c:?}"),
            Kind::Plane(Axis::Y, j) => assert_eq!(j, 0, "only the j = 0 face: {c:?}"),
            Kind::Plane(Axis::Z, _) => {
                panic!("depth plane requested: {c:?} (top is the surface; slices hidden)")
            }
            Kind::Frame => {
                assert_eq!(usize::from(c.level), scene.levels.len() - 1, "coarsest volume only")
            }
            Kind::Surface => {}
            Kind::Static(_) => panic!("no layer needs a static: {c:?}"),
        }
    }
    assert!(calls.iter().any(|c| c.kind == Kind::Surface));

    // From the north-east above: the other two side faces.
    store.clear();
    submit(
        &e,
        vec![Command::SetCamera {
            camera: svs_session::CameraPatch { yaw_deg: Some(45.0), ..Default::default() },
        }],
    );
    tick_until_ready(&e);
    let ni = scene.grid.shape[0] - 1;
    let nj = scene.grid.shape[1] - 1;
    for c in store.calls() {
        match c.kind {
            Kind::Plane(Axis::X, i) => assert_eq!(i, ni, "{c:?}"),
            Kind::Plane(Axis::Y, j) => assert_eq!(j, nj, "{c:?}"),
            Kind::Plane(Axis::Z, _) => panic!("{c:?}"),
            _ => {}
        }
    }
    // Cutting the top exposes the depth-2 km slice region: the top face is now a k plane
    // read from the volume dataset, the surface is not read.
    store.clear();
    submit(
        &e,
        vec![Command::SetCut {
            axis: svs_session::Axis::Z,
            side: svs_session::CutSide::Lo,
            to: svs_session::SlicePosition::Index(5),
        }],
    );
    tick_until_ready(&e);
    let calls = store.calls();
    assert!(calls.iter().any(|c| c.kind == Kind::Plane(Axis::Z, 5)), "{calls:?}");
    assert!(calls.iter().all(|c| c.kind != Kind::Surface));
}

#[test]
fn level_zero_is_not_requested_when_a_coarser_level_suffices() {
    let store = Counting::single();
    // A small view: one level-1 texel already covers a pixel.
    let e = engine(store.clone(), None, options(2, [24, 16]));
    tick_until_ready(&e);
    let p = e.current_plan().unwrap();
    assert!(p.pieces.iter().all(|p| p.level == 1), "{p:?}");
    let calls = store.calls();
    assert!(!calls.is_empty());
    assert!(calls.iter().all(|c| c.level == 1), "level 0 requested: {calls:?}");
    // Coarsest-level side faces come from the resident volume: no plane reads at all.
    assert!(calls.iter().all(|c| !matches!(c.kind, Kind::Plane(..))), "{calls:?}");
    let st = e.status();
    assert_eq!(st.frame_stats.values_decoded, {
        let s = e.scene();
        values_of(s, &svs_engine::DataKey { grid: 0, source: Source::Volume, level: 1, frame: 0 })
            + values_of(
                s,
                &svs_engine::DataKey {
                    grid: 0,
                    source: Source::Surface { crop: None },
                    level: 1,
                    frame: 0,
                },
            )
    });
}

#[test]
fn the_render_thread_makes_no_store_calls() {
    let store = Counting::single();
    let e = engine(store.clone(), None, options(2, [1600, 1000]));
    submit(&e, vec![Command::SetLooping { looping: true }, Command::Play]);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(600) {
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(1));
    }
    let me = std::thread::current().id();
    let calls = store.calls();
    assert!(calls.len() > 10, "playback decoded: {}", calls.len());
    assert!(calls.iter().all(|c| c.thread != me), "a store call ran on the ticking thread");
    assert!(e.status().frame_stats.presented > 2);
}

#[test]
fn stale_requests_are_dropped_after_a_scrub() {
    let store = Counting::single();
    store.set_open(false);
    let e = engine(store.clone(), None, options(1, [4000, 3000]));
    // Frame 0 requested; the single worker blocks in its first call.
    e.tick(Instant::now());
    let t0 = Instant::now();
    while store.calls().is_empty() {
        assert!(t0.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    let queued = e.status().pending.decode_jobs;
    assert!(queued >= 3, "frame 0's requests queued: {queued}");
    // Scrub.
    submit(&e, vec![Command::SetFrame { frame: 30 }]);
    e.tick(Instant::now());
    store.set_open(true);
    tick_until_ready(&e);
    let calls = store.calls();
    let at0 = calls.iter().filter(|c| c.frame == 0 && !matches!(c.kind, Kind::Static(_))).count();
    assert_eq!(at0, 1, "only the request already running reached the store: {calls:?}");
    assert!(calls.iter().filter(|c| c.frame == 30).count() >= 3);
    let (pc, discarded) = e.pool_counters();
    assert!(pc.dropped >= u64::from(queued) - 1, "{pc:?}");
    assert_eq!(discarded, 1, "the running frame-0 result was discarded");
    assert!(e.resident_keys().iter().all(|k| k.frame == 30));
}

#[test]
fn decode_ahead_fills_the_ring_in_the_play_direction_within_the_cap() {
    let store = Counting::single();
    let mut opts = options(3, [24, 16]);
    // Room for the current frame and four ahead.
    let probe = engine(store.clone(), None, opts.clone());
    tick_until_ready(&probe);
    let p = probe.current_plan().unwrap();
    let set: u64 = p.keys(0).iter().map(|k| values_of(probe.scene(), k)).sum();
    drop(probe);
    opts.ring_bytes = 5 * set + set / 2;
    let e = engine(store.clone(), None, opts.clone());
    tick_until_ready(&e);
    submit(&e, vec![Command::SetFrame { frame: 20 }, Command::Play]);
    // The same instant on every tick: one advance (the first is due at once), then the
    // period never elapses and the ring fills behind it.
    let now = Instant::now();
    let check = |e: &svs_engine::Engine, want: &[u32]| {
        let t0 = Instant::now();
        loop {
            e.tick(now);
            let frames: BTreeSet<u32> = e.resident_keys().iter().map(|k| k.frame).collect();
            if frames.iter().copied().eq(want.iter().copied())
                && e.status().pending.decode_jobs == 0
            {
                assert!(e.resident_bytes() <= opts.ring_bytes, "{} > cap", e.resident_bytes());
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(10), "ring {frames:?}, want {want:?}");
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    check(&e, &[21, 22, 23, 24, 25]);
    assert_eq!(e.snapshot().state.time.frame, 21);
    // Backwards.
    submit(&e, vec![Command::SetDirection { direction: -1 }]);
    check(&e, &[17, 18, 19, 20, 21]);
}

#[test]
fn ready_revision_advances_only_when_planes_are_resident() {
    let store = Counting::single();
    let e = engine(store.clone(), None, options(2, [4000, 3000]));
    tick_until_ready(&e);
    assert_eq!(e.status().ready_revision, 0);
    store.set_open(false);
    let rev = submit(&e, vec![Command::SetFrame { frame: 7 }]);
    for _ in 0..20 {
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(2));
    }
    let st = e.status();
    assert!(st.ready_revision < rev && !st.ready, "{st:?}");
    assert_eq!(st.shown_frame, 0, "the last complete frame stays up");
    assert!(e.wait_ready_blocking(rev, Duration::from_millis(50), false).is_err());
    store.set_open(true);
    tick_until_ready(&e);
    let st = e.status();
    assert_eq!((st.ready_revision, st.ready, st.shown_frame), (rev, true, 7));
    assert!(st.frame_stats.complete);
    // A camera-only change that keeps the levels is ready at once (no new requests).
    store.clear();
    let rev = submit(
        &e,
        vec![Command::SetCamera {
            camera: svs_session::CameraPatch {
                distance_km: Some(e.snapshot().state.camera.distance_km * 1.001),
                ..Default::default()
            },
        }],
    );
    e.tick(Instant::now());
    assert_eq!(e.status().ready_revision, rev);
    assert!(store.calls().is_empty());
}

/// with the volume from level 1, no volume, plane or static is ever requested finer
/// than level 1 (big viewport, side faces, a cut face, a free slice, the Vs overlay and
/// the peak), while the top face still reads the level-0 surface.
#[test]
fn absent_volume_levels_are_never_requested() {
    let store = Counting::with_volume_finest_level(1);
    let e = engine(store.clone(), None, options(3, [4000, 3000]));
    assert_eq!(e.scene().volume_finest_level, 1);
    assert!(e.scene().levels.len() >= 2);
    tick_until_ready(&e);
    let p = e.current_plan().unwrap();
    for pl in &p.pieces {
        let want = if pl.surface { 0 } else { 1 };
        assert_eq!(pl.level, want, "{} at a 4000 px view", pl.label());
    }
    assert!(store.calls().iter().any(|c| c.kind == Kind::Surface && c.level == 0));
    let views = [
        vec![Command::AddSlice { spec: SliceSpec::Depth { depth_km: 2.0 }, label: None }],
        vec![Command::SetCut {
            axis: svs_session::Axis::Z,
            side: svs_session::CutSide::Lo,
            to: svs_session::SlicePosition::Index(5),
        }],
        vec![Command::SetDisplay {
            display: svs_session::DisplayPatch {
                face_layer: Some(svs_session::SliceLayer::WaveOverVs { wave_opacity: 0.5 }),
                ..Default::default()
            },
        }],
        vec![Command::SetDisplay {
            display: svs_session::DisplayPatch {
                kind: Some(svs_core::DisplayKind::PeakMag),
                ..Default::default()
            },
        }],
    ];
    for commands in views {
        submit(&e, commands);
        tick_until_ready(&e);
    }
    let calls = store.calls();
    assert!(calls.iter().any(|c| matches!(c.kind, Kind::Static(_))), "{calls:?}");
    for c in &calls {
        if c.kind != Kind::Surface {
            assert!(c.level >= 1, "an absent level was requested: {c:?}");
        }
    }
}
