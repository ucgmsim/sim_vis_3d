//! Read benchmarks of `Hdf5Store` on the RCH store (WP-R2). Ignored by default; run with
//!
//! ```text
//! nix develop --command cargo test -p svs-store --release --test bench_rch -- --ignored --nocapture
//! ```
//!
//! Each case runs once untimed over its frames (warm page cache), then 7 timed runs on
//! frames 400..407 (median reported), on rayon pools of 1 and 8 threads. Chunks, values
//! and MB are per run from `Hdf5Store::io_stats`.
//!
//! §34: `SVS_BENCH_STORES` (comma-separated paths, relative to the repository root) runs
//! the same table on each store, e.g. the RCH store in the legacy codec, the lossless
//! default and code step 3:
//!
//! ```text
//! SVS_BENCH_STORES=.scratch/stores/rch_kdiff.svs.h5,.scratch/stores/rch.svs.h5,.scratch/stores/rch_step3.svs.h5
//! ```
#![cfg(feature = "hdf5")]

use std::path::Path;
use std::time::Instant;
use svs_core::Axis;
use svs_store::{Hdf5Store, SceneStore};

const RUNS: usize = 7;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// (median ms, chunks, values, MB) of `op(frame)` over `RUNS` frames.
fn bench(store: &Hdf5Store, op: &dyn Fn(usize)) -> (f64, u64, u64, f64) {
    for r in 0..RUNS {
        op(400 + r);
    }
    let mut ms = Vec::new();
    let mut stats = Default::default();
    for r in 0..RUNS {
        store.reset_io_stats();
        let t = Instant::now();
        op(400 + r);
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        stats = store.io_stats();
    }
    let s: svs_store::IoStats = stats;
    (median(ms), s.chunks, s.values, s.bytes as f64 / 1e6)
}

#[test]
#[ignore = "benchmark on .scratch/stores/rch.svs.h5 (release build)"]
fn bench_rch() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let list = std::env::var("SVS_BENCH_STORES")
        .unwrap_or_else(|_| ".scratch/stores/rch.svs.h5".to_owned());
    for rel in list.split(',').filter(|s| !s.is_empty()) {
        let path = root.join(rel);
        if !path.exists() {
            eprintln!("skipping: {} absent", path.display());
            continue;
        }
        println!("\n## {rel}");
        bench_store(&path);
    }
}

fn bench_store(path: &Path) {
    let store = Hdf5Store::open(path).unwrap();
    let s0 = store.level_shape(0);
    let s1 = store.level_shape(1);
    println!("RCH L0 {s0:?}, L1 {s1:?}, {} frames", store.meta().frame_times_s.len());
    type Case<'a> = (String, Box<dyn Fn(usize) + Sync + 'a>);
    let plane = |axis: Axis, index: usize, level: u8| -> Box<dyn Fn(usize) + Sync + '_> {
        let st = &store;
        Box::new(move |f| {
            st.read_plane(axis, index, f, level).unwrap();
        })
    };
    let mut cases: Vec<Case> = Vec::new();
    for (level, s) in [(0u8, s0), (1, s1)] {
        cases.push((
            format!("L{level} depth plane k={}", s[2] / 2),
            plane(Axis::Z, s[2] / 2, level),
        ));
        cases.push((
            format!("L{level} E-W section i={}", s[0] / 2),
            plane(Axis::X, s[0] / 2, level),
        ));
        cases.push((
            format!("L{level} N-S section j={}", s[1] / 2),
            plane(Axis::Y, s[1] / 2, level),
        ));
    }
    let st = &store;
    cases.push(("L1 whole frame".into(), Box::new(move |f| drop(st.read_frame(1, f).unwrap()))));
    cases.push(("L0 whole frame".into(), Box::new(move |f| drop(st.read_frame(0, f).unwrap()))));
    for (level, s) in [(0u8, s0), (1, s1)] {
        // Three block faces: the top surface and the faces i = ni − 1 and j = 0.
        cases.push((
            format!("L{level} 3 block faces"),
            Box::new(move |f| {
                st.read_surface(f, level).unwrap();
                st.read_plane(Axis::X, s[0] - 1, f, level).unwrap();
                st.read_plane(Axis::Y, 0, f, level).unwrap();
            }),
        ));
    }

    println!("| case | ms (1 thr) | ms (8 thr) | chunks | values | MB read |");
    println!("|---|---|---|---|---|---|");
    for (name, op) in &cases {
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        let (m1, c, v, mb) = one.install(|| bench(&store, op.as_ref()));
        let (m8, ..) = eight.install(|| bench(&store, op.as_ref()));
        println!("| {name} | {m1:.2} | {m8:.2} | {c} | {v} | {mb:.3} |");
    }

    // Playback: three block faces per frame for 50 consecutive frames, 5 runs.
    for level in [0u8, 1] {
        let s = store.level_shape(level);
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut ms = Vec::new();
            let mut stats = Default::default();
            for run in 0..6 {
                store.reset_io_stats();
                let t = Instant::now();
                pool.install(|| {
                    for f in 300..350 {
                        store.read_surface(f, level).unwrap();
                        store.read_plane(Axis::X, s[0] - 1, f, level).unwrap();
                        store.read_plane(Axis::Y, 0, f, level).unwrap();
                    }
                });
                // Run 0 warms the page cache.
                if run > 0 {
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
                stats = store.io_stats();
            }
            let st: svs_store::IoStats = stats;
            let m = median(ms);
            println!(
                "playback L{level}, {threads} thr: 50 frames in {m:.1} ms ({:.2} ms/frame, {:.0} frames/s); per frame {} chunks, {} values, {:.3} MB",
                m / 50.0,
                50e3 / m,
                st.chunks / 50,
                st.values / 50,
                st.bytes as f64 / 50e6
            );
        }
    }
}
