//! Load time, playback, scrub and drag latency, memory, for one store at 1920×1080.
//!
//! One run per process (so "cold" can be measured after dropping the file's pages:
//! `uv run scripts/drop_page_cache.py STORE` first). Prints one JSON object.
//!
//! `nix develop --command cargo run --release -p svs --example load_bench -- STORE [SECONDS]`
//!
//! Phases: store open (libhdf5 + attributes, chunk tables, rupture, relief, context,
//! calibration), GPU device, engine start (renderer pipelines, workers), first complete
//! frame (its decode / upload / render ms from `Status.frame_stats`). Then: steady playback
//! (speed 8, looping) of the default view and of a close-up, 30 random scrubs, 10 cut
//! drags of one layer, resident memory (VmRSS, VmHWM) and GPU memory (`nvidia-smi`).

use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};
use svs_engine::{Budgets, Engine, EngineOptions, Source};
use svs_session::{Axis, CameraPatch, Command, CommandBatch, CutSide, Origin, SlicePosition};
use svs_store::{Hdf5Store, SceneStore};

const SIZE: [u32; 2] = [1920, 1080];

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn submit(e: &Engine, commands: Vec<Command>) -> u64 {
    e.submit(Origin::Gui, CommandBatch { commands, if_revision: None })
        .unwrap_or_else(|err| panic!("refused: {err:?}"))
        .revision
}

/// Ticks until the current revision is ready and a complete frame of `frame` (if given)
/// has been presented; returns ms. Panics after 120 s.
fn until_complete(e: &Engine, frame: Option<u32>) -> f64 {
    let t0 = Instant::now();
    let rev = e.snapshot().revision;
    loop {
        e.tick(Instant::now());
        let st = e.status();
        let fs = &st.frame_stats;
        if st.ready
            && st.ready_revision >= rev
            && fs.complete
            && fs.revision >= rev
            && frame.is_none_or(|f| fs.frame == f)
        {
            return ms(t0);
        }
        assert!(t0.elapsed() < Duration::from_secs(120), "timed out: {st:?}");
        std::thread::sleep(Duration::from_micros(500));
    }
}

/// Ticks until a frame of the current revision (and `frame`, if given) has been
/// presented, complete or not (coarse first); returns ms.
fn until_shown(e: &Engine, frame: Option<u32>) -> f64 {
    let t0 = Instant::now();
    let rev = e.snapshot().revision;
    loop {
        e.tick(Instant::now());
        let fs = e.status().frame_stats.clone();
        if fs.presented > 0 && fs.revision >= rev && frame.is_none_or(|f| fs.frame == f) {
            return ms(t0);
        }
        assert!(t0.elapsed() < Duration::from_secs(120), "timed out");
        std::thread::sleep(Duration::from_micros(500));
    }
}

fn status_kb(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

/// GPU memory of this process (MiB) from `nvidia-smi`'s process table, if available.
fn gpu_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi").output().ok()?;
    let pid = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        let p = f.iter().position(|w| *w == pid)?;
        f[p..].iter().find_map(|w| w.strip_suffix("MiB")?.parse().ok())
    })
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Plays for `secs` and summarises the presented frames.
fn playback(e: &Engine, store: &Hdf5Store, secs: f64) -> Value {
    submit(e, vec![Command::SetLooping { looping: true }, Command::SetSpeed { speed: 8.0 }]);
    until_complete(e, None);
    store.reset_io_stats();
    submit(e, vec![Command::Play]);
    let t0 = Instant::now();
    let (mut n, mut last) = (0u64, e.status().frame_stats.presented);
    let (mut dec, mut up, mut ren, mut values) = (0.0, 0.0, 0.0, 0u64);
    let mut levels = std::collections::BTreeMap::<String, u8>::new();
    let mut last_frame = e.status().frame_stats.frame;
    let mut advanced = 0u64;
    while t0.elapsed().as_secs_f64() < secs {
        e.tick(Instant::now());
        let st = e.status();
        let fs = &st.frame_stats;
        if fs.presented != last {
            last = fs.presented;
            n += 1;
            dec += fs.decode_ms;
            up += fs.upload_ms;
            ren += fs.render_ms;
            values += fs.values_decoded;
            if fs.frame != last_frame {
                advanced += 1;
                last_frame = fs.frame;
            }
            for l in &fs.levels {
                levels.insert(l.plane.clone(), l.shown.unwrap_or(l.level));
            }
        }
        std::thread::sleep(Duration::from_micros(500));
    }
    let wall = t0.elapsed().as_secs_f64();
    submit(e, vec![Command::Pause]);
    let io = store.io_stats();
    let nf = n.max(1) as f64;
    json!({
        "presented_fps": n as f64 / wall,
        "advanced_fps": advanced as f64 / wall,
        "values_decoded_per_frame": values as f64 / nf,
        "mb_read_per_s": io.bytes as f64 / 1e6 / wall,
        "values_read_per_s": io.values as f64 / wall,
        "decode_ms": dec / nf, "upload_ms": up / nf, "render_ms": ren / nf,
        "levels": levels,
    })
}

fn main() {
    let t_main = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: load_bench STORE [SECONDS]");
    let secs: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5.0);

    // As `svs serve` / `svs view`: the store opens while the device is created.
    let t = Instant::now();
    let p = path.clone();
    let opening = std::thread::spawn(move || {
        let t = Instant::now();
        let s = Arc::new(Hdf5Store::open(std::path::Path::new(&p)).expect("store"));
        (s, ms(t))
    });
    let gpu = svs_render::GpuContext::shared_headless().expect("device");
    let gpu_ms = ms(t);
    let (store, open_ms) = opening.join().expect("open thread");
    let open_and_gpu_ms = ms(t);
    let timings = store.open_timings();
    let adapter = gpu.info.adapter.clone();

    let t = Instant::now();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let options = EngineOptions {
        budgets: Budgets { decode_threads: threads, ..Budgets::detect() },
        viewport: SIZE,
        auto_tick: None,
        ..EngineOptions::default()
    };
    let dyn_store: Arc<dyn SceneStore> = store.clone();
    let e = Engine::start(dyn_store, Some(gpu), options).expect("engine");
    let engine_ms = ms(t);
    let st = e.start_timings();

    let first_shown_ms = until_shown(&e, None);
    let first_ms = first_shown_ms + until_complete(&e, None);
    let fs = e.status().frame_stats.clone();
    let first = json!({
        "decode_ms": fs.decode_ms, "upload_ms": fs.upload_ms, "render_ms": fs.render_ms,
        "values": fs.values_decoded, "bytes": fs.bytes_requested,
        "levels": fs.levels.iter().map(|l| (l.plane.clone(), l.level)).collect::<Vec<_>>(),
    });
    let to_first_frame_ms = ms(t_main);
    let rss_first_mb = status_kb("VmRSS:") as f64 / 1024.0;

    let nt = e.scene().frame_times_s.len() as u32;
    let default_play = playback(&e, &store, secs);

    // Scrub: 30 random jumps.
    let mut seed = 0x9e37_79b9_u64;
    let mut scrub_shown = Vec::new();
    let mut scrub: Vec<f64> = (0..30)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let f = ((seed >> 33) % u64::from(nt)) as u32;
            submit(&e, vec![Command::SetFrame { frame: f }]);
            let shown = until_shown(&e, Some(f));
            scrub_shown.push(shown);
            shown + until_complete(&e, Some(f))
        })
        .collect();
    let scrub_shown_med = percentile(&mut scrub_shown, 0.5);
    let scrub_med = percentile(&mut scrub, 0.5);
    let scrub_p95 = percentile(&mut scrub, 0.95);

    // Drag: the east-west low cut inwards one layer at a time.
    let mut drag: Vec<f64> = (0..10)
        .map(|_| {
            submit(
                &e,
                vec![Command::SetCut {
                    axis: Axis::X,
                    side: CutSide::Lo,
                    to: SlicePosition::DeltaNodes(1),
                }],
            );
            until_complete(&e, None)
        })
        .collect();
    let drag_med = percentile(&mut drag, 0.5);
    let drag_max = percentile(&mut drag, 1.0);
    submit(&e, vec![Command::ResetCuts]);

    // Close-up: 8 km away, looking at the domain centre at the surface.
    let g = e.scene().grid;
    let c = g.node_world_km(g.shape.map(|n| n / 2));
    submit(
        &e,
        vec![Command::SetCamera {
            camera: CameraPatch {
                target_km: Some([c.x, c.y, 0.0]),
                distance_km: Some(8.0),
                ..Default::default()
            },
        }],
    );
    let close_first_ms = until_complete(&e, None);
    let close_play = playback(&e, &store, secs);

    // Pan while zoomed in (paused): 20 steps of 1 km east, each until complete.
    store.reset_io_stats();
    let mut pan: Vec<f64> = (1..=20)
        .map(|n| {
            submit(
                &e,
                vec![Command::SetCamera {
                    camera: CameraPatch {
                        target_km: Some([c.x + f64::from(n), c.y, 0.0]),
                        ..Default::default()
                    },
                }],
            );
            until_complete(&e, None)
        })
        .collect();
    let pan_io = store.io_stats();
    let pan_med = percentile(&mut pan, 0.5);
    let pan_max = percentile(&mut pan, 1.0);

    // Zoom in from the whole domain to a 3 km close-up: first shown (coarse) and
    // the selected levels shown (complete).
    submit(&e, vec![Command::ResetCamera]);
    until_complete(&e, None);
    submit(
        &e,
        vec![Command::SetCamera {
            camera: CameraPatch {
                target_km: Some([c.x, c.y, 0.0]),
                distance_km: Some(3.0),
                ..Default::default()
            },
        }],
    );
    let zoom_shown_ms = until_shown(&e, None);
    let zoom_in_ms = zoom_shown_ms + until_complete(&e, None);

    // Crops while panning a 3 km close-up looking straight down (23 steps of 6 km, west to
    // east across the centre): every frame presented on the way (coarse first, strips on
    // the coarse volume around a resident crop) has exactly the background pixels of the
    // step's complete frame, i.e. no blank strips.
    let bg = svs_render::BACKGROUND_RGB;
    let blank = |e: &Engine| {
        e.read_frame_rgba().map_or(0, |(px, _)| px.chunks(4).filter(|p| p[..3] == bg).count())
    };
    let (mut crop_frames, mut crop_blank_diff) = (0usize, 0usize);
    let mut crops_seen = std::collections::HashSet::new();
    for n in -11..=11 {
        let camera = CameraPatch {
            target_km: Some([c.x + 6.0 * f64::from(n), c.y, 0.0]),
            pitch_deg: Some(90.0),
            ..Default::default()
        };
        let rev = submit(&e, vec![Command::SetCamera { camera }]);
        let (t0, mut last, mut shown) = (Instant::now(), e.status().frame_stats.presented, vec![]);
        loop {
            e.tick(Instant::now());
            let st = e.status();
            let fs = &st.frame_stats;
            if fs.presented != last && fs.revision >= rev {
                last = fs.presented;
                shown.push(blank(&e));
                if fs.complete && st.ready && st.ready_revision >= rev {
                    break;
                }
            }
            assert!(t0.elapsed() < Duration::from_secs(120), "timed out");
            std::thread::sleep(Duration::from_micros(500));
        }
        for p in e.current_plan().map_or(vec![], |p| p.pieces) {
            if let Some(Source::Surface { crop: Some(c) } | Source::Plane { crop: Some(c), .. }) =
                p.request.map(|k| k.source)
            {
                crops_seen.insert(c);
            }
        }
        let full = *shown.last().expect("a complete frame");
        crop_frames += shown.len();
        crop_blank_diff =
            crop_blank_diff.max(shown.iter().map(|b| b.abs_diff(full)).max().unwrap());
    }
    assert_eq!(crop_blank_diff, 0, "blank pixels while crops update");

    let out = json!({
        "store": path, "adapter": adapter, "frames": nt,
        "open_ms": open_ms,
        "open": {
            "hdf5_ms": timings.hdf5_ms, "chunk_tables_ms": timings.chunk_tables_ms,
            "rupture_ms": timings.rupture_ms, "topography_ms": timings.topography_ms,
            "context_ms": timings.context_ms, "calibrate_ms": timings.calibrate_ms,
        },
        "gpu_device_ms": gpu_ms,
        "open_and_gpu_ms": open_and_gpu_ms,
        "engine_start_ms": engine_ms,
        "engine_start": {
            "scene_ms": st.scene_ms, "renderer_ms": st.renderer_ms, "total_ms": st.total_ms,
            "pipelines_ms": st.renderer.pipelines_ms, "textures_ms": st.renderer.textures_ms,
            "topo_ms": st.renderer.topo_ms, "rupture_ms": st.renderer.rupture_ms,
        },
        "first_frame_ms": first_ms,
        "first_shown_ms": first_shown_ms,
        "first": first,
        "process_to_first_frame_ms": to_first_frame_ms,
        "play_default": default_play,
        "scrub_ms": {"median": scrub_med, "p95": scrub_p95, "shown_median": scrub_shown_med},
        "pan_ms": {"median": pan_med, "max": pan_max, "mb_read": pan_io.bytes as f64 / 1e6},
        "zoom_in_ms": zoom_in_ms,
        "zoom_in_shown_ms": zoom_shown_ms,
        "crop_pan": {"frames": crop_frames, "max_blank_diff": crop_blank_diff,
                     "crops": crops_seen.len()},
        "drag_ms": {"median": drag_med, "max": drag_max},
        "closeup_first_ms": close_first_ms,
        "play_closeup": close_play,
        "rss_first_frame_mb": rss_first_mb,
        "rss_end_mb": status_kb("VmRSS:") as f64 / 1024.0,
        "rss_peak_mb": status_kb("VmHWM:") as f64 / 1024.0,
        // VmRSS counts the store's mapped pages read so far (file-backed, reclaimable).
        "rss_anon_end_mb": status_kb("RssAnon:") as f64 / 1024.0,
        "rss_file_end_mb": status_kb("RssFile:") as f64 / 1024.0,
        "gpu_mib": gpu_mib(),
        "resident_bytes": e.resident_bytes(),
    });
    println!("{}", serde_json::to_string_pretty(&out).expect("json"));
    e.shutdown();
}
