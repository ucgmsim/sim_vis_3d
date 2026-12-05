//! Playback benchmark (DESIGN.md §27.7, WP-R5 acceptance): three visible block faces at
//! 1920×1080, playing as fast as the data allows, on (i) the default `SyntheticStore` and
//! (ii) a 2000 × 2000 × 100, 200 m store whose planes are generated lazily.
//!
//! `nix develop --command cargo run --release -p svs-engine --example playback_bench`
//! (`-- small` or `-- large` for one case; `SVS_BENCH_SECONDS` to change the 8 s run,
//! `SVS_BENCH_SPEED` the playback speed, default 8).
//!
//! The large store holds no arrays: every request computes its values from a closed-form
//! field at the level's node positions (point-sampled, not block-averaged), so its "decode"
//! cost is the field evaluation, about what a zstd decode of the same codes costs.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use svs_core::colour::Luts;
use svs_core::geometry::pyramid_factors;
use svs_core::{Axis, DisplayDefaults, DisplayKind, LevelInfo, NodeGrid, RuptureData, Sw4Georef};
use svs_engine::{Budgets, Engine, EngineOptions};
use svs_session::{Command, CommandBatch, Origin, SessionHandle};
use svs_store::{
    Companding, CostEstimate, SceneStore, StaticField, StoreError, StoreMeta, SyntheticStore,
    TexBuf, TexFrame,
};

/// A lazily evaluated store: nothing but metadata is held.
struct LazyStore {
    meta: StoreMeta,
    companding: Companding,
}

const AMP: f64 = 0.01;

impl LazyStore {
    fn new(shape: [usize; 3], nt: usize) -> Self {
        let grid = NodeGrid::isotropic(200.0, [0.0; 3], shape);
        let levels = pyramid_factors(shape)
            .into_iter()
            .enumerate()
            .map(|(l, f)| LevelInfo::of(&grid, l as u8, f))
            .collect();
        let mut display = DisplayDefaults::default();
        for k in DisplayKind::ALL {
            display.vmax.insert(*k, AMP);
            display.surface_vmax.insert(*k, AMP);
        }
        LazyStore {
            meta: StoreMeta {
                path: format!("lazy:{}x{}x{}", shape[0], shape[1], shape[2]),
                format_version: svs_schema::FORMAT_VERSION,
                ssi_header_sha256: "lazy".into(),
                grid,
                georef: Sw4Georef {
                    azimuth_deg: 0.0,
                    lon_lat_origin: [172.0, -43.5],
                    projection: String::new(),
                },
                frame_times_s: (0..nt).map(|n| (n + 1) as f64 * 0.1).collect(),
                levels,
                volume_finest_level: 0,
                curvilinear: false,
                f_max_hz: 1.0,
                stats: BTreeMap::new(),
                display,
                luts: Luts::reference(),
                vs_range_m_s: None,
                vp_max_m_s: None,
                layout_json: None,
                time_stride: 1,
                time_aggregate: "none".into(),
                grids: Vec::new(),
            },
            companding: Companding::standard(AMP, 1.05 * AMP).expect("valid"),
        }
    }

    /// A circular wave from the domain centre, decaying with depth.
    fn value(&self, x: f64, y: f64, z: f64, t: f64, cx: f64, cy: f64) -> f32 {
        let r = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
        let phase = 2.0 * std::f64::consts::PI * 0.3 * (t - r / 3000.0);
        let front = if r < 3000.0 * t { 1.0 } else { 0.05 };
        (AMP * front * (-z / 20_000.0).exp() * phase.sin().abs()) as f32
    }

    fn block(
        &self,
        level: u8,
        frame: usize,
        fixed: Option<(Axis, usize)>,
    ) -> Result<TexFrame, StoreError> {
        let l = self
            .meta
            .levels
            .get(usize::from(level))
            .ok_or_else(|| StoreError::OutOfRange("level".into()))?;
        let t = *self
            .meta
            .frame_times_s
            .get(frame)
            .ok_or_else(|| StoreError::OutOfRange("frame".into()))?;
        let g = self.meta.grid.level_grid(l.factors);
        let g0 = &self.meta.grid;
        let (cx, cy) = (g0.h_m[0] * g0.shape[0] as f64 / 2.0, g0.h_m[1] * g0.shape[1] as f64 / 2.0);
        let mut dims = l.shape;
        if let Some((a, _)) = fixed {
            dims[a.index()] = 1;
        }
        let mut data = Vec::with_capacity(dims.iter().product());
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let mut n = [i, j, k];
                    if let Some((a, idx)) = fixed {
                        n[a.index()] = idx;
                    }
                    let p = [0, 1, 2].map(|a| g.origin_m[a] + g.h_m[a] * n[a] as f64);
                    data.push(self.companding.encode(self.value(p[0], p[1], p[2], t, cx, cy)));
                }
            }
        }
        Ok(TexFrame { dims, buf: TexBuf::Codes { data, companding: self.companding } })
    }
}

impl SceneStore for LazyStore {
    fn meta(&self) -> &StoreMeta {
        &self.meta
    }
    fn level_shape(&self, level: u8) -> [usize; 3] {
        self.meta.levels[usize::from(level)].shape
    }
    fn read_frame(&self, level: u8, frame: usize) -> svs_store::Result<TexFrame> {
        self.block(level, frame, None)
    }
    fn read_plane(
        &self,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
    ) -> svs_store::Result<TexFrame> {
        self.block(level, frame, Some((axis, index)))
    }
    fn read_surface(&self, frame: usize, level: u8) -> svs_store::Result<TexFrame> {
        self.block(level, frame, Some((Axis::Z, 0)))
    }
    fn read_static(&self, _: StaticField, _: u8) -> svs_store::Result<TexFrame> {
        Err(StoreError::Absent("lazy store has no statics".into()))
    }
    fn rupture(&self) -> Option<&RuptureData> {
        None
    }
    fn decode_cost(&self, level: u8) -> CostEstimate {
        CostEstimate {
            values_per_frame: self.meta.levels[usize::from(level)].shape.iter().product::<usize>()
                as u64,
            chunks_per_frame: 1,
            seconds_per_frame: None,
        }
    }
}

fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

fn run(name: &str, store: Arc<dyn SceneStore>, seconds: f64, speed: f64) {
    let gpu = svs_engine::headless_gpu().expect("headless GPU");
    let adapter = gpu.info.adapter.clone();
    let threads = 7;
    let e = Engine::start(
        store,
        Some(gpu),
        EngineOptions {
            budgets: Budgets { ram_bytes: 4 << 30, vram_bytes: 3 << 30, decode_threads: threads },
            initial_view: None,
            ring_bytes: svs_engine::DEFAULT_RING_BYTES,
            viewport: [1920, 1080],
            auto_tick: None,
        },
    )
    .expect("engine");
    let shape = e.scene().grid.shape;
    let nt = e.scene().nt();
    // Default speed 8: the clock allows 80 frames/s, so the data path is the limit.
    e.submit(
        Origin::Gui,
        CommandBatch {
            commands: vec![
                Command::SetLooping { looping: true },
                Command::SetSpeed { speed },
                Command::Play,
            ],
            if_revision: None,
        },
    )
    .expect("play");
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(2) {
        e.tick(Instant::now());
    }
    let t0 = Instant::now();
    let (mut n, mut values, mut decode, mut upload, mut render, mut tick_ms, mut ticks) =
        (0u64, 0u64, 0.0, 0.0, 0.0, 0.0, 0u64);
    let mut levels = String::new();
    while t0.elapsed().as_secs_f64() < seconds {
        let t = Instant::now();
        let stats = e.tick(Instant::now());
        tick_ms += t.elapsed().as_secs_f64() * 1e3;
        ticks += 1;
        if let Some(s) = stats.filter(|s| s.complete) {
            n += 1;
            values += s.values_decoded;
            decode += s.decode_ms;
            upload += s.upload_ms;
            render += s.render_ms;
            levels = s
                .levels
                .iter()
                .map(|l| format!("{}=L{}", l.plane, l.level))
                .collect::<Vec<_>>()
                .join(" ");
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let st = e.status();
    let nf = n.max(1) as f64;
    println!(
        "{name}: {}x{}x{} nt {nt} on {adapter}, {threads} decode threads, 1920x1080\n  \
         {:.1} frames/s ({n} frames in {secs:.1} s), data_limited {}, effective speed {:.2}\n  \
         per frame: {:.0} values decoded, decode {:.1} ms (worker), upload {:.2} ms, render {:.2} ms; \
         mean tick {:.3} ms\n  levels: {levels}\n  ring {:.0} MB, peak RSS {:.0} MB",
        shape[0],
        shape[1],
        shape[2],
        n as f64 / secs,
        st.playback.data_limited,
        st.playback.effective_speed,
        values as f64 / nf,
        decode / nf,
        upload / nf,
        render / nf,
        tick_ms / ticks.max(1) as f64,
        e.resident_bytes() as f64 / 1e6,
        rss_mb(),
    );
    e.shutdown();
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_default();
    let seconds =
        std::env::var("SVS_BENCH_SECONDS").ok().and_then(|s| s.parse().ok()).unwrap_or(8.0);
    let speed = std::env::var("SVS_BENCH_SPEED").ok().and_then(|s| s.parse().ok()).unwrap_or(8.0);
    if which.is_empty() || which == "small" {
        run("default SyntheticStore", Arc::new(SyntheticStore::analytic()), seconds, speed);
    }
    if which.is_empty() || which == "large" {
        run(
            "lazy 2000x2000x100 @ 200 m",
            Arc::new(LazyStore::new([2000, 2000, 100], 300)),
            seconds,
            speed,
        );
    }
}
