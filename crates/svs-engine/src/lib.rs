//! The session host (DESIGN.md §10.2, §12.2, §16, revised by §27): one [`Engine`] per
//! process owns the authoritative snapshot (`Mutex<Snapshot>` + `tokio::sync::watch`),
//! turns it into store requests (block faces and free slices at their levels, §27.3–§27.8),
//! decodes them on a worker pool off the render thread with decode-ahead (§27.5), uploads
//! what is resident and renders offscreen ([`Engine::tick`]), and renders screenshots with
//! overlays ([`Engine::screenshot_rgba`]). Implements [`SessionHandle`] for the GUI and the
//! server.
//!
//! Threads: the decode workers are the only callers of the store. The thread that calls
//! [`Engine::tick`] (the "render thread"; a driver thread when
//! [`EngineOptions::auto_tick`] is set) plans, uploads, renders and drives playback; it
//! never calls the store and never waits for a decode.
//!
//! Owner: WP-R5.
//!
//! `// R5:` decisions (design silent or overridden):
//! - Requests are keyed by data identity ([`DataKey`]: source, level, frame), so a face and
//!   a free slice on the same plane share one decode and one texture.
//! - A plane whose selected level is the coarsest is drawn from the coarsest volume (always
//!   resident, §27.3) instead of requesting the same data again as a plane.
//! - Presentation: a frame is presented when every request of it is resident ("complete");
//!   `ready_revision` advances only then. While the time does not change (camera moves,
//!   slice drags, cuts), an incomplete frame is presented as soon as its coarsest volume is
//!   resident, with missing planes sampled from that volume (§27.3 "something to show at
//!   once"); after a time change the last presented frame stays until the new one is
//!   complete (§27.5). Playback advances only to complete frames, so it slows rather than
//!   skips (§12.2).
//! - Statics (Vs, peak) are requested at the coarsest level, only when a layer needs them.
//! - Decode-ahead keeps up to [`MAX_AHEAD`] frames in the play direction, fewer if the
//!   ring cap ([`EngineOptions::ring_bytes`]) is reached; anything not wanted by the current
//!   plan (or a pending screenshot) is evicted at once.

mod crop;
mod faces;
mod lod;
mod overlay_pass;
mod plan;
mod pool;
mod scene;

pub use faces::{
    BlockBox, FACE_ID_BASE, FRONT_EPS, Face, FacePlane, slice_hidden_by_block, visible_faces,
};
pub use lod::{
    clip_to_frustum, coarser, level_for_pixel, pixel_km_at_nearest, select_level,
    select_level_shown,
};
pub use plan::{DataKey, Plan, PlaneKind, PlannedPlane, Source, plan, values_of};
pub use pool::PoolCounters;
pub use scene::scene_info;

use pool::{Decoded, Done, Pool};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};
use svs_core::colour::Luts;
use svs_core::{Camera, SceneInfo};
use svs_render::overlay::OverlayFlags;
use svs_render::{
    DrawClips, GpuContext, GpuError, RenderTarget, Renderer, ResidentPlane, ResidentStatic,
    ResidentView, ResidentVolume, StaticScene, ViewInputs, upload,
};
use svs_session::{
    ApiError, Applied, BoxFuture, CameraPatch, Command, CommandBatch, CommandError, ErrorCode,
    Event, FrameStats, LevelStatus, MemoryStatus, MomentCurve, MomentRate, Origin, Pending,
    PlaneLevel, PlaybackStatus, ReadyEvent, ScreenshotMeta, ScreenshotRequest, SessionHandle,
    Slice, SliceImageMeta, SliceImageQuery, SliceSource, SliceStatus, Snapshot, StateEvent, Status,
    ViewState,
};
use svs_store::{SceneStore, StaticField};
use tokio::sync::{broadcast, oneshot, watch};

/// Default decode-ahead ring cap (§27.5): 1 GiB.
pub const DEFAULT_RING_BYTES: u64 = 1 << 30;
/// Default offscreen viewport of [`Engine::tick`] (physical px).
pub const DEFAULT_VIEWPORT: [u32; 2] = [1920, 1080];
/// R5: most frames decoded ahead while playing (the ring cap may allow fewer).
pub const MAX_AHEAD: usize = 64;
/// R5: a change of camera, slices, cuts or layers within this long counts as dragging
/// (§27.4 "while playing or dragging").
pub const INTERACTION_HOLD: Duration = Duration::from_millis(200);
/// R5: the decode budget is this fraction of the playback period (§16.2's 0.7).
pub const BUDGET_FRACTION: f64 = 0.7;
/// R5: decode cost assumed before the first measurement (s per value).
pub const DEFAULT_SECONDS_PER_VALUE: f64 = 10e-9;
/// Ring of past events (`GET /events?since=`).
pub const EVENT_RING: usize = 1024;

/// Errors starting an engine.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// Store failure.
    #[error(transparent)]
    Store(#[from] svs_store::StoreError),
    /// GPU failure.
    #[error(transparent)]
    Gpu(#[from] GpuError),
    /// The initial view was refused.
    #[error("initial view: {0}")]
    View(String),
}

/// Memory and thread budgets (§16.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budgets {
    /// RAM for decoded frames, planes and series (bytes); default min(12 GB, 40% of RAM).
    pub ram_bytes: u64,
    /// VRAM for our textures (bytes); default 3 GB.
    pub vram_bytes: u64,
    /// Decode threads; default cores − 1.
    pub decode_threads: usize,
}

impl Budgets {
    /// The §16.1 defaults for this machine.
    pub fn detect() -> Self {
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("MemTotal:"))
                    .and_then(|l| l.split_whitespace().nth(1).and_then(|kb| kb.parse::<u64>().ok()))
            })
            .map_or(16 << 30, |kb| kb * 1024);
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        Budgets {
            ram_bytes: (12u64 << 30).min(total * 2 / 5),
            vram_bytes: 3 << 30,
            decode_threads: cores.saturating_sub(1).max(1),
        }
    }
}

/// How to start an engine.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// Budgets.
    pub budgets: Budgets,
    /// Initial view (`--state VIEW.json`); `None` = `ViewState::initial`.
    pub initial_view: Option<svs_session::SavedView>,
    /// Decode-ahead ring cap (bytes of decoded data held for future frames and the
    /// current one), §27.5.
    pub ring_bytes: u64,
    /// Offscreen viewport of [`Engine::tick`] (physical px); levels are selected for it.
    pub viewport: [u32; 2],
    /// Spawn a driver thread calling [`Engine::tick`] at this period (`None`: the caller
    /// ticks, as the GUI and the tests do).
    pub auto_tick: Option<Duration>,
}

impl Default for EngineOptions {
    /// Detected budgets, initial view, 1 GiB ring, 1920×1080, ticking every 16 ms.
    fn default() -> Self {
        EngineOptions {
            budgets: Budgets::detect(),
            initial_view: None,
            ring_bytes: DEFAULT_RING_BYTES,
            viewport: DEFAULT_VIEWPORT,
            auto_tick: Some(Duration::from_millis(16)),
        }
    }
}

/// A rendered screenshot.
#[derive(Debug, Clone)]
pub struct Screenshot {
    /// PNG bytes.
    pub png: Vec<u8>,
    /// What was drawn (the `X-Svs-*` headers).
    pub meta: ScreenshotMeta,
}

/// A slice image (§13.6): metadata and values.
#[derive(Debug, Clone)]
pub struct SliceImage {
    /// Metadata.
    pub meta: SliceImageMeta,
    /// Values, C order of `meta.shape`.
    pub values: svs_session::SliceImageData,
}

/// WP-L2: [`Engine::start`] phases (ms).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StartTimings {
    /// `scene_info` (stacking, relief summary).
    pub scene_ms: f64,
    /// `Renderer::new` (its own phases in `renderer`).
    pub renderer_ms: f64,
    /// The renderer's phases.
    pub renderer: svs_render::RendererTimings,
    /// The whole start.
    pub total_ms: f64,
}

/// Exactly what a draw was given, so a test (or a GUI) can redraw it with svs-render.
#[derive(Debug, Clone)]
pub struct DrawRecord {
    /// The state passed to the renderer (block faces as synthetic slices, §27.8).
    pub state: ViewState,
    /// Camera.
    pub camera: Camera,
    /// Target size (px).
    pub size: [u32; 2],
    /// Face clips.
    pub clips: DrawClips,
    /// Textures.
    pub resident: ResidentView,
    /// The plan drawn.
    pub plan: Plan,
    /// Frame drawn.
    pub frame: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Presented {
    revision: u64,
    frame: u32,
    resident: usize,
    complete: bool,
    viewport: [u32; 2],
}

#[derive(Debug, Clone)]
enum GpuTex {
    Volume(ResidentVolume),
    Static(ResidentStatic),
    /// A plane texture, its companding and (WP-L2) its crop's level (i, j) offset.
    Plane(wgpu::Texture, svs_store::Companding, [u32; 2]),
}

impl GpuTex {
    fn bytes(&self) -> u64 {
        let t = match self {
            GpuTex::Volume(v) => &v.texture,
            GpuTex::Static(s) => &s.texture,
            GpuTex::Plane(t, _, _) => t,
        };
        let s = t.size();
        let texel = if t.format() == svs_render::WAVE_FORMAT_F16 { 2 } else { 1 };
        u64::from(s.width) * u64::from(s.height) * u64::from(s.depth_or_array_layers) * texel
    }
}

struct Core {
    cache: HashMap<DataKey, Decoded>,
    failed: HashSet<DataKey>,
    gpu_tex: HashMap<DataKey, GpuTex>,
    target: Option<RenderTarget>,
    viewport: [u32; 2],
    tick_wanted: Vec<DataKey>,
    pinned: Vec<DataKey>,
    presented: Option<Presented>,
    last_advance: Option<Instant>,
    advances: VecDeque<(Instant, u32)>,
    seen: Option<Arc<Snapshot>>,
    last_interaction: Option<Instant>,
    seconds_per_value: f64,
    stats: FrameStats,
    ready_revision: Option<u64>,
    data_limited: bool,
    discarded: u64,
    last_record: Option<DrawRecord>,
    plan: Option<Plan>,
    /// WP-L2: the crop each visible piece last asked for (hysteresis, [`crop::apply`]).
    crops: HashMap<crop::CropId, Option<svs_store::Crop>>,
}

struct Inner {
    store: Arc<dyn SceneStore>,
    scene: SceneInfo,
    /// WP-L2: the store's lateral chunk extents, for cropped plane reads.
    chunks: crop::Chunks,
    gpu: Option<GpuContext>,
    renderer: Option<Renderer>,
    luts: Luts,
    overlay_extras: svs_render::overlay::OverlayExtras,
    options: EngineOptions,
    pool: Pool,
    session: Mutex<Arc<Snapshot>>,
    snap_tx: watch::Sender<Arc<Snapshot>>,
    status: Mutex<Arc<Status>>,
    status_cv: Condvar,
    status_tx: watch::Sender<Arc<Status>>,
    events_tx: broadcast::Sender<Event>,
    ring: Mutex<VecDeque<(u64, Event)>>,
    last_advance_event: Mutex<Option<Instant>>,
    last_status_event: Mutex<Option<Instant>>,
    core: Mutex<Core>,
    overlay: Mutex<Option<overlay_pass::OverlayPass>>,
    moment: Mutex<BTreeMap<MomentCurve, Arc<MomentRate>>>,
    gui_view_rect: Mutex<Option<[f32; 4]>>,
    shutdown: AtomicBool,
    ever_ready: AtomicBool,
    driver: Mutex<Option<std::thread::JoinHandle<()>>>,
    start_timings: Mutex<StartTimings>,
}

/// The session host.
pub struct Engine {
    inner: Arc<Inner>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn next_frame(frame: u32, direction: i8, nt: usize, looping: bool) -> Option<u32> {
    let want = i64::from(frame) + if direction >= 0 { 1 } else { -1 };
    if (0..nt as i64).contains(&want) {
        Some(want as u32)
    } else if looping && nt > 0 {
        Some(want.rem_euclid(nt as i64) as u32)
    } else {
        None
    }
}

/// The state handed to the renderer: block faces as synthetic axis slices (ids from
/// [`FACE_ID_BASE`]) clipped to the block, the top face as the surface, free slices kept.
pub fn render_state(state: &ViewState, plan: &Plan) -> (ViewState, DrawClips) {
    let mut rs = state.clone();
    let mut clips = DrawClips::default();
    rs.slices = Vec::new();
    for p in &plan.planes {
        if p.surface {
            clips.surface = p.clip;
            continue;
        }
        rs.slices.push(Slice {
            id: p.render_id,
            orientation: p.orientation,
            visible: true,
            layer: p.layer,
            label: None,
        });
        if let Some(c) = p.clip {
            clips.slices.push((p.render_id, c));
        }
    }
    rs.layers.surface = plan.planes.iter().any(|p| p.surface);
    (rs, clips)
}

fn merge_camera(c: &Camera, p: &CameraPatch) -> Camera {
    Camera {
        target_km: p.target_km.unwrap_or(c.target_km),
        yaw_deg: p.yaw_deg.unwrap_or(c.yaw_deg),
        pitch_deg: p.pitch_deg.unwrap_or(c.pitch_deg).clamp(-90.0, 90.0),
        distance_km: p.distance_km.unwrap_or(c.distance_km),
        projection: p.projection.unwrap_or(c.projection),
        vertical_exaggeration: p.vertical_exaggeration.unwrap_or(c.vertical_exaggeration),
    }
}

impl Inner {
    fn snapshot(&self) -> Arc<Snapshot> {
        lock(&self.session).clone()
    }

    fn status(&self) -> Arc<Status> {
        lock(&self.status).clone()
    }

    fn push_event(&self, revision: u64, e: Event) {
        let _ = self.events_tx.send(e.clone());
        let mut r = lock(&self.ring);
        r.push_back((revision, e));
        while r.len() > EVENT_RING {
            r.pop_front();
        }
    }

    fn submit(&self, origin: Origin, batch: CommandBatch) -> Result<Applied, CommandError> {
        let mut s = lock(&self.session);
        let (next, applied) = svs_session::apply(&self.scene, &s, origin.clone(), &batch)?;
        let next = Arc::new(next);
        *s = next.clone();
        let _ = self.snap_tx.send(next);
        drop(s);
        let coalesce = matches!(origin, Origin::Playback) && applied.ops == ["advance"] && {
            let mut last = lock(&self.last_advance_event);
            let now = Instant::now();
            let skip = last.is_some_and(|t| now.duration_since(t) < Duration::from_millis(100));
            if !skip {
                *last = Some(now);
            }
            skip
        };
        if !coalesce {
            self.push_event(
                applied.revision,
                Event::State(StateEvent {
                    revision: applied.revision,
                    origin,
                    ops: applied.ops.clone(),
                    changed: applied.changed.clone(),
                }),
            );
        }
        Ok(applied)
    }

    fn frame_period(&self, state: &ViewState) -> f64 {
        let t = &self.scene.frame_times_s;
        let f = state.time.frame as usize;
        let dt = match (t.get(f), t.get(f + 1)) {
            (Some(a), Some(b)) => b - a,
            _ if t.len() >= 2 => t[1] - t[0],
            _ => 0.1,
        };
        dt.abs().max(1e-6) / state.time.speed.max(1e-6)
    }

    fn wanted_for(&self, p: &Plan, state: &ViewState, playing: bool) -> Vec<DataKey> {
        let f = state.time.frame;
        let mut w = p.keys(f);
        if playing {
            let set: u64 = w
                .iter()
                .filter(|k| !matches!(k.source, Source::Static(_)))
                .map(|k| values_of(&self.scene, k))
                .sum::<u64>()
                .max(1);
            let nt = self.scene.frame_times_s.len();
            let n_ahead = ((self.options.ring_bytes / set).saturating_sub(1) as usize)
                .min(MAX_AHEAD)
                .min(nt.saturating_sub(1));
            let mut frame = f;
            for _ in 0..n_ahead {
                let Some(n) = next_frame(frame, state.time.direction, nt, state.time.looping)
                else {
                    break;
                };
                frame = n;
                w.extend(p.keys(n).into_iter().filter(|k| !matches!(k.source, Source::Static(_))));
            }
        }
        w
    }

    /// Hands the wanted keys (pinned screenshot keys first) to the pool, absorbs finished
    /// requests and evicts what nothing wants.
    fn request(&self, core: &mut Core) {
        let mut all = core.pinned.clone();
        all.extend(core.tick_wanted.iter().copied());
        let done = {
            let (cache, failed) = (&core.cache, &core.failed);
            self.pool.replan(&all, |k| cache.contains_key(k) || failed.contains(k))
        };
        let wanted: HashSet<DataKey> = all.into_iter().collect();
        self.absorb(core, done, &wanted);
        core.cache.retain(|k, _| wanted.contains(k));
    }

    fn absorb(&self, core: &mut Core, done: Vec<Done>, wanted: &HashSet<DataKey>) {
        for d in done {
            match d.result {
                Ok(dec) => {
                    if dec.values > 0 {
                        let spv = dec.decode_ms / 1e3 / dec.values as f64;
                        core.seconds_per_value = 0.8 * core.seconds_per_value + 0.2 * spv;
                    }
                    if wanted.contains(&d.key) {
                        core.cache.insert(d.key, dec);
                    } else {
                        core.discarded += 1;
                    }
                }
                Err(e) => {
                    log::warn!("decode failed for {:?}: {e}", d.key);
                    core.failed.insert(d.key);
                    let rev = self.snapshot().revision;
                    let mut err = ApiError::new(ErrorCode::DecodeFailed, e.to_string());
                    err.detail =
                        Some(serde_json::json!({"frame": d.key.frame, "level": d.key.level}));
                    self.push_event(rev, Event::Error(err));
                }
            }
        }
    }

    fn over_budget(&self, core: &Core, p: &Plan, state: &ViewState, playing: bool) -> bool {
        let keys = p.keys(state.time.frame);
        let values: u64 = keys
            .iter()
            .filter(|k| playing || !core.cache.contains_key(k))
            .map(|k| values_of(&self.scene, k))
            .sum();
        let threads = self.options.budgets.decode_threads.max(1) as f64;
        values as f64 * core.seconds_per_value / threads
            > BUDGET_FRACTION * self.frame_period(state)
    }

    fn upload(&self, gpu: &GpuContext, key: &DataKey, dec: &Decoded) -> Option<GpuTex> {
        let t = &*dec.frame;
        let r = match key.source {
            Source::Volume | Source::Surface { .. } => {
                ResidentVolume::upload(gpu, key.level, key.frame, t).map(|mut v| {
                    v.offset = crop_offset(key.source);
                    GpuTex::Volume(v)
                })
            }
            Source::Static(_) => ResidentStatic::upload(gpu, key.level, t).map(GpuTex::Static),
            Source::Plane { .. } => {
                upload::texture_3d(gpu, "svs plane", t.dims, &t.buf).map(|tex| {
                    GpuTex::Plane(
                        tex,
                        t.buf.companding().unwrap_or(placeholder_companding()),
                        crop_offset(key.source),
                    )
                })
            }
        };
        r.map_err(|e| log::warn!("upload failed for {key:?}: {e}")).ok()
    }

    /// Uploads what `plan` needs at `frame` and draws it into `target`. Returns (upload ms,
    /// render ms, record).
    fn draw(
        &self,
        core: &mut Core,
        state: &ViewState,
        p: &Plan,
        frame: u32,
        target: &RenderTarget,
    ) -> (f64, f64, DrawRecord) {
        let gpu = self.gpu.as_ref().expect("draw needs a GPU");
        let renderer = self.renderer.as_ref().expect("renderer with GPU");
        let keys = p.keys(frame);
        let t0 = Instant::now();
        for k in &keys {
            if !core.gpu_tex.contains_key(k)
                && let Some(dec) = core.cache.get(k)
                && let Some(t) = self.upload(gpu, k, dec)
            {
                core.gpu_tex.insert(*k, t);
            }
        }
        let upload_ms = t0.elapsed().as_secs_f64() * 1e3;
        let get = |k: &DataKey| core.gpu_tex.get(k);
        let mut resident = ResidentView::default();
        if let Some(GpuTex::Volume(v)) = get(&keys[0]) {
            resident.volume = Some(v.clone());
        }
        // WP-MG2: the shown lower grids' coarsest volumes and statics.
        for &(grid, level) in &p.lower {
            let mut r = svs_render::ResidentGrid { grid, volume: None, peak: None, vs: None };
            if let Some(GpuTex::Volume(v)) =
                get(&DataKey { grid, source: Source::Volume, level, frame })
            {
                r.volume = Some(v.clone());
            }
            for s in &p.statics {
                let key = DataKey { grid, source: Source::Static(*s), level, frame: 0 };
                if let Some(GpuTex::Static(st)) = get(&key) {
                    match s {
                        StaticField::Vs => r.vs = Some(st.clone()),
                        StaticField::PeakMag => r.peak = Some(st.clone()),
                        StaticField::Mask | StaticField::SurfaceVs => {}
                    }
                }
            }
            resident.grids.push(r);
        }
        for pl in &p.planes {
            let Some(source) = pl.source else { continue };
            let key = DataKey { grid: pl.grid, source, level: pl.level, frame };
            match (source, get(&key)) {
                (Source::Surface { .. }, Some(GpuTex::Volume(v))) => {
                    resident.surface = Some(v.clone())
                }
                (Source::Plane { index, .. }, Some(GpuTex::Plane(t, c, offset))) => {
                    let dup = resident.planes.iter().any(|r| {
                        r.slice_id == pl.render_id
                            && r.grid == pl.grid
                            && r.level == pl.level
                            && r.index == index
                    });
                    if !dup {
                        resident.planes.push(ResidentPlane {
                            slice_id: pl.render_id,
                            level: pl.level,
                            index,
                            frame,
                            texture: t.clone(),
                            companding: *c,
                            grid: pl.grid,
                            offset: *offset,
                        })
                    }
                }
                _ => {}
            }
        }
        for s in &p.statics {
            let key = DataKey { grid: 0, source: Source::Static(*s), level: p.coarse, frame: 0 };
            if let Some(GpuTex::Static(st)) = get(&key) {
                match s {
                    StaticField::Vs => resident.vs = Some(st.clone()),
                    StaticField::PeakMag => resident.peak = Some(st.clone()),
                    StaticField::Mask => resident.mask = Some(st.clone()),
                    StaticField::SurfaceVs => resident.surface_vs = Some(st.clone()),
                }
            }
        }
        let (rs, clips) = render_state(state, p);
        let t1 = Instant::now();
        renderer.draw_clipped(
            gpu,
            target,
            &ViewInputs { state: &rs, camera: &state.camera, size: target.size },
            &resident,
            &clips,
        );
        // WP-L1: wait for the frame on the device. Without a poll nothing in the headless
        // engine (serve, benchmarks) ever reclaims finished submissions, so textures
        // replaced every frame and their staging buffers piled up until wgpu ran out of
        // memory at production scale; it also makes render_ms GPU time, not encode time.
        if let Err(e) = gpu.device.poll(wgpu::PollType::wait_indefinitely()) {
            log::warn!("device poll after draw: {e}");
        }
        let render_ms = t1.elapsed().as_secs_f64() * 1e3;
        let keep: HashSet<DataKey> =
            keys.iter().chain(&core.pinned).chain(&core.tick_wanted).copied().collect();
        core.gpu_tex.retain(|k, _| keep.contains(k));
        let record = DrawRecord {
            state: rs,
            camera: state.camera.clone(),
            size: target.size,
            clips,
            resident,
            plan: p.clone(),
            frame,
        };
        (upload_ms, render_ms, record)
    }

    fn tick(&self, now: Instant) -> Option<FrameStats> {
        let mut core = lock(&self.core);
        let core = &mut *core;
        let mut snap = self.snapshot();
        if core.seen.as_ref().map(|s| s.revision) != Some(snap.revision) {
            if let Some(prev) = &core.seen {
                let (a, b) = (&prev.state, &snap.state);
                if a.camera != b.camera
                    || a.slices != b.slices
                    || a.block != b.block
                    || a.layers != b.layers
                {
                    core.last_interaction = Some(now);
                }
            }
            core.seen = Some(snap.clone());
        }
        let interacting =
            core.last_interaction.is_some_and(|t| now.duration_since(t) < INTERACTION_HOLD);
        let playing = snap.state.time.playing;
        let mut p = plan(&self.scene, &snap.state, core.viewport);
        // WP-L2: each piece reads only the chunks its view needs (before the budget test,
        // which then counts the cropped values).
        crop::apply(&mut p, &self.scene, &self.chunks, &mut core.crops);
        if (playing || interacting) && self.over_budget(core, &p, &snap.state, playing) {
            p = p.coarsened(&self.scene);
            crop::apply(&mut p, &self.scene, &self.chunks, &mut core.crops);
        }
        core.tick_wanted = self.wanted_for(&p, &snap.state, playing);
        self.request(core);

        if playing {
            let period = self.frame_period(&snap.state);
            let due =
                core.last_advance.is_none_or(|t| now.duration_since(t).as_secs_f64() >= period);
            if due {
                let t = &snap.state.time;
                let next =
                    next_frame(t.frame, t.direction, self.scene.frame_times_s.len(), t.looping);
                let ready =
                    next.is_none_or(|n| p.keys(n).iter().all(|k| core.cache.contains_key(k)));
                if ready {
                    let batch =
                        CommandBatch { commands: vec![Command::Advance], if_revision: None };
                    if self.submit(Origin::Playback, batch).is_ok() {
                        core.last_advance = Some(match core.last_advance {
                            Some(t) if now.duration_since(t).as_secs_f64() < 2.0 * period => {
                                t + Duration::from_secs_f64(period)
                            }
                            _ => now,
                        });
                        snap = self.snapshot();
                        core.advances.push_back((now, snap.state.time.frame));
                        while core.advances.len() > 32 {
                            core.advances.pop_front();
                        }
                        core.seen = Some(snap.clone());
                        core.data_limited = false;
                        core.tick_wanted =
                            self.wanted_for(&p, &snap.state, snap.state.time.playing);
                        self.request(core);
                    }
                } else {
                    core.data_limited = true;
                }
            }
        } else {
            core.last_advance = None;
            core.data_limited = false;
            core.advances.clear();
        }
        let stats = self.present(core, &snap, &p);
        core.plan = Some(p);
        self.publish_status(core, &snap);
        stats
    }

    fn present(&self, core: &mut Core, snap: &Arc<Snapshot>, p: &Plan) -> Option<FrameStats> {
        let frame = snap.state.time.frame;
        let keys = p.keys(frame);
        let resident = keys.iter().filter(|k| core.cache.contains_key(k)).count();
        let complete = resident == keys.len();
        let same_frame = core.presented.is_none_or(|q| q.frame == frame);
        // WP-L2 coarse first: on open, a scrub or a camera jump, present as soon as the
        // coarsest volumes (grid 0 and the shown lower grids) of the frame are resident, and
        // again as finer planes arrive. While playing, a new frame is shown only complete
        // (the advance waits for it), as before.
        let coarse_ready = keys[..1 + p.lower.len()].iter().all(|k| core.cache.contains_key(k));
        let playing = snap.state.time.playing;
        if !(complete || (coarse_ready && (same_frame || !playing))) {
            return None;
        }
        let sig = Presented {
            revision: snap.revision,
            frame,
            resident,
            complete,
            viewport: core.viewport,
        };
        if core.presented == Some(sig) {
            return None;
        }
        let (mut upload_ms, mut render_ms) = (0.0, 0.0);
        if let Some(gpu) = &self.gpu {
            let size = core.viewport;
            let target = match core.target.take() {
                Some(t) if t.size == size => t,
                _ => RenderTarget::new(gpu, size),
            };
            let (u, r, _) = self.draw(core, &snap.state, p, frame, &target);
            (upload_ms, render_ms) = (u, r);
            core.target = Some(target);
        }
        let mut stats = FrameStats {
            presented: core.stats.presented + 1,
            revision: snap.revision,
            frame,
            complete,
            upload_ms,
            render_ms,
            ..FrameStats::default()
        };
        for k in &keys {
            if let Some(d) = core.cache.get(k) {
                stats.values_decoded += d.values;
                stats.bytes_requested += d.bytes;
                stats.decode_ms += d.decode_ms;
            }
        }
        stats.levels.push(PlaneLevel {
            plane: "volume".into(),
            level: p.coarse,
            shown: Some(p.coarse),
        });
        for pl in &p.planes {
            // WP-L2: a plane not yet resident is drawn from its grid's coarsest volume.
            let coarsest = |g: u8| {
                if g == 0 { Some(p.coarse) } else { p.lower.iter().find(|l| l.0 == g).map(|l| l.1) }
            };
            let shown = match pl.source {
                Some(source) => {
                    if core.cache.contains_key(&DataKey {
                        grid: pl.grid,
                        source,
                        level: pl.level,
                        frame,
                    }) {
                        Some(pl.level)
                    } else {
                        coarsest(pl.grid)
                    }
                }
                None => Some(pl.level),
            };
            stats.levels.push(PlaneLevel { plane: pl.label(), level: pl.level, shown });
        }
        log::debug!(
            "frame {frame} rev {} complete {complete}: {} values, {} bytes, decode {:.2} ms, upload {:.2} ms, render {:.2} ms, levels {:?}",
            snap.revision,
            stats.values_decoded,
            stats.bytes_requested,
            stats.decode_ms,
            stats.upload_ms,
            stats.render_ms,
            stats.levels.iter().map(|l| (l.plane.as_str(), l.level)).collect::<Vec<_>>()
        );
        core.presented = Some(sig);
        core.stats = stats.clone();
        if complete && core.ready_revision.is_none_or(|r| snap.revision >= r) {
            let first = core.ready_revision.is_none_or(|r| snap.revision > r);
            core.ready_revision = Some(snap.revision);
            self.ever_ready.store(true, Ordering::Release);
            if first {
                self.push_event(
                    snap.revision,
                    Event::Ready(ReadyEvent { revision: snap.revision, shown_frame: frame }),
                );
            }
        }
        Some(stats)
    }

    fn publish_status(&self, core: &Core, snap: &Snapshot) {
        let p = core.plan.as_ref();
        let coarse = self.scene.levels.len().saturating_sub(1) as u8;
        let shown_frame = core.presented.map_or(snap.state.time.frame, |q| q.frame);
        let slices = snap
            .state
            .slices
            .iter()
            .map(|s| {
                let pl =
                    p.and_then(|p| p.planes.iter().find(|pl| pl.kind == PlaneKind::Slice(s.id)));
                match pl {
                    Some(pl) => {
                        let plane = pl.source.is_some_and(|source| {
                            core.cache.contains_key(&DataKey {
                                grid: pl.grid,
                                source,
                                level: pl.level,
                                frame: shown_frame,
                            })
                        });
                        SliceStatus {
                            id: s.id,
                            shown_level: Some(if plane { pl.level } else { coarse }),
                            target_level: pl.level,
                            source: if plane { SliceSource::Plane } else { SliceSource::Volume },
                            frame: core.presented.map(|q| q.frame),
                        }
                    }
                    None => SliceStatus {
                        id: s.id,
                        shown_level: None,
                        target_level: coarse,
                        source: SliceSource::Volume,
                        frame: None,
                    },
                }
            })
            .collect();
        let effective_speed = match (core.advances.front(), core.advances.back()) {
            (Some(a), Some(b)) if b.0 > a.0 => {
                let t = &self.scene.frame_times_s;
                let sim = (t[b.1 as usize] - t[a.1 as usize]).abs();
                sim / b.0.duration_since(a.0).as_secs_f64()
            }
            _ => 0.0,
        };
        let st = Status {
            planned_revision: snap.revision,
            ready_revision: core.ready_revision.unwrap_or(0),
            ready: core.ready_revision.is_some_and(|r| r >= snap.revision)
                && !snap.state.time.playing,
            shown_frame,
            volume: LevelStatus { shown: core.presented.map(|_| coarse), target: coarse },
            slices,
            pending: Pending { decode_jobs: self.pool.pending() as u32 },
            playback: PlaybackStatus { effective_speed, data_limited: core.data_limited },
            memory: MemoryStatus {
                ram_bytes: core.cache.values().map(|d| d.bytes).sum(),
                ram_budget: self.options.budgets.ram_bytes,
                vram_bytes: core.gpu_tex.values().map(GpuTex::bytes).sum(),
                vram_budget: self.options.budgets.vram_bytes,
            },
            preload: Default::default(),
            gpu: self.gpu.as_ref().map(|g| g.info.clone()).unwrap_or_default(),
            gui_view_rect: *lock(&self.gui_view_rect),
            frame_stats: core.stats.clone(),
        };
        let mut cur = lock(&self.status);
        if **cur != st {
            let st = Arc::new(st);
            *cur = st.clone();
            drop(cur);
            self.status_cv.notify_all();
            let _ = self.status_tx.send(st.clone());
            let mut last = lock(&self.last_status_event);
            let now = Instant::now();
            if last.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(250)) {
                *last = Some(now);
                drop(last);
                self.push_event(snap.revision, Event::Status(Box::new((*st).clone())));
            }
        }
    }

    fn wait_ready_blocking(
        &self,
        revision: u64,
        timeout: Duration,
        allow_playing: bool,
    ) -> Result<Arc<Status>, ApiError> {
        let deadline = Instant::now() + timeout;
        let mut g = lock(&self.status);
        loop {
            if self.snapshot().state.time.playing && !allow_playing {
                return Err(ApiError::new(ErrorCode::Playing, "the session is playing"));
            }
            if self.ever_ready.load(Ordering::Acquire) && g.ready_revision >= revision {
                return Ok(g.clone());
            }
            let now = Instant::now();
            if now >= deadline {
                let mut e = ApiError::new(
                    ErrorCode::Timeout,
                    format!("revision {revision} not ready after {timeout:?}"),
                );
                e.detail = serde_json::to_value(&**g).ok();
                return Err(e);
            }
            let step = (deadline - now).min(Duration::from_millis(100));
            g = self.status_cv.wait_timeout(g, step).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn screenshot(
        &self,
        size: [u32; 2],
        camera: Option<&CameraPatch>,
        frame: Option<u32>,
        overlays: Option<OverlayFlags>,
        timeout: Duration,
    ) -> Result<(Vec<u8>, ScreenshotMeta), ApiError> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Err(ApiError::new(ErrorCode::Unavailable, "no GPU adapter (headless)"));
        };
        let size = [size[0].max(1), size[1].max(1)];
        let deadline = Instant::now() + timeout;
        loop {
            let snap = self.snapshot();
            let mut state = snap.state.clone();
            if let Some(c) = camera {
                state.camera = merge_camera(&state.camera, c);
            }
            if let Some(f) = frame {
                state.time.frame = f;
                state.time.time_s =
                    self.scene.frame_times_s.get(f as usize).copied().unwrap_or(0.0);
            }
            let f = state.time.frame;
            let mut core = lock(&self.core);
            let p = plan(&self.scene, &state, size);
            let keys = p.keys(f);
            core.pinned = keys.clone();
            self.request(&mut core);
            if keys.iter().all(|k| core.cache.contains_key(k)) {
                let target = RenderTarget::new(gpu, size);
                let (_, _, record) = self.draw(&mut core, &state, &p, f, &target);
                core.pinned.clear();
                core.last_record = Some(record);
                drop(core);
                if let Some(flags) = overlays.filter(|o| {
                    o.colour_bar || o.compass || o.time || o.labels || state.layers.any_context()
                }) {
                    let status = self.status();
                    let mut ov = lock(&self.overlay);
                    ov.get_or_insert_with(|| overlay_pass::OverlayPass::new(gpu)).paint(
                        gpu,
                        &target,
                        &self.scene,
                        &self.luts,
                        &state,
                        &status,
                        flags,
                        &self.overlay_extras,
                    );
                }
                let rgba = target.read_rgba(gpu);
                let meta = ScreenshotMeta {
                    revision: snap.revision,
                    frame: f,
                    levels: p.planes.iter().map(|pl| (pl.render_id, pl.level)).collect(),
                    adapter: gpu.info.adapter.clone(),
                };
                return Ok((rgba, meta));
            }
            drop(core);
            let now = Instant::now();
            if now >= deadline {
                lock(&self.core).pinned.clear();
                let mut e = ApiError::new(
                    ErrorCode::Timeout,
                    format!("screenshot data not resident after {timeout:?}"),
                );
                e.detail = serde_json::to_value(&*self.status()).ok();
                return Err(e);
            }
            self.pool.wait_progress((deadline - now).min(Duration::from_millis(50)));
        }
    }
}

/// WP-L2: the level (i, j) of a cropped texture's first texel (`[0, 0]` uncropped).
fn crop_offset(source: Source) -> [u32; 2] {
    match source {
        Source::Surface { crop: Some(c) } => [c[0][0], c[1][0]],
        Source::Plane { axis, crop: Some(c), .. } => {
            std::array::from_fn(|a| if a == axis.index() { 0 } else { c[a][0] })
        }
        _ => [0; 2],
    }
}

fn placeholder_companding() -> svs_store::Companding {
    svs_store::Companding::standard(1.0, 1.0).expect("valid companding")
}

fn overlay_flags(o: &svs_session::Overlays) -> OverlayFlags {
    OverlayFlags { colour_bar: o.colour_bar, compass: o.compass, time: o.time, labels: o.labels }
}

fn spawn_blocking<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> BoxFuture<'static, T> {
    let (tx, rx) = oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    Box::pin(async move { rx.await.expect("worker thread finished") })
}

impl Engine {
    /// Opens a session over `store`, rendering on `gpu` (`None`: headless without an
    /// adapter; screenshots are then `503 unavailable`). Starts the decode workers and,
    /// with [`EngineOptions::auto_tick`], the driver thread.
    pub fn start(
        store: Arc<dyn SceneStore>,
        gpu: Option<GpuContext>,
        options: EngineOptions,
    ) -> Result<Arc<Engine>, EngineError> {
        let t_start = Instant::now();
        let scene = scene_info(&*store);
        let scene_ms = t_start.elapsed().as_secs_f64() * 1e3;
        let chunks = crop::Chunks::of(&*store, &scene);
        if scene.levels.is_empty() {
            return Err(svs_store::StoreError::Invalid("the store has no levels".into()).into());
        }
        let mut state = ViewState::initial(&scene);
        if let Some(view) = &options.initial_view {
            let batch = CommandBatch {
                commands: vec![Command::LoadView { view: Box::new(view.clone()), strict: false }],
                if_revision: None,
            };
            state = svs_session::reduce(&scene, &state, &batch)
                .map_err(|e| EngineError::View(e.message))?
                .0;
        }
        let snap = Arc::new(Snapshot { revision: 0, state, last_origin: Origin::Gui });
        let luts = store.meta().luts.clone();
        let overlay_extras =
            svs_render::overlay::OverlayExtras::of(&scene, &store.meta().time_aggregate);
        let t_renderer = Instant::now();
        let renderer = gpu.as_ref().map(|g| {
            let statics =
                StaticScene { luts: luts.clone(), rupture: store.rupture().cloned().map(Arc::new) };
            Renderer::new(g, &scene, &statics)
        });
        let renderer_ms = t_renderer.elapsed().as_secs_f64() * 1e3;
        let status = Arc::new(Status {
            gpu: gpu.as_ref().map(|g| g.info.clone()).unwrap_or_default(),
            memory: MemoryStatus {
                ram_budget: options.budgets.ram_bytes,
                vram_budget: options.budgets.vram_bytes,
                ..Default::default()
            },
            ..Status::default()
        });
        let (snap_tx, _) = watch::channel(snap.clone());
        let (status_tx, _) = watch::channel(status.clone());
        let (events_tx, _) = broadcast::channel(EVENT_RING);
        let inner = Arc::new(Inner {
            pool: Pool::new(store.clone(), options.budgets.decode_threads),
            store,
            core: Mutex::new(Core {
                cache: HashMap::new(),
                failed: HashSet::new(),
                gpu_tex: HashMap::new(),
                target: None,
                viewport: options.viewport,
                tick_wanted: Vec::new(),
                pinned: Vec::new(),
                presented: None,
                last_advance: None,
                advances: VecDeque::new(),
                seen: None,
                last_interaction: None,
                seconds_per_value: DEFAULT_SECONDS_PER_VALUE,
                stats: FrameStats::default(),
                ready_revision: None,
                data_limited: false,
                discarded: 0,
                last_record: None,
                plan: None,
                crops: HashMap::new(),
            }),
            chunks,
            scene,
            gpu,
            renderer,
            luts,
            overlay_extras,
            session: Mutex::new(snap),
            snap_tx,
            status: Mutex::new(status),
            status_cv: Condvar::new(),
            status_tx,
            events_tx,
            ring: Mutex::new(VecDeque::new()),
            last_advance_event: Mutex::new(None),
            last_status_event: Mutex::new(None),
            overlay: Mutex::new(None),
            moment: Mutex::new(BTreeMap::new()),
            gui_view_rect: Mutex::new(None),
            shutdown: AtomicBool::new(false),
            ever_ready: AtomicBool::new(false),
            driver: Mutex::new(None),
            start_timings: Mutex::new(StartTimings::default()),
            options,
        });
        if let Some(period) = inner.options.auto_tick {
            let weak: Weak<Inner> = Arc::downgrade(&inner);
            let h = std::thread::Builder::new()
                .name("svs-render".into())
                .spawn(move || {
                    loop {
                        std::thread::sleep(period);
                        let Some(inner) = weak.upgrade() else { return };
                        if inner.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        inner.tick(Instant::now());
                    }
                })
                .expect("spawn driver thread");
            *lock(&inner.driver) = Some(h);
        }
        *lock(&inner.start_timings) = StartTimings {
            scene_ms,
            renderer_ms,
            renderer: inner.renderer.as_ref().map(|r| r.build_timings).unwrap_or_default(),
            total_ms: t_start.elapsed().as_secs_f64() * 1e3,
        };
        Ok(Arc::new(Engine { inner }))
    }

    /// WP-L2: where [`Engine::start`] spent its time.
    pub fn start_timings(&self) -> StartTimings {
        *lock(&self.inner.start_timings)
    }

    /// The store.
    pub fn store(&self) -> &Arc<dyn SceneStore> {
        &self.inner.store
    }

    /// The GPU context, if any.
    pub fn gpu(&self) -> Option<&GpuContext> {
        self.inner.gpu.as_ref()
    }

    /// The renderer (with a GPU).
    pub fn renderer(&self) -> Option<&Renderer> {
        self.inner.renderer.as_ref()
    }

    /// Snapshots, published after each accepted batch.
    pub fn subscribe_snapshots(&self) -> watch::Receiver<Arc<Snapshot>> {
        self.inner.snap_tx.subscribe()
    }

    /// Status updates.
    pub fn subscribe_status(&self) -> watch::Receiver<Arc<Status>> {
        self.inner.status_tx.subscribe()
    }

    /// Live events (§12.4; `Advance` coalesced to ≤ 10/s, status to ≤ 4/s).
    pub fn subscribe_events(&self) -> broadcast::Receiver<Event> {
        self.inner.events_tx.subscribe()
    }

    /// Events of the last-1024 ring after `revision` (`GET /events?since=`).
    pub fn events_since(&self, revision: u64) -> Vec<Event> {
        lock(&self.inner.ring)
            .iter()
            .filter(|(r, _)| *r > revision)
            .map(|(_, e)| e.clone())
            .collect()
    }

    /// One frame of the render thread: absorbs finished decodes, plans the current
    /// snapshot at the viewport (§27.3–§27.8), re-queues requests (stale ones dropped),
    /// advances playback through `Advance` commands when the next frame is resident and
    /// its period has elapsed, and — when the current frame is resident, or its coarsest
    /// volume is and the time has not changed — uploads and renders it offscreen. Never
    /// calls the store or waits for a decode. Returns the presented frame's statistics.
    pub fn tick(&self, now: Instant) -> Option<FrameStats> {
        self.inner.tick(now)
    }

    /// Sets the viewport [`Self::tick`] selects levels for and renders at.
    pub fn set_viewport(&self, size: [u32; 2]) {
        lock(&self.inner.core).viewport = [size[0].max(1), size[1].max(1)];
    }

    /// The last frame [`Self::tick`] rendered, read back as RGBA8 (blocks on the device).
    pub fn read_frame_rgba(&self) -> Option<(Vec<u8>, [u32; 2])> {
        let gpu = self.inner.gpu.as_ref()?;
        let core = lock(&self.inner.core);
        let t = core.target.as_ref()?;
        Some((t.read_rgba(gpu), t.size))
    }

    /// The colour texture [`Self::tick`] last rendered into (R6: `svs view` shows it as a
    /// native egui texture; `Rgba8Unorm` holding sRGB bytes is what egui-wgpu expects),
    /// its size, and the number of frames presented so far. The texture is replaced when
    /// the viewport changes.
    pub fn frame_texture(&self) -> Option<(wgpu::Texture, [u32; 2], u64)> {
        let core = lock(&self.inner.core);
        let t = core.target.as_ref()?;
        Some((t.color.clone(), t.size, core.stats.presented))
    }

    /// The store's LUTs (R6: the GUI paints the same overlays as screenshots).
    pub fn luts(&self) -> &Luts {
        &self.inner.luts
    }

    /// The overlay extras of the store (R6: the envelope badge).
    pub fn overlay_extras(&self) -> svs_render::overlay::OverlayExtras {
        self.inner.overlay_extras
    }

    /// The plan [`Self::tick`] used last.
    pub fn current_plan(&self) -> Option<Plan> {
        lock(&self.inner.core).plan.clone()
    }

    /// Keys held decoded in RAM (current frame, decode-ahead ring, pending screenshot).
    pub fn resident_keys(&self) -> Vec<DataKey> {
        lock(&self.inner.core).cache.keys().copied().collect()
    }

    /// Bytes held decoded in RAM.
    pub fn resident_bytes(&self) -> u64 {
        lock(&self.inner.core).cache.values().map(|d| d.bytes).sum()
    }

    /// Worker pool counters; `discarded` results (finished after they became stale) as the
    /// second value.
    pub fn pool_counters(&self) -> (PoolCounters, u64) {
        (self.inner.pool.counters(), lock(&self.inner.core).discarded)
    }

    /// Resolves when `ready_revision ≥ revision`; `409 playing` while playing unless
    /// `allow_playing`; `504 timeout` (detail: status) after `timeout`.
    pub fn wait_ready(
        &self,
        revision: u64,
        timeout: Duration,
        allow_playing: bool,
    ) -> BoxFuture<'static, Result<Arc<Status>, ApiError>> {
        let inner = self.inner.clone();
        spawn_blocking(move || inner.wait_ready_blocking(revision, timeout, allow_playing))
    }

    /// [`Self::wait_ready`], blocking.
    pub fn wait_ready_blocking(
        &self,
        revision: u64,
        timeout: Duration,
        allow_playing: bool,
    ) -> Result<Arc<Status>, ApiError> {
        self.inner.wait_ready_blocking(revision, timeout, allow_playing)
    }

    /// Renders the current revision at `width`×`height` with all overlays, once its planes
    /// are resident at the levels selected for that size (waits up to `timeout`; decodes
    /// happen on the workers). RGBA8 rows, top first.
    pub fn screenshot_rgba(
        &self,
        width: u32,
        height: u32,
        timeout: Duration,
    ) -> Result<Vec<u8>, ApiError> {
        let all = OverlayFlags { colour_bar: true, compass: true, time: true, labels: true };
        self.inner.screenshot([width, height], None, None, Some(all), timeout).map(|(v, _)| v)
    }

    /// [`Self::screenshot_rgba`] with chosen overlays (`None`: the scene only) and the
    /// metadata.
    pub fn screenshot_rgba_with(
        &self,
        width: u32,
        height: u32,
        overlays: Option<OverlayFlags>,
        timeout: Duration,
    ) -> Result<(Vec<u8>, ScreenshotMeta), ApiError> {
        self.inner.screenshot([width, height], None, None, overlays, timeout)
    }

    /// What the last screenshot drew (state, clips, textures), for redrawing it directly.
    pub fn last_screenshot_draw(&self) -> Option<DrawRecord> {
        lock(&self.inner.core).last_record.clone()
    }

    /// Renders a screenshot on a worker thread (§13.5); overrides never touch the session.
    /// R5: `wait: none` waits like `ready` (planes are always drawn at their level),
    /// `background`, `msaa` and `resolution` are not yet honoured.
    pub fn screenshot(
        &self,
        req: ScreenshotRequest,
    ) -> BoxFuture<'static, Result<Screenshot, ApiError>> {
        let inner = self.inner.clone();
        spawn_blocking(move || {
            let frame = req.time_s.map(|t| {
                let ts = &inner.scene.frame_times_s;
                (0..ts.len())
                    .min_by(|&a, &b| (ts[a] - t).abs().total_cmp(&(ts[b] - t).abs()))
                    .unwrap_or(0) as u32
            });
            let (rgba, meta) = inner.screenshot(
                [req.width, req.height],
                req.camera.as_ref(),
                frame,
                Some(overlay_flags(&req.overlays)),
                Duration::from_millis(req.timeout_ms),
            )?;
            let img = image::RgbaImage::from_raw(req.width.max(1), req.height.max(1), rgba)
                .ok_or_else(|| ApiError::new(ErrorCode::Invalid, "screenshot size"))?;
            let mut png = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
                .map_err(|e| ApiError::new(ErrorCode::Unavailable, e.to_string()))?;
            Ok(Screenshot { png, meta })
        })
    }

    /// A slice's plane image (§13.6). R5: not implemented here (WP-R7b, needs
    /// `svs_store::plane_image`); `503 unavailable`.
    pub fn slice_image(
        &self,
        slice_id: u32,
        query: SliceImageQuery,
    ) -> BoxFuture<'static, Result<SliceImage, ApiError>> {
        let _ = query;
        Box::pin(async move {
            Err(ApiError::new(
                ErrorCode::Unavailable,
                format!("slice {slice_id}: slice images are WP-R7b"),
            ))
        })
    }

    /// The GUI reports its 3D view rectangle (window physical px), for `Status.gui_view_rect`.
    pub fn set_gui_view_rect(&self, rect: Option<[f32; 4]>) {
        *lock(&self.inner.gui_view_rect) = rect;
    }

    /// Stops the driver thread and the decode workers.
    pub fn shutdown(&self) {
        self.inner.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = lock(&self.inner.driver).take()
            && h.thread().id() != std::thread::current().id()
        {
            let _ = h.join();
        }
        self.inner.pool.shutdown();
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Relaxed);
    }
}

impl SessionHandle for Engine {
    fn submit(&self, origin: Origin, batch: CommandBatch) -> Result<Applied, CommandError> {
        self.inner.submit(origin, batch)
    }
    fn snapshot(&self) -> Arc<Snapshot> {
        self.inner.snapshot()
    }
    fn status(&self) -> Arc<Status> {
        self.inner.status()
    }
    fn scene(&self) -> &SceneInfo {
        &self.inner.scene
    }
    fn moment_rate(&self, curve: MomentCurve) -> Option<Arc<MomentRate>> {
        let mut m = lock(&self.inner.moment);
        if let Some(r) = m.get(&curve) {
            return Some(r.clone());
        }
        let r = self.inner.store.rupture()?;
        let rate = r.moment_rate.get(&curve)?.clone();
        let m0_nm = match curve {
            MomentCurve::Generator => r.m0_generator_nm,
            _ => r.m0_sw4_nm,
        };
        let out = Arc::new(MomentRate {
            curve,
            time_s: r.moment_time_s.clone(),
            rate_nm_s: rate,
            m0_nm,
            units: "N m/s".into(),
        });
        m.insert(curve, out.clone());
        Some(out)
    }
}

/// The process's headless device with the default options (Vulkan unless
/// `WGPU_BACKEND`): [`GpuContext::shared_headless`], so engines started one after another
/// or side by side (tests) never destroy a device while another is in use.
pub fn headless_gpu() -> Result<GpuContext, GpuError> {
    GpuContext::shared_headless()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_frame_wraps_only_when_looping() {
        assert_eq!(next_frame(3, 1, 5, false), Some(4));
        assert_eq!(next_frame(4, 1, 5, false), None);
        assert_eq!(next_frame(4, 1, 5, true), Some(0));
        assert_eq!(next_frame(0, -1, 5, true), Some(4));
        assert_eq!(next_frame(0, -1, 5, false), None);
    }

    #[test]
    fn texbuf_bytes_follow_dtype() {
        let b = svs_store::TexBuf::F16(vec![half::f16::ZERO; 3]);
        assert_eq!(b.len(), 3);
    }
}
