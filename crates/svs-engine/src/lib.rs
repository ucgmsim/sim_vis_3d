//! The session host: one [`Engine`] per
//! process, a plain owned value. The caller owns the view state and playback and passes
//! them to [`Engine::tick`] once per frame: it turns them into store requests (block faces
//! and free slices at their levels), decodes them on a worker pool with decode-ahead,
//! uploads what is resident and renders offscreen. [`Engine::screenshot_rgba`] renders a
//! state with overlays, without ticking. The GUI owns the engine.
//!
//! Threads: the decode workers are the only callers of the store. The thread that calls
//! [`Engine::tick`] (the GUI thread in `svs view`) plans, uploads, renders and steps
//! playback; it never calls the store and never waits for a decode.
//!
//! Behaviour:
//! - Requests are keyed by data identity ([`DataKey`]: source, level, frame), so a face and
//!   a free slice on the same plane share one decode and one texture.
//! - A plane whose selected level is the coarsest is drawn from the coarsest volume (always
//!   resident) instead of requesting the same data again as a plane.
//! - Presentation: a frame is presented when every request of it is resident ("complete");
//!   `Stats::ready` holds only then. While the time does not change (camera moves,
//!   slice drags, cuts), an incomplete frame is presented as soon as its coarsest volume is
//!   resident, with missing planes sampled from that volume ( "something to show at
//!   once"); after a time change the last presented frame stays until the new one is
//!   complete. Playback advances only to complete frames, so it slows rather than
//!   skips.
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

pub use crop::Chunks;
pub use faces::{BlockBox, FRONT_EPS, Face, FacePlane, slice_hidden_by_block, visible_faces};
pub use lod::{
    clip_to_frustum, coarser, level_for_pixel, pixel_km_at_nearest, select_level,
    select_level_shown,
};
pub use plan::{
    CropMemory, DataKey, Owner, Piece, Plan, Plane, Source, Statics, Xy, plan, split_quad,
    tex_place, values_of,
};
/// The piece model (`plan`), under the name the GUI uses.
pub mod piece {
    pub use crate::plan::*;
}
pub use pool::{PoolCounters, fetch};
pub use svs_store::scene_info;

use pool::{Decoded, Done, Pool};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use svs_core::SceneInfo;
use svs_core::colour::Luts;
use svs_render::{FrameView, GpuContext, GpuError, GpuTex, RenderTarget, Renderer, StaticScene};
use svs_session::{Playback, ViewState};
use svs_store::SceneStore;

/// Default decode-ahead ring cap: 1 GiB.
pub const DEFAULT_RING_BYTES: u64 = 1 << 30;
/// Most frames decoded ahead while playing (the ring cap may allow fewer).
pub(crate) const MAX_AHEAD: usize = 64;
/// A change of camera, slices, cuts or layers within this long counts as dragging
/// ("while playing or dragging").
pub(crate) const INTERACTION_HOLD: Duration = Duration::from_millis(200);
/// The decode budget is this fraction of the playback period ('s 0.7).
pub(crate) const BUDGET_FRACTION: f64 = 0.7;
/// Decode cost assumed before the first measurement (s per value).
pub(crate) const DEFAULT_SECONDS_PER_VALUE: f64 = 10e-9;

/// Errors starting an engine.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// Store failure.
    #[error(transparent)]
    Store(#[from] svs_store::StoreError),
    /// GPU failure.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Thread budget (RAM and VRAM use is shown, not limited).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budgets {
    /// Decode threads; default cores − 1.
    pub decode_threads: usize,
}

impl Budgets {
    /// The defaults for this machine.
    pub fn detect() -> Self {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        Budgets { decode_threads: cores.saturating_sub(1).max(1) }
    }
}

/// How to start an engine.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// Budgets.
    pub budgets: Budgets,
    /// Decode-ahead ring cap (bytes of decoded data held for future frames and the
    /// current one).
    pub ring_bytes: u64,
}

impl Default for EngineOptions {
    /// Detected budgets, 1 GiB ring.
    fn default() -> Self {
        EngineOptions { budgets: Budgets::detect(), ring_bytes: DEFAULT_RING_BYTES }
    }
}

/// [`Engine::start`] phases (ms).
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

/// Exactly what a draw was given, so a test can redraw it with svs-render
/// (`plan.resolve` over `textures`, then `Renderer::draw`).
#[derive(Debug, Clone)]
pub struct DrawRecord {
    /// The state drawn (camera overrides applied).
    pub state: ViewState,
    /// Target size (px).
    pub size: [u32; 2],
    /// The plan drawn, at the frame drawn.
    pub plan: Plan,
    /// The textures resident for it.
    pub textures: HashMap<DataKey, GpuTex>,
}

impl DrawRecord {
    /// The draw list as drawn: resolved against `textures`.
    pub fn draw_list(&self, scene: &SceneInfo) -> svs_render::DrawList<DataKey> {
        self.plan.resolve(scene, &|k| self.textures.contains_key(k))
    }

    /// The frame inputs as drawn.
    pub fn view(&self) -> FrameView<'_> {
        FrameView { state: &self.state, size: self.size, block: self.plan.block }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Presented {
    state: ViewState,
    frame: u32,
    resident: usize,
    complete: bool,
    viewport: [u32; 2],
}

struct Core {
    cache: HashMap<DataKey, Decoded>,
    failed: HashSet<DataKey>,
    gpu_tex: HashMap<DataKey, GpuTex>,
    target: Option<RenderTarget>,
    /// The viewport of the last tick.
    viewport: [u32; 2],
    tick_wanted: Vec<DataKey>,
    pinned: Vec<DataKey>,
    presented: Option<Presented>,
    last_advance: Option<Instant>,
    /// The state the previous tick saw (interaction detection).
    seen: Option<ViewState>,
    last_interaction: Option<Instant>,
    seconds_per_value: f64,
    stats: FrameStats,
    data_limited: bool,
    /// The current state is presented complete, and not playing (set by each tick).
    ready: bool,
    /// A key of the current frame is neither resident nor failed (set by each tick).
    waiting: bool,
    discarded: u64,
    last_record: Option<DrawRecord>,
    plan: Option<Plan>,
    /// The crop each request last read (hysteresis) over the store's chunk extents.
    crops: CropMemory,
    overlay: Option<overlay_pass::OverlayPass>,
}

/// What does not change after [`Engine::start`].
struct Inner {
    store: Arc<dyn SceneStore>,
    scene: Arc<SceneInfo>,
    gpu: Option<GpuContext>,
    renderer: Option<Renderer>,
    luts: Luts,
    overlay_extras: svs_render::overlay::OverlayExtras,
    options: EngineOptions,
    pool: Pool,
}

/// The session host: a plain owned value; every method that changes it takes `&mut self`.
pub struct Engine {
    inner: Inner,
    core: Core,
    start_timings: StartTimings,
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

/// One playback step: the next frame in the play direction, wrapping when looping;
/// without looping playback stops at the end. An advance while paused does nothing.
fn advance(scene: &SceneInfo, s: &mut ViewState, p: &mut Playback) {
    if !p.playing || scene.nt() == 0 {
        return;
    }
    match next_frame(s.frame(scene), p.direction, scene.nt(), p.looping) {
        Some(f) => s.set_frame(scene, f),
        None => p.playing = false,
    }
}

impl Inner {
    fn frame_period(&self, state: &ViewState, pb: &Playback) -> f64 {
        let t = &self.scene.frame_times_s;
        let f = state.frame(&self.scene) as usize;
        let dt = match (t.get(f), t.get(f + 1)) {
            (Some(a), Some(b)) => b - a,
            _ if t.len() >= 2 => t[1] - t[0],
            _ => 0.1,
        };
        dt.abs().max(1e-6) / pb.speed.max(1e-6)
    }

    fn wanted_for(&self, p: &Plan, state: &ViewState, pb: &Playback) -> Vec<DataKey> {
        let playing = pb.playing;
        let f = state.frame(&self.scene);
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
                let Some(n) = next_frame(frame, pb.direction, nt, pb.looping) else {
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
                }
            }
        }
    }

    fn over_budget(&self, core: &Core, p: &Plan, state: &ViewState, pb: &Playback) -> bool {
        let playing = pb.playing;
        let keys = p.keys(state.frame(&self.scene));
        let values: u64 = keys
            .iter()
            .filter(|k| playing || !core.cache.contains_key(k))
            .map(|k| values_of(&self.scene, k))
            .sum();
        let threads = self.options.budgets.decode_threads.max(1) as f64;
        values as f64 * core.seconds_per_value / threads
            > BUDGET_FRACTION * self.frame_period(state, pb)
    }

    fn upload(&self, gpu: &GpuContext, key: &DataKey, dec: &Decoded) -> Option<GpuTex> {
        let t = &*dec.frame;
        let r = match tex_place(key) {
            Some(place) => GpuTex::wave(gpu, place, t),
            None => GpuTex::field(gpu, key.level, t),
        };
        r.map_err(|e| log::warn!("upload failed for {key:?}: {e}")).ok()
    }

    /// Uploads what `p` (planned at the frame drawn) needs and draws it into `target`.
    /// Returns (upload ms, render ms, record).
    fn draw(
        &self,
        core: &mut Core,
        state: &ViewState,
        p: &Plan,
        target: &RenderTarget,
    ) -> (f64, f64, DrawRecord) {
        let gpu = self.gpu.as_ref().expect("draw needs a GPU");
        let renderer = self.renderer.as_ref().expect("renderer with GPU");
        let keys = p.keys(p.frame);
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
        let textures: HashMap<DataKey, GpuTex> =
            (keys.iter()).filter_map(|k| core.gpu_tex.get(k).map(|t| (*k, t.clone()))).collect();
        let list = p.resolve(&self.scene, &|k| textures.contains_key(k));
        let t1 = Instant::now();
        let view = FrameView { state, size: target.size, block: p.block };
        renderer.draw(gpu, target, &view, &list, &textures);
        // Wait for the frame on the device. Without a poll nothing in the headless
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
        let record =
            DrawRecord { state: state.clone(), size: target.size, plan: p.clone(), textures };
        (upload_ms, render_ms, record)
    }

    fn tick(
        &self,
        core: &mut Core,
        state: &mut ViewState,
        pb: &mut Playback,
        viewport: [u32; 2],
        now: Instant,
    ) -> Option<FrameStats> {
        core.viewport = [viewport[0].max(1), viewport[1].max(1)];
        // A change of camera, slices, cuts or layers since the previous tick is an
        // interaction (time and playback changes are not).
        if let Some(prev) = &core.seen
            && (prev.camera != state.camera
                || prev.slices != state.slices
                || prev.cuts != state.cuts
                || prev.layers != state.layers)
        {
            core.last_interaction = Some(now);
        }
        core.seen = Some(state.clone());
        let interacting =
            core.last_interaction.is_some_and(|t| now.duration_since(t) < INTERACTION_HOLD);
        let playing = pb.playing;
        // Each request reads only the chunks its view needs (before the budget test,
        // which then counts the cropped values).
        let mut p = plan(&self.scene, state, core.viewport, Some(&mut core.crops));
        if (playing || interacting) && self.over_budget(core, &p, state, pb) {
            p = p.coarsened(&self.scene, Some(&mut core.crops));
        }
        core.tick_wanted = self.wanted_for(&p, state, pb);
        self.request(core);

        if playing {
            let period = self.frame_period(state, pb);
            let due =
                core.last_advance.is_none_or(|t| now.duration_since(t).as_secs_f64() >= period);
            if due {
                let next =
                    next_frame(state.frame(&self.scene), pb.direction, self.scene.nt(), pb.looping);
                let ready =
                    next.is_none_or(|n| p.keys(n).iter().all(|k| core.cache.contains_key(k)));
                if ready {
                    advance(&self.scene, state, pb);
                    core.last_advance = Some(match core.last_advance {
                        Some(t) if now.duration_since(t).as_secs_f64() < 2.0 * period => {
                            t + Duration::from_secs_f64(period)
                        }
                        _ => now,
                    });
                    core.data_limited = false;
                    core.tick_wanted = self.wanted_for(&p, state, pb);
                    self.request(core);
                } else {
                    core.data_limited = true;
                }
            }
        } else {
            core.last_advance = None;
            core.data_limited = false;
        }
        let stats = self.present(core, state, pb.playing, &p);
        let frame = state.frame(&self.scene);
        core.waiting =
            p.keys(frame).iter().any(|k| !core.cache.contains_key(k) && !core.failed.contains(k));
        core.plan = Some(p);
        core.ready =
            !pb.playing && core.presented.as_ref().is_some_and(|q| q.complete && q.state == *state);
        stats
    }

    fn present(
        &self,
        core: &mut Core,
        state: &ViewState,
        playing: bool,
        p: &Plan,
    ) -> Option<FrameStats> {
        let frame = state.frame(&self.scene);
        let keys = p.keys(frame);
        let resident = keys.iter().filter(|k| core.cache.contains_key(k)).count();
        let complete = resident == keys.len();
        let same_frame = core.presented.as_ref().is_none_or(|q| q.frame == frame);
        // Coarse first: on open, a scrub or a camera jump, present as soon as the
        // coarsest volumes (grid 0 and the shown lower grids) of the frame are resident, and
        // again as finer planes arrive. While playing, a new frame is shown only complete
        // (the advance waits for it), as before.
        let coarse_ready = keys[..p.volumes.len()].iter().all(|k| core.cache.contains_key(k));
        if !(complete || (coarse_ready && (same_frame || !playing))) {
            return None;
        }
        let sig =
            Presented { state: state.clone(), frame, resident, complete, viewport: core.viewport };
        if core.presented.as_ref() == Some(&sig) {
            return None;
        }
        let (mut upload_ms, mut render_ms) = (0.0, 0.0);
        if let Some(gpu) = &self.gpu {
            let size = core.viewport;
            let target = match core.target.take() {
                Some(t) if t.size == size => t,
                _ => RenderTarget::new(gpu, size),
            };
            // Playback may have advanced since `p` was planned.
            let (u, r, _) = if p.frame == frame {
                self.draw(core, state, p, &target)
            } else {
                self.draw(core, state, &p.at_frame(frame), &target)
            };
            (upload_ms, render_ms) = (u, r);
            core.target = Some(target);
        }
        let mut stats = FrameStats {
            presented: core.stats.presented + 1,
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
            level: p.volumes[0].level,
            shown: Some(p.volumes[0].level),
        });
        for pc in &p.pieces {
            // A piece whose texture is not yet resident is drawn from its grid's coarsest
            // volume.
            let shown = match pc.request {
                Some(k) if !core.cache.contains_key(&DataKey { frame, ..k }) => {
                    Some(pc.fallback.level)
                }
                _ => Some(pc.level),
            };
            stats.levels.push(PlaneLevel { plane: pc.label(), level: pc.level, shown });
        }
        log::debug!(
            "frame {frame} complete {complete}: {} values, {} bytes, decode {:.2} ms, upload {:.2} ms, render {:.2} ms, levels {:?}",
            stats.values_decoded,
            stats.bytes_requested,
            stats.decode_ms,
            stats.upload_ms,
            stats.render_ms,
            stats.levels.iter().map(|l| (l.plane.as_str(), l.level)).collect::<Vec<_>>()
        );
        core.presented = Some(sig);
        core.stats = stats.clone();
        Some(stats)
    }

    fn screenshot(
        &self,
        core: &mut Core,
        state: &ViewState,
        size: [u32; 2],
        overlays: bool,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Err("no GPU adapter (headless)".into());
        };
        let size = [size[0].max(1), size[1].max(1)];
        let deadline = Instant::now() + timeout;
        let f = state.frame(&self.scene);
        let p = plan(&self.scene, state, size, None);
        let keys = p.keys(f);
        loop {
            core.pinned = keys.clone();
            self.request(core);
            if keys.iter().all(|k| core.cache.contains_key(k)) {
                let target = RenderTarget::new(gpu, size);
                let (_, _, record) = self.draw(core, state, &p, &target);
                core.pinned.clear();
                core.last_record = Some(record);
                let l = &state.layers;
                if overlays
                    && (l.colour_bar || l.compass || l.time_label || l.labels || l.any_context())
                {
                    core.overlay.get_or_insert_with(|| overlay_pass::OverlayPass::new(gpu)).paint(
                        gpu,
                        &target,
                        &self.scene,
                        &self.luts,
                        state,
                        &self.overlay_extras,
                    );
                }
                return Ok(target.read_rgba(gpu));
            }
            let now = Instant::now();
            if now >= deadline {
                core.pinned.clear();
                return Err(format!("screenshot data not resident after {timeout:?}"));
            }
            self.pool.wait_progress((deadline - now).min(Duration::from_millis(50)));
        }
    }
}

impl Engine {
    /// Opens a session over `store`, rendering on `gpu` (`None`: headless without an
    /// adapter; screenshots then fail). Starts the decode workers.
    pub fn start(
        store: Arc<dyn SceneStore>,
        gpu: Option<GpuContext>,
        options: EngineOptions,
    ) -> Result<Engine, EngineError> {
        let t_start = Instant::now();
        let scene = scene_info(&*store);
        let scene_ms = t_start.elapsed().as_secs_f64() * 1e3;
        let chunks = crop::Chunks::of(&*store, &scene);
        if scene.levels.is_empty() {
            return Err(svs_store::StoreError::Invalid("the store has no levels".into()).into());
        }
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
        let core = Core {
            cache: HashMap::new(),
            failed: HashSet::new(),
            gpu_tex: HashMap::new(),
            target: None,
            viewport: [1, 1],
            tick_wanted: Vec::new(),
            pinned: Vec::new(),
            presented: None,
            last_advance: None,
            seen: None,
            last_interaction: None,
            seconds_per_value: DEFAULT_SECONDS_PER_VALUE,
            stats: FrameStats::default(),
            data_limited: false,
            ready: false,
            waiting: false,
            discarded: 0,
            last_record: None,
            plan: None,
            crops: CropMemory::new(chunks),
            overlay: None,
        };
        let start_timings = StartTimings {
            scene_ms,
            renderer_ms,
            renderer: renderer.as_ref().map(|r| r.build_timings).unwrap_or_default(),
            total_ms: 0.0,
        };
        let inner = Inner {
            pool: Pool::new(store.clone(), options.budgets.decode_threads),
            store,
            scene: Arc::new(scene),
            gpu,
            renderer,
            luts,
            overlay_extras,
            options,
        };
        let total_ms = t_start.elapsed().as_secs_f64() * 1e3;
        Ok(Engine { inner, core, start_timings: StartTimings { total_ms, ..start_timings } })
    }

    /// Where [`Engine::start`] spent its time.
    pub fn start_timings(&self) -> StartTimings {
        self.start_timings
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

    /// One frame: absorbs finished decodes, plans `state` at `viewport` (physical px),
    /// re-queues requests (stale ones dropped), steps playback (`state`'s frame, or
    /// `playback.playing` at the end) one frame when the next frame is resident and its
    /// period has elapsed since the last step, and — when the current frame is resident,
    /// or its coarsest volume is and the time has not changed — uploads and renders it
    /// offscreen. Never calls the store or waits for a decode. Returns the presented
    /// frame's statistics.
    pub fn tick(
        &mut self,
        state: &mut ViewState,
        playback: &mut Playback,
        viewport: [u32; 2],
        now: Instant,
    ) -> Option<FrameStats> {
        self.inner.tick(&mut self.core, state, playback, viewport, now)
    }

    /// Whether the caller should tick again soon although nothing changes: while
    /// `playback` plays, while decodes are pending or a key of the current frame is not yet
    /// resident, and for [`INTERACTION_HOLD`] after an interaction (the plan then returns
    /// to the finer levels). Otherwise ticking again would present nothing new.
    pub fn wants_tick(&self, playback: &Playback, now: Instant) -> bool {
        let c = &self.core;
        playback.playing
            || c.waiting
            || self.inner.pool.pending() > 0
            || c.last_interaction.is_some_and(|t| now.duration_since(t) <= INTERACTION_HOLD)
    }

    /// The last frame [`Self::tick`] rendered, read back as RGBA8 (blocks on the device).
    pub fn read_frame_rgba(&self) -> Option<(Vec<u8>, [u32; 2])> {
        let gpu = self.inner.gpu.as_ref()?;
        let t = self.core.target.as_ref()?;
        Some((t.read_rgba(gpu), t.size))
    }

    /// The colour texture [`Self::tick`] last rendered into (`svs view` shows it as a
    /// native egui texture; `Rgba8Unorm` holding sRGB bytes is what egui-wgpu expects),
    /// its size, and the number of frames presented so far. The texture is replaced when
    /// the viewport changes.
    pub fn frame_texture(&self) -> Option<(wgpu::Texture, [u32; 2], u64)> {
        let t = self.core.target.as_ref()?;
        Some((t.color.clone(), t.size, self.core.stats.presented))
    }

    /// The store's LUTs (the GUI paints the same overlays as screenshots).
    pub fn luts(&self) -> &Luts {
        &self.inner.luts
    }

    /// The plan [`Self::tick`] used last.
    pub fn current_plan(&self) -> Option<&Plan> {
        self.core.plan.as_ref()
    }

    /// Keys held decoded in RAM (current frame, decode-ahead ring, pending screenshot).
    pub fn resident_keys(&self) -> Vec<DataKey> {
        self.core.cache.keys().copied().collect()
    }

    /// Bytes held decoded in RAM.
    pub fn resident_bytes(&self) -> u64 {
        self.core.cache.values().map(|d| d.bytes).sum()
    }

    /// Worker pool counters; `discarded` results (finished after they became stale) as the
    /// second value.
    pub fn pool_counters(&self) -> (PoolCounters, u64) {
        (self.inner.pool.counters(), self.core.discarded)
    }

    /// Renders `state` at `width`×`height` with the overlays its layers turn on, once its
    /// planes are resident at the levels selected for that size (waits up to `timeout`;
    /// decodes happen on the workers). No tick: playback and the tick's plan are untouched.
    /// RGBA8 rows, top first.
    pub fn screenshot_rgba(
        &mut self,
        state: &ViewState,
        width: u32,
        height: u32,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        self.inner.screenshot(&mut self.core, state, [width, height], true, timeout)
    }

    /// [`Self::screenshot_rgba`], with overlays or the scene only.
    pub fn screenshot_rgba_with(
        &mut self,
        state: &ViewState,
        width: u32,
        height: u32,
        overlays: bool,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        self.inner.screenshot(&mut self.core, state, [width, height], overlays, timeout)
    }

    /// What the last screenshot drew (state, clips, textures), for redrawing it directly.
    pub fn last_screenshot_draw(&self) -> Option<&DrawRecord> {
        self.core.last_record.as_ref()
    }

    /// Stops and joins the decode workers (dropping the engine only signals them).
    pub fn shutdown(&self) {
        self.inner.pool.shutdown();
    }

    /// The last presented frame's statistics and what is held.
    pub fn stats(&self) -> Stats {
        let core = &self.core;
        Stats {
            frame: core.stats.clone(),
            ram_bytes: core.cache.values().map(|d| d.bytes).sum(),
            vram_bytes: core.gpu_tex.values().map(GpuTex::bytes).sum(),
            pending_decodes: self.inner.pool.pending() as u32,
            data_limited: core.data_limited,
            ready: core.ready,
        }
    }

    /// The open store, as the session sees it.
    pub fn scene(&self) -> &SceneInfo {
        &self.inner.scene
    }

    /// [`Self::scene`], shared (the GUI keeps it while it edits the state).
    pub fn shared_scene(&self) -> Arc<SceneInfo> {
        self.inner.scene.clone()
    }
}

/// What the last presented frame cost and what is held, for the GUI's status panel.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Stats {
    /// The last presented frame.
    pub frame: FrameStats,
    /// RAM in decoded caches (bytes).
    pub ram_bytes: u64,
    /// VRAM in our textures (bytes).
    pub vram_bytes: u64,
    /// Queued and running decode jobs.
    pub pending_decodes: u32,
    /// Playback is slower than asked because data lags.
    pub data_limited: bool,
    /// The current state is presented complete, and not playing (as of the last tick).
    pub ready: bool,
}

/// What the last presented frame cost. Decode figures are the work done for that frame's
/// planes, whenever it happened (decode-ahead included).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameStats {
    /// Frames presented since the session started.
    pub presented: u64,
    /// Frame (time index) presented.
    pub frame: u32,
    /// Whether every plane was at its selected level (else a coarser stand-in was drawn).
    pub complete: bool,
    /// Values the store decoded for this frame's planes.
    pub values_decoded: u64,
    /// Bytes the store returned for this frame's planes.
    pub bytes_requested: u64,
    /// Worker milliseconds spent in the store for this frame's planes.
    pub decode_ms: f64,
    /// Milliseconds uploading textures for this frame (render thread).
    pub upload_ms: f64,
    /// Milliseconds encoding and submitting the draw (render thread).
    pub render_ms: f64,
    /// Level per drawn plane.
    pub levels: Vec<PlaneLevel>,
}

/// The level a drawn plane was selected at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneLevel {
    /// `face:{i_lo,i_hi,j_lo,j_hi,top,bottom}`, `slice:{n}` or `volume`.
    pub plane: String,
    /// Selected level.
    pub level: u8,
    /// Level drawn (`None`: sampled from the coarsest volume).
    pub shown: Option<u8>,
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
    fn advance_steps_wraps_stops_and_ignores_a_pause() {
        let p = format!("{}/../../testdata/stores/fake_single.svs.h5", env!("CARGO_MANIFEST_DIR"));
        let store = svs_store::Hdf5Store::open(std::path::Path::new(&p)).expect("fixture");
        let sc = scene_info(&store);
        let last = (sc.nt() - 1) as u32;
        let step = |frame: u32, direction: i8, looping: bool, playing: bool| {
            let mut s = ViewState::initial(&sc);
            s.set_frame(&sc, frame);
            let mut pb = Playback { playing, direction, looping, ..Playback::default() };
            advance(&sc, &mut s, &mut pb);
            (s.frame(&sc), pb.playing)
        };
        assert_eq!(step(1, 1, false, true), (2, true));
        // Stop at the end without looping (the frame stays).
        assert_eq!(step(last, 1, false, true), (last, false));
        assert_eq!(step(0, -1, false, true), (0, false));
        // Wrap when looping, either way.
        assert_eq!(step(0, -1, true, true), (last, true));
        assert_eq!(step(last, 1, true, true), (0, true));
        // An advance after a pause does nothing.
        assert_eq!(step(2, 1, false, false), (2, false));
    }

    #[test]
    fn texbuf_bytes_follow_dtype() {
        let b = svs_store::TexBuf::F16(vec![half::f16::ZERO; 3]);
        assert_eq!(b.len(), 3);
    }
}
