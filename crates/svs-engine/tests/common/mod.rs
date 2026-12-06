//! Shared fixtures: the fixture stores, a counting (and optionally gated) store wrapper,
//! engine construction and polling helpers.

#![allow(dead_code)]

#[path = "../../../svs-render/tests/common/watchdog.rs"]
pub(crate) mod watchdog;

use std::cell::RefCell;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};
use svs_core::{Axis, RuptureData};
use svs_engine::{Budgets, DataKey, DrawRecord, Engine, EngineOptions, Plan, PoolCounters, Stats};
use svs_render::GpuContext;
use svs_session::{Playback, SceneInfo, ViewState};
use svs_store::{Crop, Hdf5Store, SceneStore, StaticField, StoreMeta, TexFrame};

/// `testdata/stores/fake_single.svs.h5` (one 40 x 36 x 20 grid at 200 m, 60 frames, a
/// level-0 slab of 16 layers), opened once per test binary.
pub(crate) fn single() -> Arc<Hdf5Store> {
    static S: OnceLock<Arc<Hdf5Store>> = OnceLock::new();
    S.get_or_init(|| open("fake_single")).clone()
}

/// `testdata/stores/fake_multigrid.svs.h5` (a curvilinear top grid over a hill with a
/// slab, above two Cartesian grids), opened once per test binary.
pub(crate) fn multigrid() -> Arc<Hdf5Store> {
    static S: OnceLock<Arc<Hdf5Store>> = OnceLock::new();
    S.get_or_init(|| open("fake_multigrid")).clone()
}

fn open(name: &str) -> Arc<Hdf5Store> {
    let p = format!("{}/../../testdata/stores/{name}.svs.h5", env!("CARGO_MANIFEST_DIR"));
    Arc::new(Hdf5Store::open(std::path::Path::new(&p)).unwrap_or_else(|e| panic!("{p}: {e}")))
}

/// One store call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Frame,
    Plane(Axis, usize),
    Surface,
    Static(StaticField),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Call {
    /// The grid read.
    pub grid: u8,
    pub kind: Kind,
    pub level: u8,
    pub frame: usize,
    pub thread: ThreadId,
    /// The crop of a cropped plane or surface read.
    pub crop: Option<Crop>,
}

/// Wraps a store, recording every data call and optionally blocking them until opened.
pub(crate) struct Counting {
    pub inner: Arc<Hdf5Store>,
    /// The inner store's meta, or a copy with a coarser `volume_finest_level`.
    meta: StoreMeta,
    pub calls: Mutex<Vec<Call>>,
    gate: Mutex<bool>,
    gate_cv: Condvar,
    /// Lateral chunk extents offered for crops (`None`: no crops).
    pub chunk: Mutex<Option<[usize; 2]>>,
    /// Plane and surface reads wait while set (volumes still answer).
    planes_gate: Mutex<bool>,
    planes_cv: Condvar,
}

impl Counting {
    pub(crate) fn new(inner: Arc<Hdf5Store>) -> Arc<Self> {
        let meta = inner.meta().clone();
        Self::with_meta(inner, meta)
    }

    fn with_meta(inner: Arc<Hdf5Store>, meta: StoreMeta) -> Arc<Self> {
        Arc::new(Counting {
            meta,
            inner,
            calls: Mutex::new(Vec::new()),
            gate: Mutex::new(true),
            gate_cv: Condvar::new(),
            chunk: Mutex::new(None),
            planes_gate: Mutex::new(true),
            planes_cv: Condvar::new(),
        })
    }

    /// `fake_single`.
    pub(crate) fn single() -> Arc<Self> {
        Self::new(single())
    }

    /// `fake_single` with no volume (nor peak, nor Vs) below level `n`, its slab
    /// included: such reads fail as `Absent`, as `Hdf5Store`'s do, and are recorded like
    /// the others.
    pub(crate) fn with_volume_finest_level(n: u8) -> Arc<Self> {
        let inner = single();
        let mut meta = inner.meta().clone();
        meta.volume_finest_level = n;
        meta.grids[0].volume_finest_level = n;
        meta.grids[0].level0_nk = 0;
        Self::with_meta(inner, meta)
    }

    /// Whether this fake hides grid `grid`'s `level` (only levels of grid 0 below a
    /// raised `volume_finest_level`, the slab included).
    fn hidden(&self, grid: u8, level: u8) -> bool {
        grid == 0 && level < self.meta.volume_finest_level && self.meta.grids[0].level0_nk == 0
    }

    fn absent(&self, grid: u8, level: u8) -> svs_store::Result<()> {
        if self.hidden(grid, level) {
            return Err(svs_store::StoreError::Absent(format!("volume level {level}")));
        }
        Ok(())
    }

    /// Opens or closes plane and surface reads only.
    pub(crate) fn set_planes_open(&self, open: bool) {
        *self.planes_gate.lock().unwrap() = open;
        self.planes_cv.notify_all();
    }

    /// Offer crops of `chunk` lateral extents.
    pub(crate) fn with_chunk(self: Arc<Self>, chunk: [usize; 2]) -> Arc<Self> {
        *self.chunk.lock().unwrap() = Some(chunk);
        self
    }

    pub(crate) fn set_open(&self, open: bool) {
        *self.gate.lock().unwrap() = open;
        self.gate_cv.notify_all();
    }

    /// `fake_multigrid`.
    pub(crate) fn multigrid() -> Arc<Self> {
        Self::new(multigrid())
    }

    fn record(&self, grid: u8, kind: Kind, level: u8, frame: usize, crop: Option<Crop>) {
        self.calls.lock().unwrap().push(Call {
            grid,
            kind,
            level,
            frame,
            thread: std::thread::current().id(),
            crop,
        });
        if matches!(kind, Kind::Plane(..) | Kind::Surface) {
            let g = self.planes_gate.lock().unwrap();
            let _g = self.planes_cv.wait_while(g, |open| !*open).unwrap();
        }
        let g = self.gate.lock().unwrap();
        let _g = self.gate_cv.wait_while(g, |open| !*open).unwrap();
    }

    pub(crate) fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    pub(crate) fn clear(&self) {
        self.calls.lock().unwrap().clear();
    }
}

impl SceneStore for Counting {
    fn meta(&self) -> &StoreMeta {
        &self.meta
    }
    fn read_surface(
        &self,
        frame: usize,
        level: u8,
        crop: Option<Crop>,
    ) -> svs_store::Result<TexFrame> {
        self.record(0, Kind::Surface, level, frame, crop);
        self.inner.read_surface(frame, level, crop)
    }
    fn rupture(&self) -> Option<&RuptureData> {
        self.inner.rupture()
    }
    fn topography(&self) -> Option<Arc<svs_core::Topography>> {
        self.inner.topography()
    }
    fn context(&self) -> Option<Arc<svs_core::Context>> {
        self.inner.context()
    }
    fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> svs_store::Result<TexFrame> {
        self.record(grid, Kind::Frame, level, frame, None);
        self.absent(grid, level)?;
        self.inner.read_grid_frame(grid, level, frame)
    }
    fn read_grid_plane(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
        crop: Option<Crop>,
    ) -> svs_store::Result<TexFrame> {
        self.record(grid, Kind::Plane(axis, index), level, frame, crop);
        self.absent(grid, level)?;
        self.inner.read_grid_plane(grid, axis, index, frame, level, crop)
    }
    fn read_grid_static(
        &self,
        grid: u8,
        what: StaticField,
        level: u8,
    ) -> svs_store::Result<TexFrame> {
        self.record(grid, Kind::Static(what), level, 0, None);
        self.absent(grid, level)?;
        self.inner.read_grid_static(grid, what, level)
    }
    fn lateral_chunk(&self, _grid: u8, _level: u8, _surface: bool) -> Option<[usize; 2]> {
        *self.chunk.lock().unwrap()
    }
}

/// Options for tests: `threads` workers, ticking at `viewport`.
#[derive(Debug, Clone)]
pub(crate) struct Opts {
    pub threads: usize,
    pub ring_bytes: u64,
    pub viewport: [u32; 2],
}

pub(crate) fn options(threads: usize, viewport: [u32; 2]) -> Opts {
    Opts { threads, ring_bytes: svs_engine::DEFAULT_RING_BYTES, viewport }
}

/// An engine with the state and playback its caller owns (as the GUI holds them), behind
/// `RefCell`s so the tests can share it by reference.
pub(crate) struct Session {
    pub engine: RefCell<Engine>,
    state: RefCell<(ViewState, Playback)>,
    scene: Arc<SceneInfo>,
    viewport: [u32; 2],
}

impl Session {
    pub(crate) fn tick(&self, now: Instant) {
        let (s, p) = &mut *self.state.borrow_mut();
        self.engine.borrow_mut().tick(s, p, self.viewport, now);
    }
    pub(crate) fn scene(&self) -> &SceneInfo {
        &self.scene
    }
    pub(crate) fn state(&self) -> ViewState {
        self.state.borrow().0.clone()
    }
    pub(crate) fn stats(&self) -> Stats {
        self.engine.borrow().stats()
    }
    pub(crate) fn current_plan(&self) -> Option<Plan> {
        self.engine.borrow().current_plan().cloned()
    }
    pub(crate) fn last_screenshot_draw(&self) -> Option<DrawRecord> {
        self.engine.borrow().last_screenshot_draw().cloned()
    }
    pub(crate) fn pool_counters(&self) -> (PoolCounters, u64) {
        self.engine.borrow().pool_counters()
    }
    pub(crate) fn read_frame_rgba(&self) -> Option<(Vec<u8>, [u32; 2])> {
        self.engine.borrow().read_frame_rgba()
    }
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.engine.borrow().resident_bytes()
    }
    pub(crate) fn resident_keys(&self) -> Vec<DataKey> {
        self.engine.borrow().resident_keys()
    }
    pub(crate) fn screenshot_rgba(&self, w: u32, h: u32, t: Duration) -> Result<Vec<u8>, String> {
        self.screenshot_rgba_with(w, h, true, t)
    }
    pub(crate) fn screenshot_rgba_with(
        &self,
        w: u32,
        h: u32,
        overlays: bool,
        t: Duration,
    ) -> Result<Vec<u8>, String> {
        let s = self.state();
        self.engine.borrow_mut().screenshot_rgba_with(&s, w, h, overlays, t)
    }
    pub(crate) fn shutdown(&self) {
        self.engine.borrow().shutdown();
    }
}

pub(crate) fn engine(store: Arc<Counting>, gpu: Option<GpuContext>, opts: Opts) -> Session {
    let options = EngineOptions {
        budgets: Budgets { decode_threads: opts.threads },
        ring_bytes: opts.ring_bytes,
    };
    let e = Engine::start(store, gpu, options).expect("engine starts");
    let scene = e.shared_scene();
    let state = ViewState::initial(&scene);
    Session {
        engine: RefCell::new(e),
        state: RefCell::new((state, Playback::default())),
        scene,
        viewport: opts.viewport,
    }
}

/// The device, checked against `SVS_EXPECT_ADAPTER` when set.
pub(crate) fn gpu() -> GpuContext {
    watchdog::start();
    GpuContext::for_tests()
}

pub(crate) fn edit<R>(e: &Session, f: impl FnOnce(&SceneInfo, &mut ViewState) -> R) -> R {
    edit_playback(e, |sc, s, _| f(sc, s))
}

/// [`edit`] with the playback too (then clamped, as the GUI does).
pub(crate) fn edit_playback<R>(
    e: &Session,
    f: impl FnOnce(&SceneInfo, &mut ViewState, &mut Playback) -> R,
) -> R {
    let (s, p) = &mut *e.state.borrow_mut();
    let r = f(&e.scene, s, p);
    s.clamp(&e.scene);
    p.clamp();
    r
}

/// Ticks (at real time) until `done` or 20 s.
pub(crate) fn tick_until(e: &Session, mut done: impl FnMut(&Session) -> bool) {
    let t0 = Instant::now();
    while !done(e) {
        assert!(t0.elapsed() < Duration::from_secs(20), "timed out; stats {:?}", e.stats());
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Ticks until the current state is presented complete (and not playing).
pub(crate) fn tick_until_ready(e: &Session) {
    // The status is published by a tick: tick once so it is not that of an earlier state.
    e.tick(Instant::now());
    tick_until(e, |e| e.stats().ready);
}
