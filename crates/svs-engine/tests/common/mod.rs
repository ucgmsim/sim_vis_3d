//! Shared fixtures: a counting (and optionally gated) store wrapper, engine construction
//! and polling helpers.

#![allow(dead_code)]

#[path = "../../../svs-render/tests/common/watchdog.rs"]
pub(crate) mod watchdog;

use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};
use svs_core::{Axis, RuptureData};
use svs_engine::{Budgets, Engine, EngineOptions};
use svs_render::GpuContext;
use svs_session::{Command, CommandBatch, Origin, SessionHandle};
use svs_store::{
    CostEstimate, Crop, SceneStore, StaticField, StoreMeta, SyntheticStore, TexFrame,
    synthetic::SyntheticParams,
};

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
    pub inner: SyntheticStore,
    /// The inner store's meta, or a copy with a coarser `volume_finest_level` (§31).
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
    pub(crate) fn new(inner: SyntheticStore) -> Arc<Self> {
        Arc::new(Counting {
            meta: inner.meta().clone(),
            inner,
            calls: Mutex::new(Vec::new()),
            gate: Mutex::new(true),
            gate_cv: Condvar::new(),
            chunk: Mutex::new(None),
            planes_gate: Mutex::new(true),
            planes_cv: Condvar::new(),
        })
    }

    pub(crate) fn analytic() -> Arc<Self> {
        Self::new(SyntheticStore::analytic())
    }

    /// A store with `nt` frames (the analytic grid).
    pub(crate) fn with_frames(nt: usize) -> Arc<Self> {
        Self::new(SyntheticStore::new(SyntheticParams { nt, ..Default::default() }))
    }

    /// The analytic store with no volume (nor peak, nor Vs) below level `n` (§31): such
    /// reads fail as `Absent`, as `Hdf5Store`'s do, and are recorded like the others.
    pub(crate) fn with_volume_finest_level(n: u8) -> Arc<Self> {
        let inner = SyntheticStore::analytic();
        let mut meta = inner.meta().clone();
        meta.volume_finest_level = n;
        meta.grids[0].volume_finest_level = n;
        meta.grids[0].level0_nk = 0;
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

    fn absent(&self, grid: u8, level: u8) -> svs_store::Result<()> {
        // Only grid 0's levels this fake hides (the inner store answers for its own).
        if grid == 0
            && level < self.meta.volume_finest_level
            && self.inner.meta().volume_finest_level < self.meta.volume_finest_level
        {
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

    fn record_crop(&self, grid: u8, kind: Kind, level: u8, frame: usize, crop: Option<Crop>) {
        self.calls.lock().unwrap().push(Call {
            grid,
            kind,
            level,
            frame,
            thread: std::thread::current().id(),
            crop,
        });
        {
            let g = self.planes_gate.lock().unwrap();
            let _g = self.planes_cv.wait_while(g, |open| !*open).unwrap();
        }
        let g = self.gate.lock().unwrap();
        let _g = self.gate_cv.wait_while(g, |open| !*open).unwrap();
    }

    pub(crate) fn set_open(&self, open: bool) {
        *self.gate.lock().unwrap() = open;
        self.gate_cv.notify_all();
    }

    /// The two-grid synthetic store with a slab (`SyntheticStore::stacked`).
    pub(crate) fn stacked() -> Arc<Self> {
        Self::new(SyntheticStore::stacked())
    }

    fn record_grid(&self, grid: u8, kind: Kind, level: u8, frame: usize) {
        self.calls.lock().unwrap().push(Call {
            grid,
            kind,
            level,
            frame,
            thread: std::thread::current().id(),
            crop: None,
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
    fn read_surface(&self, frame: usize, level: u8) -> svs_store::Result<TexFrame> {
        self.record_grid(0, Kind::Surface, level, frame);
        self.inner.read_surface(frame, level)
    }
    fn rupture(&self) -> Option<&RuptureData> {
        self.inner.rupture()
    }
    fn grid_level_shape(&self, grid: u8, level: u8) -> [usize; 3] {
        if grid == 0 && level < self.meta.volume_finest_level {
            [0; 3]
        } else {
            self.inner.grid_level_shape(grid, level)
        }
    }
    fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> svs_store::Result<TexFrame> {
        self.record_grid(grid, Kind::Frame, level, frame);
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
    ) -> svs_store::Result<TexFrame> {
        self.record_grid(grid, Kind::Plane(axis, index), level, frame);
        self.absent(grid, level)?;
        self.inner.read_grid_plane(grid, axis, index, frame, level)
    }
    fn read_grid_static(
        &self,
        grid: u8,
        what: StaticField,
        level: u8,
    ) -> svs_store::Result<TexFrame> {
        self.record_grid(grid, Kind::Static(what), level, 0);
        self.absent(grid, level)?;
        self.inner.read_grid_static(grid, what, level)
    }
    fn grid_decode_cost(&self, grid: u8, level: u8) -> CostEstimate {
        self.inner.grid_decode_cost(grid, level)
    }
    fn lateral_chunk(&self, _grid: u8, _level: u8, _surface: bool) -> Option<[usize; 2]> {
        *self.chunk.lock().unwrap()
    }
    fn read_grid_plane_crop(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
        crop: Crop,
    ) -> svs_store::Result<TexFrame> {
        self.record_crop(grid, Kind::Plane(axis, index), level, frame, Some(crop));
        self.absent(grid, level)?;
        let whole = self.inner.read_grid_plane(grid, axis, index, frame, level)?;
        Ok(svs_store::crop_frame(&whole, axis, crop))
    }
    fn read_surface_crop(
        &self,
        frame: usize,
        level: u8,
        crop: Crop,
    ) -> svs_store::Result<TexFrame> {
        self.record_crop(0, Kind::Surface, level, frame, Some(crop));
        let whole = self.inner.read_surface(frame, level)?;
        Ok(svs_store::crop_frame(&whole, Axis::Z, crop))
    }
}

/// Options for tests: the caller ticks, `threads` workers, `viewport`.
pub(crate) fn options(threads: usize, viewport: [u32; 2]) -> EngineOptions {
    EngineOptions {
        budgets: Budgets { ram_bytes: 1 << 30, vram_bytes: 1 << 30, decode_threads: threads },
        initial_view: None,
        ring_bytes: svs_engine::DEFAULT_RING_BYTES,
        viewport,
        auto_tick: None,
    }
}

pub(crate) fn engine(
    store: Arc<Counting>,
    gpu: Option<GpuContext>,
    opts: EngineOptions,
) -> Arc<Engine> {
    Engine::start(store, gpu, opts).expect("engine starts")
}

/// The device, checked against `SVS_EXPECT_ADAPTER` when set.
pub(crate) fn gpu() -> GpuContext {
    watchdog::start();
    let gpu = svs_engine::headless_gpu().expect("headless device");
    if let Ok(want) = std::env::var("SVS_EXPECT_ADAPTER") {
        assert!(gpu.info.adapter.contains(&want), "adapter {:?} lacks {want:?}", gpu.info.adapter);
    }
    gpu
}

pub(crate) fn submit(e: &Engine, commands: Vec<Command>) -> u64 {
    e.submit(Origin::Gui, CommandBatch { commands, if_revision: None })
        .unwrap_or_else(|err| panic!("refused: {err:?}"))
        .revision
}

/// Ticks (at real time) until `done` or 20 s.
pub(crate) fn tick_until(e: &Engine, mut done: impl FnMut(&Engine) -> bool) {
    let t0 = Instant::now();
    while !done(e) {
        assert!(t0.elapsed() < Duration::from_secs(20), "timed out; status {:?}", e.status());
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Ticks until the current revision is ready.
pub(crate) fn tick_until_ready(e: &Engine) {
    let rev = e.snapshot().revision;
    tick_until(e, |e| {
        let st = e.status();
        st.ready && st.ready_revision >= rev && e.snapshot().revision == rev
    });
}
