//! Shared fixtures: a counting (and optionally gated) store wrapper, engine construction
//! and polling helpers.

#![allow(dead_code)]

use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};
use svs_core::{Axis, RuptureData};
use svs_engine::{Budgets, Engine, EngineOptions};
use svs_render::GpuContext;
use svs_session::{Command, CommandBatch, Origin, SessionHandle};
use svs_store::{
    CostEstimate, SceneStore, StaticField, StoreMeta, SyntheticStore, TexFrame,
    synthetic::SyntheticParams,
};

/// One store call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Frame,
    Plane(Axis, usize),
    Surface,
    Static(StaticField),
}

#[derive(Debug, Clone, Copy)]
pub struct Call {
    pub kind: Kind,
    pub level: u8,
    pub frame: usize,
    pub thread: ThreadId,
}

/// Wraps a store, recording every data call and optionally blocking them until opened.
pub struct Counting {
    pub inner: SyntheticStore,
    /// The inner store's meta, or a copy with a coarser `volume_finest_level` (§31).
    meta: StoreMeta,
    pub calls: Mutex<Vec<Call>>,
    gate: Mutex<bool>,
    gate_cv: Condvar,
}

impl Counting {
    pub fn new(inner: SyntheticStore) -> Arc<Self> {
        Arc::new(Counting {
            meta: inner.meta().clone(),
            inner,
            calls: Mutex::new(Vec::new()),
            gate: Mutex::new(true),
            gate_cv: Condvar::new(),
        })
    }

    pub fn analytic() -> Arc<Self> {
        Self::new(SyntheticStore::analytic())
    }

    /// A store with `nt` frames (the analytic grid).
    pub fn with_frames(nt: usize) -> Arc<Self> {
        Self::new(SyntheticStore::new(SyntheticParams { nt, ..Default::default() }))
    }

    /// The analytic store with no volume (nor peak, nor Vs) below level `n` (§31): such
    /// reads fail as `Absent`, as `Hdf5Store`'s do, and are recorded like the others.
    pub fn with_volume_finest_level(n: u8) -> Arc<Self> {
        let inner = SyntheticStore::analytic();
        let mut meta = inner.meta().clone();
        meta.volume_finest_level = n;
        Arc::new(Counting {
            meta,
            inner,
            calls: Mutex::new(Vec::new()),
            gate: Mutex::new(true),
            gate_cv: Condvar::new(),
        })
    }

    fn absent(&self, level: u8) -> svs_store::Result<()> {
        if level < self.meta.volume_finest_level {
            return Err(svs_store::StoreError::Absent(format!("volume level {level}")));
        }
        Ok(())
    }

    pub fn set_open(&self, open: bool) {
        *self.gate.lock().unwrap() = open;
        self.gate_cv.notify_all();
    }

    fn record(&self, kind: Kind, level: u8, frame: usize) {
        self.calls.lock().unwrap().push(Call {
            kind,
            level,
            frame,
            thread: std::thread::current().id(),
        });
        let g = self.gate.lock().unwrap();
        let _g = self.gate_cv.wait_while(g, |open| !*open).unwrap();
    }

    pub fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    pub fn clear(&self) {
        self.calls.lock().unwrap().clear();
    }
}

impl SceneStore for Counting {
    fn meta(&self) -> &StoreMeta {
        &self.meta
    }
    fn level_shape(&self, level: u8) -> [usize; 3] {
        if level < self.meta.volume_finest_level { [0; 3] } else { self.inner.level_shape(level) }
    }
    fn read_frame(&self, level: u8, frame: usize) -> svs_store::Result<TexFrame> {
        self.record(Kind::Frame, level, frame);
        self.absent(level)?;
        self.inner.read_frame(level, frame)
    }
    fn read_plane(
        &self,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
    ) -> svs_store::Result<TexFrame> {
        self.record(Kind::Plane(axis, index), level, frame);
        self.absent(level)?;
        self.inner.read_plane(axis, index, frame, level)
    }
    fn read_surface(&self, frame: usize, level: u8) -> svs_store::Result<TexFrame> {
        self.record(Kind::Surface, level, frame);
        self.inner.read_surface(frame, level)
    }
    fn read_static(&self, what: StaticField, level: u8) -> svs_store::Result<TexFrame> {
        self.record(Kind::Static(what), level, 0);
        self.absent(level)?;
        self.inner.read_static(what, level)
    }
    fn rupture(&self) -> Option<&RuptureData> {
        self.inner.rupture()
    }
    fn decode_cost(&self, level: u8) -> CostEstimate {
        self.inner.decode_cost(level)
    }
}

/// Options for tests: the caller ticks, `threads` workers, `viewport`.
pub fn options(threads: usize, viewport: [u32; 2]) -> EngineOptions {
    EngineOptions {
        budgets: Budgets { ram_bytes: 1 << 30, vram_bytes: 1 << 30, decode_threads: threads },
        initial_view: None,
        ring_bytes: svs_engine::DEFAULT_RING_BYTES,
        viewport,
        auto_tick: None,
    }
}

pub fn engine(store: Arc<Counting>, gpu: Option<GpuContext>, opts: EngineOptions) -> Arc<Engine> {
    Engine::start(store, gpu, opts).expect("engine starts")
}

/// The device, checked against `SVS_EXPECT_ADAPTER` when set.
pub fn gpu() -> GpuContext {
    let gpu = svs_engine::headless_gpu().expect("headless device");
    if let Ok(want) = std::env::var("SVS_EXPECT_ADAPTER") {
        assert!(gpu.info.adapter.contains(&want), "adapter {:?} lacks {want:?}", gpu.info.adapter);
    }
    gpu
}

pub fn submit(e: &Engine, commands: Vec<Command>) -> u64 {
    e.submit(Origin::Gui, CommandBatch { commands, if_revision: None })
        .unwrap_or_else(|err| panic!("refused: {err:?}"))
        .revision
}

/// Ticks (at real time) until `done` or 20 s.
pub fn tick_until(e: &Engine, mut done: impl FnMut(&Engine) -> bool) {
    let t0 = Instant::now();
    while !done(e) {
        assert!(t0.elapsed() < Duration::from_secs(20), "timed out; status {:?}", e.status());
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Ticks until the current revision is ready.
pub fn tick_until_ready(e: &Engine) {
    let rev = e.snapshot().revision;
    tick_until(e, |e| {
        let st = e.status();
        st.ready && st.ready_revision >= rev && e.snapshot().revision == rev
    });
}
