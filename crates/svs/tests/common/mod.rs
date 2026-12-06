//! Shared fixtures for the headless render tests: the device, a `SceneInfo` and
//! `StaticScene` built from a committed fixture store (`testdata/stores`), plan-driven
//! renders (the engine's plan, its keys read from the store and uploaded, resolved on what
//! is resident, drawn and read back), CPU expectations and pixel lookup.
//!
//! CPU expectations decode the stored code with `Companding::decode` (node centres)
//! or [`decode_filtered`] (a linearly filtered code, as the shader does).
//!
//! Engine fixtures: a counting (and optionally gated) store wrapper, engine construction
//! and polling helpers. State fixtures: `SceneInfo` literals ([`scene`], [`coarse_scene`]).

#![allow(dead_code)]

pub(crate) mod watchdog;

use glam::DVec3;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};
use svs::camera::{Camera, Projection};
use svs::colour::{self, lut_index};
use svs::engine::{Budgets, DrawRecord, Engine, EngineOptions, Stats};
use svs::plan::{DataKey, Owner, Plan, Source};
use svs::pool::PoolCounters;
use svs::render::gpu::GpuContext;
use svs::render::{FrameView, GpuTex, RenderTarget, Renderer, StaticScene};
use svs::state::{CutSide, Layers, Playback, Slice, SliceLayer, ViewState};
use svs_store::{Axis, Companding, Crop, Hdf5Store, LevelInfo, Lut, Luts, RuptureData};
use svs_store::{DisplayDefaults, DisplayKind, GridInfo, MomentPair, NodeGrid, RuptureSummary};
use svs_store::{SceneInfo, SceneStore, SegmentSummary, StaticField, StoreMeta, Sw4Georef};
use svs_store::{TexBuf, TexFrame};

/// `fake_single.svs.h5`: one flat Cartesian grid (40 x 36 x 20 at 200 m, 60 frames) with a
/// rupture and a context.
pub(crate) const FAKE_SINGLE: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/stores/fake_single.svs.h5");
/// `fake_multigrid.svs.h5`: a curvilinear 200 m top grid over a hill above two Cartesian
/// grids, 8 frames, with a context, no rupture.
pub(crate) const FAKE_MULTIGRID: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/stores/fake_multigrid.svs.h5");

fn open_shared(cell: &'static OnceLock<Arc<Hdf5Store>>, path: &str) -> Arc<Hdf5Store> {
    cell.get_or_init(|| Arc::new(Hdf5Store::open(std::path::Path::new(path)).unwrap())).clone()
}

/// The flat single-grid fixture store, opened once per test binary.
pub(crate) fn single_store() -> Arc<Hdf5Store> {
    static S: OnceLock<Arc<Hdf5Store>> = OnceLock::new();
    open_shared(&S, FAKE_SINGLE)
}

/// The multi-grid fixture store on a hill, opened once per test binary.
pub(crate) fn multigrid_store() -> Arc<Hdf5Store> {
    static S: OnceLock<Arc<Hdf5Store>> = OnceLock::new();
    open_shared(&S, FAKE_MULTIGRID)
}

/// The device, checked against `SVS_EXPECT_ADAPTER` when set.
pub(crate) fn gpu() -> GpuContext {
    watchdog::start();
    GpuContext::for_tests()
}

/// Everything the tests need about a fixture store's scene.
pub(crate) struct Fixture {
    pub gpu: GpuContext,
    pub store: Arc<Hdf5Store>,
    pub scene: SceneInfo,
    pub statics: StaticScene,
    pub renderer: Renderer,
}

impl Fixture {
    /// The flat single-grid store (`fake_single`).
    pub(crate) fn new() -> Self {
        Self::with_store(single_store())
    }

    /// The multi-grid store on a hill (`fake_multigrid`), in its stacked scene.
    pub(crate) fn multigrid() -> Self {
        Self::with_store(multigrid_store())
    }

    /// The multi-grid hill scene carrying `fake_single`'s rupture (same origin and lateral
    /// extent; `fake_multigrid` has none): for markers drawn on the relief.
    pub(crate) fn multigrid_with_single_rupture() -> Self {
        let (store, single) = (multigrid_store(), single_store());
        let mut scene = svs_store::scene_info(&*store);
        scene.rupture = svs_store::scene_info(&*single).rupture;
        let statics = StaticScene {
            luts: store.meta().luts.clone(),
            rupture: single.rupture().cloned().map(Arc::new),
        };
        Self::assemble(store, scene, statics)
    }

    pub(crate) fn with_store(store: Arc<Hdf5Store>) -> Self {
        let scene = svs_store::scene_info(&*store);
        Self::with_scene(store, scene)
    }

    /// The single-grid store with the scene's levels replaced by `factors` (level l has
    /// `factors[l]`) and level 0 a whole volume (no slab): for textures built by a test, or
    /// read from the store, at levels the plan would not otherwise request.
    pub(crate) fn with_levels(factors: &[[u32; 3]]) -> Self {
        let store = single_store();
        let mut scene = svs_store::scene_info(&*store);
        scene.levels = factors
            .iter()
            .enumerate()
            .map(|(l, f)| LevelInfo::of(&scene.grid, l as u8, *f))
            .collect();
        scene.grids[0].levels = scene.levels.clone();
        scene.grids[0].level0_nk = scene.grid.shape[2];
        Self::with_scene(store, scene)
    }

    /// The single-grid store whose only level is 0: every piece samples the level-0
    /// volume (the store's slab), and the statics are level 0.
    pub(crate) fn level0_only() -> Self {
        Self::with_levels(&[[1, 1, 1]])
    }

    /// The single-grid store's levels plus one coarser level it does not serve: its
    /// coarsest stored level is then not the scene's coarsest, so the plan requests its
    /// planes (and the store's level 0 is a whole volume, see [`Self::with_levels`]).
    pub(crate) fn with_unserved_level() -> Self {
        let mut f: Vec<[u32; 3]> =
            svs_store::scene_info(&*single_store()).levels.iter().map(|l| l.factors).collect();
        let last = *f.last().unwrap();
        f.push(last.map(|x| 2 * x));
        Self::with_levels(&f)
    }

    /// A store drawn with a (possibly edited) scene.
    pub(crate) fn with_scene(store: Arc<Hdf5Store>, scene: SceneInfo) -> Self {
        let statics = StaticScene {
            luts: store.meta().luts.clone(),
            rupture: store.rupture().cloned().map(Arc::new),
        };
        Self::assemble(store, scene, statics)
    }

    fn assemble(store: Arc<Hdf5Store>, scene: SceneInfo, statics: StaticScene) -> Self {
        let gpu = gpu();
        let renderer = Renderer::new(&gpu, &scene, &statics);
        Fixture { gpu, store, scene, statics, renderer }
    }

    pub(crate) fn luts(&self) -> &Luts {
        &self.statics.luts
    }

    /// Store frame of `level`'s volume (grid 0).
    pub(crate) fn volume(&self, level: u8, frame: usize) -> TexFrame {
        self.store.read_grid_frame(0, level, frame).unwrap()
    }

    /// A static field of `level` (grid 0).
    pub(crate) fn static_field(&self, what: StaticField, level: u8) -> TexFrame {
        self.store.read_grid_static(0, what, level).unwrap()
    }

    /// The plan of `state` seen through `cam` at `size`: the block's faces and the free
    /// slices it does not hide.
    pub(crate) fn block_plan(&self, state: &ViewState, cam: &Camera, size: [u32; 2]) -> Plan {
        svs::plan::plan(&self.scene, &seen(state, cam), size, None)
    }

    /// The plan of `state`'s free slices alone: planned in a one-node block (which hides
    /// no slice), its faces dropped and the requests redone without them.
    pub(crate) fn slices_plan(&self, state: &ViewState, cam: &Camera, size: [u32; 2]) -> Plan {
        let mut s = seen(state, cam);
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            s.set_cut_index(&self.scene, axis, CutSide::Hi, 0);
        }
        let mut plan = svs::plan::plan(&self.scene, &s, size, None);
        plan.pieces.retain(|p| matches!(p.owner, Owner::Slice(_)));
        plan.block = None;
        plan.with_levels(&self.scene, &|p| p.level, None)
    }

    /// `t` uploaded as the texture of `key`.
    pub(crate) fn upload(&self, key: &DataKey, t: &TexFrame) -> GpuTex {
        match svs::plan::tex_place(key) {
            Some(place) => GpuTex::wave(&self.gpu, place, t),
            None => GpuTex::field(&self.gpu, key.level, t),
        }
        .unwrap()
    }

    /// The keys of `plan` that `keep` passes, read from the store and uploaded.
    pub(crate) fn textures(
        &self,
        plan: &Plan,
        keep: impl Fn(&DataKey) -> bool,
    ) -> HashMap<DataKey, GpuTex> {
        (plan.keys(plan.frame).into_iter().filter(|k| keep(k)))
            .map(|k| (k, self.upload(&k, &svs::pool::fetch(&*self.store, &k).unwrap())))
            .collect()
    }

    /// Draws `plan` resolved on what `textures` holds and reads back.
    pub(crate) fn draw(
        &self,
        state: &ViewState,
        cam: &Camera,
        size: [u32; 2],
        plan: &Plan,
        textures: &HashMap<DataKey, GpuTex>,
    ) -> Image {
        let state = seen(state, cam);
        let list = plan.resolve(&self.scene, &|k| textures.contains_key(k));
        let target = RenderTarget::new(&self.gpu, size);
        let view = FrameView { state: &state, size, block: plan.block };
        self.renderer.draw(&self.gpu, &target, &view, &list, textures);
        Image { w: size[0], h: size[1], rgba: target.read_rgba(&self.gpu) }
    }

    /// Renders `state`'s free slices alone ([`Self::slices_plan`]) with the plan's keys
    /// that `keep` passes resident.
    pub(crate) fn render(
        &self,
        state: &ViewState,
        cam: &Camera,
        size: [u32; 2],
        keep: impl Fn(&DataKey) -> bool,
    ) -> Image {
        let plan = self.slices_plan(state, cam, size);
        self.draw(state, cam, size, &plan, &self.textures(&plan, keep))
    }

    /// Renders `state` with its block ([`Self::block_plan`]), the plan's keys that `keep`
    /// passes resident.
    pub(crate) fn render_block(
        &self,
        state: &ViewState,
        cam: &Camera,
        size: [u32; 2],
        keep: impl Fn(&DataKey) -> bool,
    ) -> Image {
        let plan = self.block_plan(state, cam, size);
        self.draw(state, cam, size, &plan, &self.textures(&plan, keep))
    }
}

/// `state` seen through `cam`.
fn seen(state: &ViewState, cam: &Camera) -> ViewState {
    let mut s = state.clone();
    s.camera = cam.clone();
    s
}

/// Residency filters: every key, none, only the coarsest volumes.
pub(crate) fn all(_: &DataKey) -> bool {
    true
}

pub(crate) fn none(_: &DataKey) -> bool {
    false
}

pub(crate) fn volumes(k: &DataKey) -> bool {
    k.source == Source::Volume
}

/// Codes as f64 (for trilinear filtering on codes, as the GPU does).
pub(crate) fn codes_f64(f: &TexFrame) -> (Vec<f64>, Companding) {
    let (d, c) = f.buf.codes().unwrap();
    (d.iter().map(|&q| f64::from(q)).collect(), c)
}

/// f16 values as f64 (panics on codes).
pub(crate) fn f16_values(f: &TexFrame) -> Vec<f64> {
    match &f.buf {
        TexBuf::F16(v) => v.iter().map(|x| f64::from(x.to_f32())).collect(),
        TexBuf::Codes { .. } => panic!("code data"),
    }
}

/// A code frame from a function of (i, j, k).
pub(crate) fn codes_frame(
    dims: [usize; 3],
    companding: Companding,
    f: impl Fn([usize; 3]) -> u8,
) -> TexFrame {
    let mut data = Vec::with_capacity(dims.iter().product());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                data.push(f([i, j, k]));
            }
        }
    }
    TexFrame { dims, buf: TexBuf::Codes { data, companding } }
}

/// The physical value the shader gives a linearly filtered code `q` (`decode` in
/// common.wgsl): a filtered code below 1 reads as code 1 (the floor); in f64.
pub(crate) fn decode_filtered(c: &Companding, q: f64) -> f64 {
    let q = q.max(1.0);
    10f64.powf((q - 1.0) / c.steps() * c.span() + c.log_floor())
}

/// `[i][j][k]` index.
pub(crate) fn at(dims: [usize; 3], n: [usize; 3]) -> usize {
    (n[0] * dims[1] + n[1]) * dims[2] + n[2]
}

/// Trilinear sample (clamp to edge) of node data `v` (dims `[ni, nj, nk]`) at fractional
/// node indices — what the GPU's linear filter computes, in f64.
pub(crate) fn trilinear(v: &[f64], dims: [usize; 3], f: [f64; 3]) -> f64 {
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    let mut w = [0.0; 3];
    for a in 0..3 {
        let x = f[a].clamp(0.0, (dims[a] - 1) as f64);
        let l = x.floor();
        lo[a] = l as usize;
        hi[a] = (lo[a] + 1).min(dims[a] - 1);
        w[a] = x - l;
    }
    let mut s = 0.0;
    for (di, wi) in [(lo[0], 1.0 - w[0]), (hi[0], w[0])] {
        for (dj, wj) in [(lo[1], 1.0 - w[1]), (hi[1], w[1])] {
            for (dk, wk) in [(lo[2], 1.0 - w[2]), (hi[2], w[2])] {
                s += wi * wj * wk * v[at(dims, [di, dj, dk])];
            }
        }
    }
    s
}

/// Depth of the initial depth slice of [`with_sections`], km.
pub(crate) const INITIAL_DEPTH_KM: f64 = 2.0;

/// The initial state plus a depth slice at [`INITIAL_DEPTH_KM`] and E–W (normal X) and N–S
/// (normal Y) sections through the hypocentre (or the domain centre), all visible waves.
pub(crate) fn with_sections(scene: &SceneInfo) -> ViewState {
    let g = &scene.grid;
    let through = (scene.rupture.as_ref())
        .map(|r| r.hypocentre_km)
        .filter(|p| p.iter().all(|x| x.is_finite()))
        .unwrap_or_else(|| {
            let (a, b) = (g.node_world_km([0, 0, 0]), g.node_world_km(g.shape.map(|n| n - 1)));
            ((a + b) / 2.0).to_array()
        });
    let mut s = ViewState::initial(scene);
    s.add_slice(scene, Axis::Z, INITIAL_DEPTH_KM);
    s.add_slice(scene, Axis::X, through[1]);
    s.add_slice(scene, Axis::Y, through[0]);
    s
}

/// Cuts axis `a` (`[i, j, k]`) of `s` on `side` (0 lo, 1 hi) at level-0 node `index`.
pub(crate) fn cut_at(scene: &SceneInfo, s: &mut ViewState, a: usize, side: usize, index: u32) {
    let axis = [Axis::X, Axis::Y, Axis::Z][a];
    s.set_cut_index(scene, axis, [CutSide::Lo, CutSide::Hi][side], index);
}

/// A state with only `slices` (normal axis, level-0 node index, layer) visible and every
/// layer off.
pub(crate) fn bare_state(scene: &SceneInfo, slices: &[(Axis, u32, SliceLayer)]) -> ViewState {
    let mut s = ViewState::initial(scene);
    s.slices = (slices.iter())
        .map(|&(axis, index, layer)| Slice { layer, ..Slice::at(scene, axis, index) })
        .collect();
    s.layers = Layers {
        surface: false,
        rupture: false,
        hypocentre: false,
        isochrones: false,
        domain_box: false,
        compass: false,
        colour_bar: false,
        time_label: false,
        labels: false,
        towns: false,
        stations: false,
        lakes: false,
        coast: false,
        rivers: false,
        roads: false,
        basins: false,
        grid_outlines: false,
    };
    s
}

/// An orthographic camera looking along −`to_eye` at `target`, `km_per_px` per pixel.
pub(crate) fn ortho_camera(
    target: DVec3,
    yaw_deg: f64,
    pitch_deg: f64,
    km_per_px: f64,
    size: [u32; 2],
) -> Camera {
    Camera {
        target_km: target.to_array(),
        yaw_deg,
        pitch_deg,
        distance_km: 50.0,
        projection: Projection::Orthographic { height_km: km_per_px * f64::from(size[1]) },
        vertical_exaggeration: 1.0,
    }
}

/// Map view (top-down, north up) of the domain at `km_per_px`, with node centres on pixel
/// centres: the target is shifted so `project(node)` is an integer.
pub(crate) fn map_camera(scene: &SceneInfo, km_per_px: f64, size: [u32; 2]) -> Camera {
    let g = &scene.grid;
    let c = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    // project x = (X − Xt)/p + (W − 1)/2 must be an integer at node X; likewise y.
    let fx = ((f64::from(size[0]) - 1.0) / 2.0).fract();
    let fy = ((f64::from(size[1]) - 1.0) / 2.0).fract();
    let t = DVec3::new(c.x + fx * km_per_px, c.y - fy * km_per_px, 0.0);
    ortho_camera(t, 180.0, 90.0, km_per_px, size)
}

/// A read-back image.
pub(crate) struct Image {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

impl Image {
    pub(crate) fn rgb(&self, x: i64, y: i64) -> [u8; 3] {
        assert!(x >= 0 && y >= 0 && x < self.w as i64 && y < self.h as i64, "pixel ({x}, {y})");
        let o = ((y as usize) * self.w as usize + x as usize) * 4;
        [self.rgba[o], self.rgba[o + 1], self.rgba[o + 2]]
    }

    /// The pixel a projected point lands on (integer = pixel centre).
    pub(crate) fn at_px(&self, px: [f64; 2]) -> [u8; 3] {
        self.rgb((px[0] + 0.5).floor() as i64, (px[1] + 0.5).floor() as i64)
    }

    pub(crate) fn save(&self, path: &std::path::Path) {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).unwrap();
        }
        image::save_buffer(path, &self.rgba, self.w, self.h, image::ExtendedColorType::Rgba8)
            .unwrap();
    }

    /// Number of distinct colours (a non-uniform image has many).
    pub(crate) fn distinct_colours(&self) -> usize {
        let mut v: Vec<[u8; 3]> = self.rgba.chunks(4).map(|c| [c[0], c[1], c[2]]).collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    }
}

/// Projects a node and checks it lands on a pixel centre (to 1e-6 px).
pub(crate) fn node_pixel(camera: &Camera, size: [u32; 2], p: DVec3) -> [f64; 2] {
    let (px, visible) = camera.project(size, p.to_array());
    assert!(visible, "{p} not visible");
    for c in px {
        assert!((c - c.round()).abs() < 1e-6, "{p} projects to {px:?}, not a pixel centre");
    }
    px
}

/// The outcome of comparing a rendered colour with a CPU-normalised value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Probe {
    /// Exactly the expected LUT entry (or MASKED as expected).
    Exact,
    /// The neighbouring entry, at a value whose s·255 + 0.5 lies within `BOUNDARY` of an
    /// integer (the f32 shader and the f64 CPU may round either way).
    Boundary,
    /// Within ±1 LUT index (accepted only where a test says so).
    OffByOne,
    /// Anything else.
    Wrong,
}

/// Width of the "either rounding is right" band around LUT rounding boundaries.
/// 5e-3: llvmpipe's log2 approximation moved s·255 by 3.7e-3 at one probe of 31 680.
pub(crate) const BOUNDARY: f64 = 5e-3;

/// Indices of a LUT whose colour is `rgb`.
pub(crate) fn lut_indices_of(lut: &Lut, rgb: [u8; 3]) -> Vec<usize> {
    lut.rgb.iter().enumerate().filter(|(_, c)| **c == rgb).map(|(i, _)| i).collect()
}

/// Compares `got` with the colour of normalised value `s` (f32, as the CPU port gives it);
/// NaN s means masked.
pub(crate) fn classify(lut: &Lut, s: f32, got: [u8; 3]) -> Probe {
    let Some(idx) = lut_index(s) else {
        return if got == colour::MASKED_RGB { Probe::Exact } else { Probe::Wrong };
    };
    let idx = usize::from(idx);
    if got == lut.rgb[idx] {
        return Probe::Exact;
    }
    let x = f64::from(s.clamp(0.0, 1.0)) * 255.0 + 0.5;
    let frac = x - x.floor();
    let found = lut_indices_of(lut, got);
    let near = |d: usize| found.iter().any(|&i| i.abs_diff(idx) <= d);
    if (frac < BOUNDARY && found.contains(&(idx.wrapping_sub(1))))
        || (frac > 1.0 - BOUNDARY && found.contains(&(idx + 1)))
    {
        Probe::Boundary
    } else if near(1) {
        Probe::OffByOne
    } else {
        Probe::Wrong
    }
}

/// Tally of probes.
#[derive(Debug, Default, Clone)]
pub(crate) struct Tally {
    pub exact: usize,
    pub boundary: usize,
    pub off_by_one: usize,
    pub wrong: Vec<String>,
    /// The first few off-by-one probes, for the log.
    pub off_by_one_examples: Vec<String>,
}

impl Tally {
    pub(crate) fn add(&mut self, p: Probe, what: impl FnOnce() -> String) {
        match p {
            Probe::Exact => self.exact += 1,
            Probe::Boundary => self.boundary += 1,
            Probe::OffByOne => {
                self.off_by_one += 1;
                if self.off_by_one_examples.len() < 4 {
                    self.off_by_one_examples.push(what());
                }
            }
            Probe::Wrong => self.wrong.push(what()),
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.exact + self.boundary + self.off_by_one + self.wrong.len()
    }

    /// Asserts no wrong probes and at most `max_off_by_one` off-by-one ones.
    pub(crate) fn check(&self, name: &str, max_off_by_one: usize) {
        eprintln!(
            "{name}: {} probes: {} exact, {} at a rounding boundary, {} off by one, {} wrong",
            self.total(),
            self.exact,
            self.boundary,
            self.off_by_one,
            self.wrong.len()
        );
        for e in &self.off_by_one_examples {
            eprintln!("  off by one: {e}");
        }
        assert!(
            self.wrong.is_empty(),
            "{name}: {} wrong probes, first: {:?}",
            self.wrong.len(),
            &self.wrong[..self.wrong.len().min(8)]
        );
        assert!(
            self.off_by_one <= max_off_by_one,
            "{name}: {} probes off by one LUT index (allowed {max_off_by_one})",
            self.off_by_one
        );
    }
}

/// Where test PNGs go (`.scratch/render-samples/tests/`), so the reviewer can look.
pub(crate) fn sample_path(name: &str) -> std::path::PathBuf {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.join(".scratch/render-samples/tests").join(name)
}

// Engine fixtures.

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
        Self::new(single_store())
    }

    /// `fake_single` with no volume (nor peak, nor Vs) below level `n`, its slab
    /// included: such reads fail as `Absent`, as `Hdf5Store`'s do, and are recorded like
    /// the others.
    pub(crate) fn with_volume_finest_level(n: u8) -> Arc<Self> {
        let inner = single_store();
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
        Self::new(multigrid_store())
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
    fn topography(&self) -> Option<Arc<svs_store::Topography>> {
        self.inner.topography()
    }
    fn context(&self) -> Option<Arc<svs_store::Context>> {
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
    Opts { threads, ring_bytes: svs::engine::DEFAULT_RING_BYTES, viewport }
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

// State fixtures.

/// Number of frames of [`scene`].
pub(crate) const NT: usize = 40;
/// Frame interval of [`scene`] (exact in binary, so half-way times are exact).
pub(crate) const DT: f64 = 0.25;

/// A small analytic-like scene: h = 200 m, origin 0, (ni, nj, nk) = (41, 36, 21), so world
/// Y ∈ [0, 8] km, X ∈ [0, 7] km, depth ∈ [0, 4] km; 40 frames at t_n = 0.25 (n + 1) s
/// (no t = 0 frame); 3 pyramid levels; a rupture with one segment and the
/// hypocentre at world (3.1, 4.3, −2.5) km (half-way between nodes on X and Y).
pub(crate) fn scene() -> SceneInfo {
    let shape = [41usize, 36, 21];
    let h = 200.0;
    let mut vmax = BTreeMap::new();
    for k in DisplayKind::ALL {
        vmax.insert(*k, 0.1);
    }
    with_grid0(SceneInfo {
        store_path: "/tmp/test.svs.h5".into(),
        format_version: 1,
        grid: NodeGrid::isotropic(h, [0.0, 0.0, 0.0], shape),
        georef: Sw4Georef {
            azimuth_deg: 30.0,
            lon_lat_origin: [172.0, -43.0],
            projection: "+proj=tmerc".into(),
        },
        levels: (0..3u8)
            .map(|l| LevelInfo {
                level: l,
                factors: [1 << l; 3],
                shape: shape.map(|n| n.div_ceil(1 << l)),
                h_m: [h * f64::from(1u32 << l); 3],
            })
            .collect(),
        volume_finest_level: 0,
        frame_times_s: (0..NT).map(|n| DT * (n as f64 + 1.0)).collect(),
        display: DisplayDefaults { vmax: vmax.clone(), surface_vmax: vmax },
        stats: BTreeMap::new(),
        vs_range_m_s: Some([500.0, 3500.0]),
        vp_max_m_s: Some(6000.0),
        f_max_hz: 2.0,
        curvilinear: false,
        topography: None,
        context: None,
        context_summary: None,
        grids: Vec::new(),
        rupture: Some(RuptureSummary {
            segments: vec![SegmentSummary {
                name: "seg0".into(),
                n_cells: 200,
                cell_grid_shape: [10, 20],
            }],
            n_cells: 200,
            hypocentre_km: [3.1, 4.3, -2.5],
            hypocentre_segment: "seg0".into(),
            slip_max_m: 1.2,
            m0_nm: MomentPair { generator: 1e17, sw4: 1.02e17 },
            moment_rate_span_s: [-4.0, 12.0],
        }),
    })
}

/// `s` with its one grid described by `grid` and `levels`.
fn with_grid0(mut s: SceneInfo) -> SceneInfo {
    s.grids = vec![GridInfo::new(s.grid, s.levels.clone(), 0, s.grid.shape[2], None, false)];
    s
}

/// A different store of the same region: a `coarse` copy (h = 400 m, half the nodes,
/// half the frames at twice the interval), no rupture.
pub(crate) fn coarse_scene() -> SceneInfo {
    let mut s = scene();
    s.grid = NodeGrid::isotropic(400.0, [0.0, 0.0, 0.0], [21, 18, 11]);
    s.levels.truncate(2);
    s.frame_times_s = (0..NT / 2).map(|n| 2.0 * DT * (n as f64 + 1.0)).collect();
    s.rupture = None;
    with_grid0(s)
}
