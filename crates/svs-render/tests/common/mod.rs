//! Shared fixtures for the headless render tests: the device, a `SceneInfo` and
//! `StaticScene` built from a committed fixture store (`testdata/stores`), plan-driven
//! renders (the engine's plan, its keys read from the store and uploaded, resolved on what
//! is resident, drawn and read back), CPU expectations and pixel lookup.
//!
//! CPU expectations decode the stored code with `Companding::decode` (node centres)
//! or [`decode_filtered`] (a linearly filtered code, as the shader does).

#![allow(dead_code)]

pub(crate) mod watchdog;

use glam::DVec3;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use svs_core::colour::{self, Lut, Luts, lut_index};
use svs_core::{Axis, Camera, Companding, LevelInfo, Projection, SceneInfo};
use svs_engine::{DataKey, Owner, Plan, Source};
use svs_render::{FrameView, GpuContext, GpuTex, RenderTarget, Renderer, StaticScene};
use svs_session::{CutSide, Layers, Slice, SliceLayer, ViewState};
use svs_store::{Hdf5Store, SceneStore, StaticField, TexBuf, TexFrame};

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
        svs_engine::plan(&self.scene, &seen(state, cam), size, None)
    }

    /// The plan of `state`'s free slices alone: planned in a one-node block (which hides
    /// no slice), its faces dropped and the requests redone without them.
    pub(crate) fn slices_plan(&self, state: &ViewState, cam: &Camera, size: [u32; 2]) -> Plan {
        let mut s = seen(state, cam);
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            s.set_cut_index(&self.scene, axis, CutSide::Hi, 0);
        }
        let mut plan = svs_engine::plan(&self.scene, &s, size, None);
        plan.pieces.retain(|p| matches!(p.owner, Owner::Slice(_)));
        plan.block = None;
        plan.with_levels(&self.scene, &|p| p.level, None)
    }

    /// `t` uploaded as the texture of `key`.
    pub(crate) fn upload(&self, key: &DataKey, t: &TexFrame) -> GpuTex {
        match svs_engine::tex_place(key) {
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
            .map(|k| (k, self.upload(&k, &svs_engine::fetch(&*self.store, &k).unwrap())))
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
