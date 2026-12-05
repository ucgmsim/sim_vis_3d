//! Shared fixtures for the headless render tests: the device, a `SceneInfo` and
//! `StaticScene` built from the `SyntheticStore`, uploads, a render-and-read-back helper, CPU expectations and pixel lookup.
//!
//! CPU expectations decode the stored code with `Companding::decode` (node centres)
//! or [`decode_filtered`] (a linearly filtered code, as the shader does).

#![allow(dead_code)]

pub(crate) mod watchdog;

use glam::DVec3;
use std::sync::Arc;
use svs_core::colour::{self, Lut, Luts, lut_index};
use svs_core::{
    Camera, Companding, LevelInfo, MomentPair, Projection, RuptureSummary, SceneInfo,
    SegmentSummary, StoreFingerprint,
};
use svs_render::{
    GpuContext, RenderTarget, Renderer, ResidentStatic, ResidentView, ResidentVolume, StaticScene,
    ViewInputs,
};
use svs_session::{Layers, Orientation, Slice, SliceLayer, ViewState};
use svs_store::{SceneStore, StaticField, SyntheticStore, TexBuf, TexFrame};

/// The device, checked against `SVS_EXPECT_ADAPTER` when set.
pub(crate) fn gpu() -> GpuContext {
    watchdog::start();
    let gpu = GpuContext::shared_headless().expect("headless device");
    if let Ok(want) = std::env::var("SVS_EXPECT_ADAPTER") {
        assert!(gpu.info.adapter.contains(&want), "adapter {:?} lacks {want:?}", gpu.info.adapter);
    }
    gpu
}

/// `SceneInfo` of a synthetic store.
pub(crate) fn scene_info(store: &SyntheticStore) -> SceneInfo {
    let m = store.meta();
    let r = store.rupture().expect("synthetic rupture");
    let seg = &r.segments[0];
    let shape = seg.cell_ij.iter().fold([0u32; 2], |a, c| [a[0].max(c[0] + 1), a[1].max(c[1] + 1)]);
    SceneInfo {
        store_path: m.path.clone(),
        fingerprint: StoreFingerprint {
            path: m.path.clone(),
            format_version: m.format_version,
            ssi_header_sha256: m.ssi_header_sha256.clone(),
            shape: m.grid.shape.map(|n| n as u32),
            h_m: m.grid.h_m[0],
            nt: m.frame_times_s.len() as u32,
        },
        format_version: m.format_version,
        grid: m.grid,
        georef: m.georef.clone(),
        levels: m.levels.clone(),
        volume_finest_level: m.volume_finest_level,
        frame_times_s: m.frame_times_s.clone(),
        display: m.display.clone(),
        stats: m.stats.clone(),
        vs_range_m_s: m.vs_range_m_s,
        vp_max_m_s: m.vp_max_m_s,
        f_max_hz: m.f_max_hz,
        curvilinear: m.curvilinear,
        topography: store.topography(),
        context_summary: store.context().map(|c| c.summary()),
        context: store.context(),
        grids: Vec::new(),
        rupture: Some(RuptureSummary {
            segments: vec![SegmentSummary {
                name: seg.name.clone(),
                n_cells: seg.n_cells() as u32,
                cell_grid_shape: shape,
            }],
            n_cells: seg.n_cells() as u32,
            hypocentre_km: r.hypocentre_km,
            hypocentre_segment: r.hypocentre_segment.clone(),
            slip_max_m: r.slip_max_m,
            m0_nm: MomentPair { generator: r.m0_generator_nm, sw4: r.m0_sw4_nm },
            moment_rate_span_s: [r.moment_time_s[0], *r.moment_time_s.last().unwrap()],
        }),
    }
}

/// Everything the tests need about the synthetic scene.
pub(crate) struct Fixture {
    pub gpu: GpuContext,
    pub store: SyntheticStore,
    pub scene: SceneInfo,
    pub statics: StaticScene,
    pub renderer: Renderer,
}

impl Fixture {
    pub(crate) fn new() -> Self {
        Self::with_store(SyntheticStore::analytic())
    }

    pub(crate) fn with_store(store: SyntheticStore) -> Self {
        let scene = scene_info(&store);
        Self::with_scene(store, scene)
    }

    /// The analytic store with the scene's levels replaced by `factors` (level l has
    /// `factors[l]`): for textures built by a test at levels the store does not serve.
    pub(crate) fn with_levels(factors: &[[u32; 3]]) -> Self {
        let store = SyntheticStore::analytic();
        let mut scene = scene_info(&store);
        scene.levels = factors
            .iter()
            .enumerate()
            .map(|(l, f)| LevelInfo::of(&scene.grid, l as u8, *f))
            .collect();
        Self::with_scene(store, scene)
    }

    fn with_scene(store: SyntheticStore, scene: SceneInfo) -> Self {
        let gpu = gpu();
        let statics = StaticScene {
            luts: store.meta().luts.clone(),
            rupture: store.rupture().cloned().map(Arc::new),
        };
        let renderer = Renderer::new(&gpu, &scene, &statics);
        Fixture { gpu, store, scene, statics, renderer }
    }

    pub(crate) fn luts(&self) -> &Luts {
        &self.statics.luts
    }

    /// Store frame of `level` uploaded as a volume.
    pub(crate) fn volume(&self, level: u8, frame: usize) -> (ResidentVolume, TexFrame) {
        let f = self.store.read_grid_frame(0, level, frame).unwrap();
        (upload_frame(&self.gpu, level, frame as u32, &f), f)
    }

    /// A static field of `level` uploaded.
    pub(crate) fn static_field(&self, what: StaticField, level: u8) -> (ResidentStatic, TexFrame) {
        let f = self.store.read_grid_static(0, what, level).unwrap();
        let r = ResidentStatic::upload(&self.gpu, level, &f).unwrap();
        (r, f)
    }

    /// Renders and reads back.
    pub(crate) fn render(
        &self,
        state: &ViewState,
        camera: &Camera,
        size: [u32; 2],
        resident: &ResidentView,
    ) -> Image {
        let target = RenderTarget::new(&self.gpu, size);
        self.renderer.draw(&self.gpu, &target, &ViewInputs { state, camera, size }, resident);
        Image { w: size[0], h: size[1], rgba: target.read_rgba(&self.gpu) }
    }
}

pub(crate) fn upload_frame(
    gpu: &GpuContext,
    level: u8,
    frame: u32,
    f: &TexFrame,
) -> ResidentVolume {
    ResidentVolume::upload(gpu, level, frame, f).unwrap()
}

/// The codes and companding of a frame (panics on f16 data).
pub(crate) fn codes(f: &TexFrame) -> (&[u8], Companding) {
    match &f.buf {
        TexBuf::Codes { data, companding } => (data, *companding),
        TexBuf::F16(_) => panic!("f16 data"),
    }
}

/// Codes as f64 (for trilinear filtering on codes, as the GPU does).
pub(crate) fn codes_f64(f: &TexFrame) -> (Vec<f64>, Companding) {
    let (d, c) = codes(f);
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

/// A state with only `slices` visible and every layer off.
pub(crate) fn bare_state(scene: &SceneInfo, slices: &[(Orientation, SliceLayer)]) -> ViewState {
    let mut s = ViewState::with_sections(scene);
    s.slices = slices
        .iter()
        .enumerate()
        .map(|(n, (o, layer))| Slice {
            id: n as u32 + 1,
            orientation: *o,
            visible: true,
            layer: *layer,
            label: None,
        })
        .collect();
    s.next_slice_id = slices.len() as u32 + 1;
    s.layers = Layers {
        surface: false,
        rupture: false,
        hypocentre: false,
        isochrones: false,
        domain_box: false,
        compass: false,
        colour_bar: false,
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
