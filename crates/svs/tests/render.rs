//! Headless pixel tests of the renderer against CPU expectations ( colour
//! probes). Every expectation is computed here from the data uploaded and the
//! svs-store colour port; no checked-in images. Runs on any Vulkan adapter (NVIDIA and
//! lavapipe in the flake's two shells).
//!
//! The wavefield is `mag` as 8-bit log codes. At a node centre the expected value is
//! `Companding::decode` of the stored code (code 0: the floor colour, LUT entry 0); between
//! nodes it is `common::decode_filtered` of the trilinearly filtered code (the GPU filters
//! codes, i.e. log values).
//!
//! Tolerances (see `common::classify`): a probe is **exact** when the pixel is the LUT
//! entry the CPU port gives; at values whose s·255 + 0.5 lies within 5e-3 of an integer the
//! neighbouring entry is also accepted (**boundary**: the shader's f32 `exp` decode and the
//! CPU's f64 may round either way there). **Off by one** (±1 LUT index elsewhere) is allowed
//! only where the GPU's linear filter interpolates between texels (8-bit filter weights),
//! and each test states how many it allows.

// Tests index node arrays by loop counters on purpose (the index is the node).
#![allow(clippy::type_complexity, clippy::needless_range_loop)]

mod common;

use common::*;
use glam::DVec3;
use std::collections::HashMap;
use svs::colour::Scale;
use svs::colour::{display_spec, lut_index, vs_normaliser};
use svs::plan::plane_index_at_level;
use svs::plan::{DataKey, Face, Owner, Source};
use svs::render::{GpuTex, TexPlace, wave_normalisers};
use svs::state::SliceLayer;
use svs_store::{Axis, Companding, DisplayKind};
use svs_store::{StaticField, TexBuf, TexFrame};

/// The `[lo, hi)` sub-box of an `[i][j][k]` buffer of extents `shape`.
fn sub_box<T: Copy>(v: &[T], shape: [usize; 3], lo: [usize; 3], hi: [usize; 3]) -> Vec<T> {
    let [_, nj, nk] = shape;
    let mut out = Vec::new();
    for i in lo[0]..hi[0] {
        for j in lo[1]..hi[1] {
            out.extend_from_slice(&v[(i * nj + j) * nk + lo[2]..(i * nj + j) * nk + hi[2]]);
        }
    }
    out
}

const KPP: f64 = 0.025; // km per pixel: 8 px per 200 m texel

fn save(name: &str, img: &Image) {
    if std::env::var_os("SVS_SAVE_PNG").is_some() {
        img.save(&sample_path(name));
    }
}

/// Moves an axis-aligned camera's target so that world point `p` projects onto a pixel
/// centre (node centres then land on pixel centres everywhere in the view).
fn align(mut cam: svs::camera::Camera, size: [u32; 2], p: DVec3, kpp: f64) -> svs::camera::Camera {
    let (px, _) = cam.project(size, p.to_array());
    let (r, u, _) = cam.basis();
    let dx = px[0] - px[0].round();
    let dy = px[1] - px[1].round();
    let t = DVec3::from_array(cam.target_km) + r * (dx * kpp) - u * (dy * kpp);
    cam.target_km = t.to_array();
    cam
}

/// The expected normalised value of a node holding code `q`: 0 (the floor colour, LUT
/// entry 0) for code 0, else the normalised `Companding::decode(q)`.
fn node_s(norm: &svs::colour::Normaliser, c: &Companding, q: u8) -> f32 {
    if q == 0 { 0.0 } else { norm.apply(f64::from(c.decode(q))) }
}

/// The expected normalised value at fractional node index `f` of code data `v`: the floor
/// colour if the nearest node is code 0, else the filtered code decoded.
fn filtered_s(
    norm: &svs::colour::Normaliser,
    c: &Companding,
    v: &[f64],
    dims: [usize; 3],
    f: [f64; 3],
) -> f32 {
    let nearest = [0, 1, 2].map(|a| (f[a] + 0.5).floor().clamp(0.0, (dims[a] - 1) as f64) as usize);
    if v[at(dims, nearest)] == 0.0 {
        return 0.0;
    }
    norm.apply(decode_filtered(c, trilinear(v, dims, f)))
}

/// Whether `got` is a LUT colour between (±1 index) the colours of the texels of code data
/// `v` around fractional node index `f` (edge-clamped).
fn within_neighbours(
    lut: &svs_store::Lut,
    norm: &svs::colour::Normaliser,
    c: &Companding,
    v: &[f64],
    dims: [usize; 3],
    f: [f64; 3],
    got: [u8; 3],
) -> bool {
    let corners = |a: usize| {
        let lo = f[a].floor().clamp(0.0, (dims[a] - 1) as f64) as usize;
        [lo, (lo + 1).min(dims[a] - 1)]
    };
    let (ci, cj, ck) = (corners(0), corners(1), corners(2));
    let mut idx = Vec::new();
    for i in ci {
        for j in cj {
            for k in ck {
                // Code 0 is the floor colour, LUT entry 0.
                idx.push(lut_index(node_s(norm, c, v[at(dims, [i, j, k])] as u8)));
            }
        }
    }
    let Some(idx) = idx.into_iter().collect::<Option<Vec<u8>>>() else { return false };
    let (lo, hi) =
        (usize::from(*idx.iter().min().unwrap()), usize::from(*idx.iter().max().unwrap()));
    lut_indices_of(lut, got).iter().any(|&i| i + 1 >= lo && i <= hi + 1)
}

/// Whether level-0 fractional node (i, j) lies on the edge of the block's top face (the
/// node box), where the top-left rasterisation rule fills the pixel centre or not.
fn on_face_edge(g: &svs_store::NodeGrid, f: [f64; 2]) -> bool {
    (0..2).any(|a| f[a] <= 0.0 || f[a] >= (g.shape[a] - 1) as f64)
}

fn lut(fx: &Fixture, kind: DisplayKind) -> &svs_store::Lut {
    fx.scene.luts.get(display_spec(kind).lut)
}

/// The mean of points (world km).
fn mean(v: &[[f32; 3]]) -> DVec3 {
    v.iter().map(|p| DVec3::from_array(p.map(f64::from))).sum::<DVec3>() / v.len() as f64
}

/// Probes `img` at the node centres of layer `k` (level-0 nodes of `dims`): `s` gives a
/// node's expected normalised value (`None`: not probed).
fn probe_layer(
    tally: &mut Tally,
    img: &Image,
    cam: &svs::camera::Camera,
    g: &svs_store::NodeGrid,
    (lut, dims, k): (&svs_store::Lut, [usize; 3], usize),
    s: impl Fn([usize; 3]) -> Option<f32>,
) {
    let size = [img.w, img.h];
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            let n = [i, j, k];
            let Some(s) = s(n) else { continue };
            let got = img.at_px(node_pixel(cam, size, g.node_world_km(n)));
            tally.add(classify(lut, s, got), || format!("{n:?}: s {s} got {got:?}"));
        }
    }
}

/// Depth slices at k = 0 and 7 (inside the store's level-0 slab), drawn by the engine from a
/// view state on `fake_single` for every kind and scale: at each level-0 node centre the
/// pixel is the LUT entry of the normalised decode of the code the store holds there (the
/// peak is drawn from the level-1 peak field: filtered there, ±1 LUT index).
#[test]
fn depth_slice_probes_every_kind_and_scale() {
    let store = Counting::single();
    let scene = (**store.inner.scene()).clone();
    let frame = 20;
    let data = store.inner.read_grid_frame(0, 0, frame).unwrap();
    let peak_data = store.inner.read_grid_static(0, StaticField::PeakMag, 1).unwrap();
    let g = scene.grid;
    let dims = data.dims;
    let (q, comp) = data.buf.codes().unwrap();
    let (qp, comp_p) = peak_data.buf.codes().unwrap();
    let qp: Vec<f64> = qp.iter().map(|&q| f64::from(q)).collect();
    let size = [36 * 8 + 16, 40 * 8 + 16];
    let cam = map_camera(&scene, KPP, size);
    let mut e = engine(&store, Some(gpu()), 2, size, svs::engine::Overrides::default());
    use DisplayKind as K;
    let cases: &[(K, Option<Scale>, Option<f64>, Option<f64>)] = &[
        (K::Mag, None, None, None),
        (K::PeakMag, None, None, None),
        (K::Mag, Some(Scale::Linear), None, None),
        (K::PeakMag, Some(Scale::Linear), None, None),
        (K::Mag, Some(Scale::Log), Some(0.006), Some(1.0)),
        (K::Mag, Some(Scale::Log), Some(0.003), Some(4.0)),
    ];
    let (mut tally, mut peak) = (Tally::default(), Tally::default());
    let mut floor_probes = 0usize;
    for k in [0usize, 7] {
        for &(kind, scale, vmax, decades) in cases {
            let mut state = bare_state(&scene, &[(Axis::Z, k as u32, SliceLayer::Wave)]);
            // The block starts below the slice, which is then the nearest surface.
            state.set_cut_index(&scene, Axis::Z, svs::state::CutSide::Lo, k as u32 + 1);
            state.camera = cam.clone();
            state.display.kind = kind;
            state.display.scale = scale;
            state.display.vmax = vmax;
            state.display.decades = decades;
            state.set_frame(&scene, frame as u32);
            e.state = state;
            let img = e.screenshot(size, false);
            save(&format!("probe_depth_k{k}_{kind:?}_{scale:?}.png"), &img);
            let (norm, _) = wave_normalisers(&scene, &e.state);
            let lut = scene.luts.get(display_spec(kind).lut);
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    let n = [i, j, k];
                    let got = img.at_px(node_pixel(&cam, size, g.node_world_km(n)));
                    if kind == K::PeakMag {
                        // Level-1 node n sits at level-0 coordinate 2n + 1/2 in i and j.
                        let f = [(i as f64 - 0.5) / 2.0, (j as f64 - 0.5) / 2.0, k as f64];
                        let s = filtered_s(&norm, &comp_p, &qp, peak_data.dims, f);
                        let what = || format!("{scale:?} node {n:?}: s {s} got {got:?}");
                        // Filter precision differs by adapter (8-bit weights on llvmpipe), so
                        // beyond ±1 LUT index the law is only that a filtered value lies within
                        // the range of the texels around it (±1 index).
                        let p = match classify(lut, s, got) {
                            Probe::Wrong
                                if within_neighbours(
                                    lut,
                                    &norm,
                                    &comp_p,
                                    &qp,
                                    peak_data.dims,
                                    f,
                                    got,
                                ) =>
                            {
                                Probe::OffByOne
                            }
                            p => p,
                        };
                        peak.add(p, what);
                        continue;
                    }
                    let code = q[at(dims, n)];
                    floor_probes += usize::from(code == 0);
                    let s = node_s(&norm, &comp, code);
                    tally.add(classify(lut, s, got), || {
                        format!(
                            "{kind:?} {scale:?} node {n:?}: code {code} s {s} got {got:?} = LUT {:?}",
                            lut_indices_of(lut, got)
                        )
                    });
                }
            }
        }
    }
    eprintln!("{floor_probes} probes of code 0");
    tally.check("depth-slice probes (L0 codes)", 0);
    peak.check("depth-slice probes (L1 peak, filtered)", peak.total());
}

/// A depth cut samples the grid that owns its depth: on `fake_multigrid`, 0.99 km shows
/// grid 0's last layer (its level 1, the interface at 1 km is grid 0's) and 1.01 km grid
/// 1's first layer, each probed at its own texel centres against the store's codes.
#[test]
fn a_depth_cut_samples_the_grid_that_owns_its_depth() {
    let store = Counting::of(multigrid_store());
    let scene = (**store.inner.scene()).clone();
    let frame = 3;
    let size = [37 * 8 + 16, 41 * 8 + 16];
    let cam = map_camera(&scene, KPP, size);
    let mut e = engine(&store, Some(gpu()), 2, size, svs::engine::Overrides::default());
    let g0 = scene.grids[0].grid;
    let mut tally = Tally::default();
    // (cut km, grid, level, layer of that grid's volume, world km of a texel centre (i, j)).
    let texel_g0 = |i: usize, j: usize| {
        (g0.node_world_km([2 * i, 2 * j, 0]) + g0.node_world_km([2 * i + 1, 2 * j + 1, 0])) / 2.0
    };
    let g1 = scene.grids[1].grid;
    let texel_g1 = |i: usize, j: usize| g1.node_world_km([i, j, 0]);
    let cases: [(f64, u8, u8, usize, &dyn Fn(usize, usize) -> DVec3); 2] = [
        (0.99, 0, 1, scene.grids[0].layer_depth_m.len() - 1, &texel_g0),
        (1.01, 1, 0, 0, &texel_g1),
    ];
    for (km, grid, level, layer, texel) in cases {
        let mut state = bare_state(&scene, &[]);
        state.display.relief_shading = 0.0;
        state.set_cut(&scene, Axis::Z, svs::state::CutSide::Lo, km);
        state.camera = cam.clone();
        state.set_frame(&scene, frame as u32);
        e.state = state;
        let img = e.screenshot(size, false);
        save(&format!("depth_cut_{km}.png"), &img);
        let (norm, _) = wave_normalisers(&scene, &e.state);
        let lut = scene.luts.get(display_spec(e.state.display.kind).lut);
        let data = store.inner.read_grid_frame(grid, level, frame).unwrap();
        let (codes, c) = data.buf.codes().unwrap();
        let dims = data.dims;
        for i in 1..dims[0] - 1 {
            for j in 1..dims[1] - 1 {
                let mut p = texel(i, j);
                p.z = -km;
                let got = img.at_px(node_pixel(&cam, size, p));
                let s = node_s(&norm, &c, codes[at(dims, [i, j, layer])]);
                tally.add(classify(lut, s, got), || {
                    format!("{km} km, grid {grid} [{i}, {j}]: s {s} got {got:?}")
                });
            }
        }
    }
    tally.check("depth-cut owner probes", 0);
}
/// Position along a scan line where the LUT index crosses `threshold` between two
/// adjacent LUT-coloured pixels: returns t with the crossing between t − 1 and t.
fn crossing(
    img: &Image,
    lut: &svs_store::Lut,
    along_x: bool,
    line: i64,
    threshold: usize,
) -> Option<i64> {
    let n = if along_x { img.w } else { img.h } as i64;
    let idx = |t: i64| {
        let rgb = if along_x { img.rgb(t, line) } else { img.rgb(line, t) };
        lut_indices_of(lut, rgb).first().copied()
    };
    (1..n).find(|&t| match (idx(t - 1), idx(t)) {
        (Some(a), Some(b)) => (a < threshold) != (b < threshold),
        _ => false,
    })
}

#[test]
fn step_feature_lands_on_the_same_pixel_at_every_level() {
    // A step between codes LO and HI at level-0 nodes 15 | 16 along one axis: a block
    // boundary at every factor used here, so every level's linearly filtered code crosses
    // the mid code at the same world position (15.5 h from the origin) iff the level origin
    // offset (f − 1)·h/2 is applied. Without it level L would cross (f − 1)·4 px away.
    // The display is log with vmax = vclip and decades = span, so s = (q − 1)/254 is linear
    // in the code.
    const LEVELS: [[u32; 3]; 5] = [[1, 1, 1], [2, 2, 1], [2, 2, 2], [4, 4, 2], [8, 8, 4]];
    const LO: u8 = 60;
    const HI: u8 = 200;
    let fx = Fixture::with_levels(&LEVELS);
    let g = fx.scene.grid;
    let comp = Companding::standard(0.01, 0.02).unwrap();
    let lut = lut(&fx, DisplayKind::Mag);
    let mid_code = f64::from(u16::from(LO) + u16::from(HI)) / 2.0;
    let threshold = usize::from(lut_index(((mid_code - 1.0) / comp.steps()) as f32).unwrap());
    for axis in [Axis::Y, Axis::X, Axis::Z] {
        let a = axis.index();
        // Depth slice seen from above for steps in i or j; an E–W section from the south
        // for the step in k.
        let (orientation, cam_base, along_x, size) = match axis {
            Axis::Z => (
                (Axis::X, 20),
                ortho_camera(g.node_world_km([20, 18, 10]), 180.0, 0.0, KPP, [304, 176]),
                false,
                [304u32, 176u32],
            ),
            _ => {
                ((Axis::Z, 4), map_camera(&fx.scene, KPP, [304, 336]), axis == Axis::Y, [304, 336])
            }
        };
        let cam = align(cam_base, size, g.node_world_km([20, 18, 10]), KPP);
        let mut state = bare_state(&fx.scene, &[(orientation.0, orientation.1, SliceLayer::Wave)]);
        state.display.kind = DisplayKind::Mag;
        state.display.scale = Some(Scale::Log);
        state.display.vmax = Some(comp.vclip);
        state.display.decades = Some(comp.span());
        // The expected crossing: the projected mid-point.
        let mut mid = g.node_world_km_f64([20.0, 18.0, 10.0]);
        let mut f = [20.0, 18.0, 10.0];
        f[a] = 15.5;
        let m = g.node_world_km_f64(f);
        match axis {
            Axis::Y => mid.x = m.x,
            Axis::X => mid.y = m.y,
            Axis::Z => mid.z = m.z,
        }
        let (mpx, _) = cam.project(size, mid.to_array());
        let mut found = Vec::new();
        for (level, factors) in LEVELS.iter().enumerate() {
            let dims = g.level_grid(*factors).shape;
            let fa = factors[a] as usize;
            // The slice at `level`: its plane below the coarsest level, else the coarsest
            // volume; the test's step data for that key (a plane: extent 1 along its normal).
            let plan =
                fx.slices_plan(&state, &cam, size).with_levels(&fx.scene, &|_| level as u8, None);
            let textures: HashMap<DataKey, GpuTex> = (plan.keys(plan.frame).into_iter())
                .filter(|k| usize::from(k.level) == level)
                .map(|k| {
                    let mut d = dims;
                    if let Source::Plane { axis: normal, .. } = k.source {
                        d[normal.index()] = 1;
                    }
                    let t = codes_frame(d, comp, |n| if n[a] * fa <= 15 { LO } else { HI });
                    (k, fx.upload(&k, &t))
                })
                .collect();
            assert_eq!(textures.len(), 1, "L{level}: {:?}", plan.keys(plan.frame));
            let img = fx.draw(&state, &cam, size, &plan, &textures);
            save(&format!("step_{axis:?}_L{level}.png"), &img);
            // Scan through the projected centre of the view, across the step. For a step
            // in k (section rows) the code rises with depth, i.e. downwards on screen; for
            // i it rises southwards (down), for j eastwards (right).
            let line = if along_x { (size[1] / 2) as i64 } else { (size[0] / 2) as i64 };
            let t = crossing(&img, lut, along_x, line, threshold).expect("a crossing");
            found.push(t);
        }
        let want = if along_x { mpx[0] } else { mpx[1] };
        eprintln!("{axis:?} step: crossing at {found:?} (levels {LEVELS:?}); mid-point {want}");
        // The crossing lies between pixels t − 1 and t: estimate t − 1/2 (±1/2).
        for (level, &t) in found.iter().enumerate() {
            assert!(
                (t as f64 - 0.5 - want).abs() <= 1.0,
                "{axis:?} L{level}: crossing at {t}, mid-point projects to {want}"
            );
        }
        assert!(found.iter().max().unwrap() - found.iter().min().unwrap() <= 1, "{found:?}");
    }
}

/// A slice on every axis through the level-0 volume, through each stored level's plane
/// (the plan requests one where the level is not the scene's coarsest) and through the
/// coarsest volume alone (the fallback), each probed at its own node centres, sections
/// from both sides. A mirrored section, or a renderer without the (f − 1)·h/2 level
/// offset, would not match.
#[test]
fn node_centres_of_every_source_on_every_axis() {
    let fx = Fixture::new();
    let (fx0, fxp) = (Fixture::level0_only(), Fixture::with_unserved_level());
    let frame = 20;
    let g = fx.scene.grid;
    let lut = lut(&fx, DisplayKind::Mag);
    let coarsest = fx.scene.levels.len() - 1;
    assert!(coarsest >= 1, "the fixture has a level 1");
    // (normal axis, level-0 index, yaw, pitch, viewport): a map view of a depth slice, E–W
    // sections (constant world Y) from the south and north, N–S ones from the east and west.
    let views: [(Axis, usize, f64, f64, [u32; 2]); 5] = [
        (Axis::Z, 6, 180.0, 90.0, [304, 336]),
        (Axis::X, 20, 180.0, 0.0, [328, 176]),
        (Axis::X, 20, 0.0, 0.0, [328, 176]),
        (Axis::Y, 10, 90.0, 0.0, [328, 176]),
        (Axis::Y, 10, 270.0, 0.0, [328, 176]),
    ];
    for (axis, index, yaw, pitch, size) in views {
        let a = axis.index();
        let [u, w] = [[1, 2], [0, 2], [0, 1]][a];
        let mut centre = [20, 18, 10];
        centre[a] = index;
        let p = g.node_world_km(centre);
        let cam = align(ortho_camera(p, yaw, pitch, KPP, size), size, p, KPP);
        let mut state = bare_state(&fx.scene, &[(axis, index as u32, SliceLayer::Wave)]);
        state.set_frame(&fx.scene, frame as u32);
        let (norm, _) = wave_normalisers(&fx.scene, &state);
        // (name, image, factors, data, the slice's index along the normal in the data)
        let mut sources = vec![(
            "volume L0".to_owned(),
            fx0.render(&state, &cam, size, all),
            [1; 3],
            fx.volume(0, frame),
            index as f64,
        )];
        for level in 0..=coarsest as u8 {
            let f = fx.scene.levels[usize::from(level)].factors;
            let li = plane_index_at_level(&g, &g.level_grid(f), axis, index);
            let t = fx.store.read_grid_plane(0, axis, li, frame, level, None).unwrap();
            let plan =
                fxp.slices_plan(&state, &cam, size).with_levels(&fxp.scene, &|_| level, None);
            let want = Source::Plane { axis, index: li as u32, crop: None };
            assert!(plan.pieces.iter().all(|p| p.request.is_some_and(|k| k.source == want)));
            let img =
                fxp.draw(&state, &cam, size, &plan, &fxp.textures(&plan, |k| k.level == level));
            sources.push((format!("plane L{level} @{li}"), img, f, t, 0.0));
        }
        // The coarsest volume where the slice lies on its layers (between them the 8-bit
        // filter weights of some adapters put many probes one LUT entry off).
        let f = fx.scene.levels[coarsest].factors;
        if f[a] == 1 {
            let (img, t) =
                (fx.render(&state, &cam, size, volumes), fx.volume(coarsest as u8, frame));
            sources.push((format!("volume L{coarsest}"), img, f, t, index as f64));
        }
        for (name, img, f, t, normal) in sources {
            save(&format!("node_centres_{axis:?}_yaw{yaw}_{name}.png"), &img);
            let (codes, c) = t.buf.codes().unwrap();
            let v: Vec<f64> = codes.iter().map(|&q| f64::from(q)).collect();
            let dims = t.dims;
            // At level node (m, k) on the slice, shifted by `d` level nodes.
            let sample = |m: usize, k: usize, d: [f64; 3]| {
                let mut n = [0.0; 3];
                (n[a], n[u], n[w]) = (normal, m as f64, k as f64);
                let n = [0, 1, 2].map(|x| n[x] + d[x]);
                if n.iter().all(|x| x.fract() == 0.0) {
                    node_s(&norm, &c, v[at(dims, n.map(|x| x as usize))] as u8)
                } else {
                    filtered_s(&norm, &c, &v, dims, n)
                }
            };
            // What a renderer without the level offset would sample.
            let shift = f.map(|f| (f64::from(f) - 1.0) / (2.0 * f64::from(f)));
            let mut tally = Tally::default();
            let (mut mirrored, mut unshifted) = (0, 0);
            for m in 0..dims[u] {
                for k in 0..dims[w] {
                    let mut f0 = [index as f64; 3];
                    for (ax, ix) in [(u, m), (w, k)] {
                        let fa = f64::from(f[ax]);
                        f0[ax] = ix as f64 * fa + (fa - 1.0) / 2.0;
                    }
                    let got = img.at_px(node_pixel(&cam, size, g.node_world_km_f64(f0)));
                    let s = sample(m, k, [0.0; 3]);
                    tally.add(classify(lut, s, got), || format!("({m}, {k}): s {s} got {got:?}"));
                    let mm = dims[u] - 1 - m;
                    let exact = |s: f32| classify(lut, s, got) == Probe::Exact;
                    mirrored += usize::from(mm != m && exact(sample(mm, k, [0.0; 3])));
                    unshifted += usize::from(exact(sample(m, k, shift)));
                }
            }
            tally.check(&format!("{axis:?} slice from yaw {yaw} ({name}, factors {f:?})"), 0);
            assert!(mirrored < tally.total() / 4, "{name}: mirror matches {mirrored}");
            if f != [1; 3] {
                assert!(
                    unshifted < tally.total() / 2,
                    "{name}: {unshifted} match without the offset"
                );
            }
        }
    }
}

#[test]
fn rupture_slip_before_during_after() {
    let fx = Fixture::new();
    let r = fx.scene.rupture.clone().unwrap();
    let seg = &r.segments[0];
    let lut = &fx.scene.luts.slip;
    // The fault normal (strike 59°, dip 60°): (sin δ cos φ, −sin δ sin φ, cos δ).
    let (sp, cp) = 59f64.to_radians().sin_cos();
    let (sd, cd) = 60f64.to_radians().sin_cos();
    let n = DVec3::new(sd * cp, -(sd * sp), cd);
    let centre = mean(&seg.quad_vertices_km);
    let size = [400u32, 300u32];
    let cam =
        ortho_camera(centre, n.x.atan2(n.y).to_degrees(), n.z.asin().to_degrees(), 0.01, size);
    let onsets: Vec<f64> = seg.onset_s.iter().map(|&o| f64::from(o)).collect();
    let first = onsets.iter().copied().fold(f64::MAX, f64::min);
    let last = onsets.iter().copied().fold(f64::MIN, f64::max);
    let mid = 0.5 * (first + last);
    let slip_max = r.slip_max_m;
    let mut seen_grey = [0usize; 3];
    for (case, t) in [(0usize, first - 0.05), (1, mid), (2, 50.0)] {
        let mut state = bare_state(&fx.scene, &[]);
        state.layers.rupture = true;
        state.time_s = t;
        let img = fx.render(&state, &cam, size, none);
        save(&format!("rupture_t{t:.2}.png"), &img);
        let mut tally = Tally::default();
        for cell in 0..seg.n_cells() {
            let cc = mean(&seg.quad_vertices_km[4 * cell..4 * cell + 4]);
            let (px, vis) = cam.project(size, cc.to_array());
            assert!(vis);
            let got = img.at_px(px);
            if onsets[cell] > t {
                seen_grey[case] += 1;
                if got == [60, 60, 60] {
                    tally.exact += 1;
                } else {
                    tally.wrong.push(format!("t {t} cell {cell}: not yet ruptured but {got:?}"));
                }
            } else {
                let slip = f64::from(seg.slip_so_far(&r.slip_time_s, cell, t));
                let s = (slip / slip_max) as f32;
                tally.add(classify(lut, s, got), || {
                    format!("t {t} cell {cell}: slip {slip} got {got:?}")
                });
            }
        }
        tally.check(&format!("rupture at t = {t:.3} s"), 0);
    }
    assert_eq!(seen_grey[0], seg.n_cells(), "before: all cells grey");
    assert!(seen_grey[1] > 0 && seen_grey[1] < seg.n_cells(), "during: some grey");
    assert_eq!(seen_grey[2], 0, "after: none grey");
    // After the history: the last slip frame.
    let cell = 7;
    let last_row = seg.slip_m[(r.slip_time_s.len() - 1) * seg.n_cells() + cell];
    assert_eq!(seg.slip_so_far(&r.slip_time_s, cell, 50.0), last_row);
}

#[test]
fn markers_follow_the_camera_projection() {
    // Perspective with vertical exaggeration 2: the GPU's projection of the hypocentre must agree
    // with svs-store's `Camera::project` (the same matrices; the shader exaggerates Z).
    let fx = Fixture::new();
    let mut state = bare_state(&fx.scene, &[]);
    state.set_frame(&fx.scene, 10);
    // Markers are depth-tested, so no slice may hide them here.
    state.layers.hypocentre = true;
    let mut cam = state.camera.clone();
    cam.vertical_exaggeration = 2.0;
    let size = [800u32, 500u32];
    let img = fx.render(&state, &cam, size, all);
    save("markers_perspective_ve2.png", &img);
    let (px, vis) = cam.project(size, fx.scene.rupture.as_ref().unwrap().hypocentre_km);
    assert!(vis);
    assert_eq!(img.at_px(px), svs::render::HYPOCENTRE_RGB, "hypocentre star");
}

#[test]
fn code_zero_draws_the_floor_colour() {
    // Level 0 only: the slice samples the level-0 volume, given here with code 0 nodes.
    let fx = Fixture::level0_only();
    let g = fx.scene.grid;
    let frame = 20;
    let data = fx.volume(0, frame);
    // Level 0 is a slab: its own nk, not the grid's.
    let dims = data.dims;
    let (q, comp) = data.buf.codes().unwrap();
    // Code 0 ("below the floor") at a block of nodes.
    let floor_nodes = |n: [usize; 3]| (10..14).contains(&n[0]) && (8..12).contains(&n[1]);
    let with_floor =
        codes_frame(dims, comp, |n| if floor_nodes(n) { 0 } else { q[at(dims, n)].max(1) });
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let k = 3;
    // Linear scale: s = 0 (LUT entry 0) only at the floor, so the floor colour is
    // distinguishable from the neighbours' values.
    let mut state = bare_state(&fx.scene, &[(Axis::Z, k as u32, SliceLayer::Wave)]);
    state.display.scale = Some(Scale::Linear);
    state.set_frame(&fx.scene, frame as u32);
    let (norm, _) = wave_normalisers(&fx.scene, &state);
    let lut = lut(&fx, state.display.kind);
    let plan = fx.slices_plan(&state, &cam, size);
    let textures = plan.volumes.iter().map(|k| (*k, fx.upload(k, &with_floor))).collect();
    let img = fx.draw(&state, &cam, size, &plan, &textures);
    save("floor.png", &img);
    let coded = with_floor.buf.codes().unwrap().0;
    let mut tally = Tally::default();
    let mut floor = 0;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            let n = [i, j, k];
            let got = img.at_px(node_pixel(&cam, size, g.node_world_km(n)));
            if floor_nodes(n) {
                assert_eq!(got, lut.rgb[0], "code-0 node {n:?}");
                floor += 1;
            } else {
                // Neighbours of floor nodes included: at their own centre the nearest
                // texel is themselves and the filtered code is their own.
                let s = node_s(&norm, &comp, coded[at(dims, n)]);
                tally.add(classify(lut, s, got), || format!("{n:?}: s {s} got {got:?}"));
            }
        }
    }
    eprintln!("code-0 nodes drawn in the floor colour: {floor}");
    tally.check("nodes away from the floor block", 0);
}

#[test]
fn vs_and_wave_over_vs() {
    // Level 0 only: the slices sample the level-0 volume, Vs and peak fields.
    let fx = Fixture::level0_only();
    let g = fx.scene.grid;
    let frame = 25;
    let data = fx.volume(0, frame);
    let peak_data = fx.static_field(StaticField::PeakMag, 0);
    let vs_data = fx.static_field(StaticField::Vs, 0);
    let dims = data.dims;
    let TexBuf::F16(vsv) = &vs_data.buf else { panic!("f16 Vs") };
    let vsv: Vec<f64> = vsv.iter().map(|x| f64::from(x.to_f32())).collect();
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let [p1, p99] = fx.scene.vs_range_m_s.unwrap();
    let vs_norm = vs_normaliser(p1, p99).unwrap();
    let k = 2;
    for (kind, opacity) in
        [(DisplayKind::Mag, 0.8f32), (DisplayKind::Mag, 1.0), (DisplayKind::PeakMag, 0.5)]
    {
        let (q, comp) =
            (if kind == DisplayKind::PeakMag { &peak_data } else { &data }).buf.codes().unwrap();
        for layer in [SliceLayer::Vs, SliceLayer::WaveOverVs { wave_opacity: opacity }] {
            let mut state = bare_state(&fx.scene, &[(Axis::Z, k, layer)]);
            state.display.kind = kind;
            state.set_frame(&fx.scene, frame as u32);
            let (norm, _) = wave_normalisers(&fx.scene, &state);
            let img = fx.render(&state, &cam, size, all);
            save(&format!("vs_{kind:?}_{layer:?}.png"), &img);
            let mut tally = Tally::default();
            let mut max_diff = 0i32;
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    let n = [i, j, k as usize];
                    let got = img.at_px(node_pixel(&cam, size, g.node_world_km(n)));
                    let o = at(dims, n);
                    let svs = vs_norm.apply(vsv[o]);
                    match layer {
                        SliceLayer::Vs => {
                            tally.add(classify(&fx.scene.luts.vs, svs, got), || {
                                format!("Vs {n:?} s {svs} got {got:?}")
                            });
                        }
                        _ => {
                            // mix(vs, wave, opacity·s) per channel (the floor: s = 0).
                            let s = node_s(&norm, &comp, q[o]);
                            let a = (f64::from(opacity) * f64::from(s)).clamp(0.0, 1.0);
                            let vc = fx.scene.luts.vs.rgb[usize::from(lut_index(svs).unwrap())];
                            let wc = lut(&fx, kind).rgb[usize::from(lut_index(s).unwrap())];
                            for ch in 0..3 {
                                let want =
                                    f64::from(vc[ch]) + (f64::from(wc[ch]) - f64::from(vc[ch])) * a;
                                let d = (f64::from(got[ch]) - want).abs();
                                // Either neighbouring LUT entry may be picked at a rounding
                                // boundary; then the blend moves by up to one LUT step.
                                if d > 1.0 {
                                    let near = |s: f32| {
                                        let x = f64::from(s) * 255.0 + 0.5;
                                        let fr = x - x.floor();
                                        fr < BOUNDARY || fr > 1.0 - BOUNDARY
                                    };
                                    assert!(
                                        near(s) || near(svs),
                                        "{kind:?} {n:?} ch {ch}: got {} want {want:.2}",
                                        got[ch]
                                    );
                                }
                                max_diff = max_diff.max(d.round() as i32);
                            }
                            tally.exact += 1;
                        }
                    }
                }
            }
            tally.check(&format!("{kind:?} {layer:?}"), 0);
            if !matches!(layer, SliceLayer::Vs) {
                eprintln!("  wave over Vs: max channel difference {max_diff}/255");
            }
        }
    }
}
#[test]
fn surface_uses_its_own_range_at_every_level_and_hides_under_a_top_depth_slice() {
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let frame = 20;
    let data = fx.volume(0, frame);
    let (qv, cv) = data.buf.codes().unwrap();
    let dims = data.dims;
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let kind = DisplayKind::Mag;
    let lut = lut(&fx, kind);
    // The surface is the block's top face.
    let mut state = bare_state(&fx.scene, &[]);
    state.layers.surface = true;
    state.set_frame(&fx.scene, frame as u32);
    state.display.vmax = Some(0.002); // the volume's range: the surface must ignore it
    let (vol_norm, surf_norm) = wave_normalisers(&fx.scene, &state);
    assert_ne!(vol_norm.vmax, surf_norm.vmax);
    // Without a surface texture the surface samples the (coarsest) volume's top layer:
    // with level 0 the only level, the level-0 volume.
    let fx0 = Fixture::level0_only();
    let plan = fx0.block_plan(&state, &cam, size);
    let img = fx0.draw(&state, &cam, size, &plan, &fx0.textures(&plan, volumes));
    save("surface_volume.png", &img);
    let mut tally = Tally::default();
    probe_layer(&mut tally, &img, &cam, &g, (lut, dims, 0), |n| {
        let edge = on_face_edge(&g, [n[0] as f64, n[1] as f64]);
        (!edge).then(|| node_s(&surf_norm, &cv, qv[at(dims, n)]))
    });
    tally.check("surface from the volume", 0);
    // The surface pyramid (factors [fi, fj, 1]), probed at its level node centres.
    for level in 0..fx.scene.levels.len() as u8 {
        let [fi, fj, _] = fx.scene.levels[usize::from(level)].factors;
        let surf = fx.store.read_surface(frame, level, None).unwrap();
        let sd = surf.dims;
        assert_eq!(sd, [g.shape[0].div_ceil(fi as usize), g.shape[1].div_ceil(fj as usize), 1]);
        let (qs, cs) = surf.buf.codes().unwrap();
        let plan = fx.block_plan(&state, &cam, size).with_levels(&fx.scene, &|_| level, None);
        let surface = |k: &DataKey| matches!(k.source, Source::Surface { crop: None });
        let img = fx.draw(&state, &cam, size, &plan, &fx.textures(&plan, surface));
        save(&format!("surface_L{level}.png"), &img);
        let mut tally = Tally::default();
        for i in 0..sd[0] {
            for j in 0..sd[1] {
                let c = |m: usize, f: u32| m as f64 * f64::from(f) + (f64::from(f) - 1.0) / 2.0;
                if on_face_edge(&g, [c(i, fi), c(j, fj)]) {
                    continue;
                }
                let p = g.node_world_km_f64([c(i, fi), c(j, fj), 0.0]);
                let got = img.at_px(node_pixel(&cam, size, p));
                let s = node_s(&surf_norm, &cs, qs[at(sd, [i, j, 0])]);
                tally.add(classify(lut, s, got), || {
                    format!("L{level} ({i}, {j}): s {s} got {got:?}")
                });
            }
        }
        tally.check(&format!("surface texture L{level}"), 0);
    }
    // A visible depth slice at k = 0 replaces the surface (and uses the volume's range):
    // the block cut along i so that it does not hide the slice.
    let mut top = bare_state(&fx.scene, &[(Axis::Z, 0, SliceLayer::Wave)]);
    top.layers.surface = true;
    top.set_frame(&fx.scene, frame as u32);
    top.display.vmax = Some(0.002);
    cut_at(&fx.scene, &mut top, 0, 1, g.shape[0] as u32 - 2);
    let plan = fx.block_plan(&top, &cam, size);
    assert!(plan.pieces.iter().all(|p| !p.surface), "the surface is drawn");
    let img = fx.draw(&top, &cam, size, &plan, &fx.textures(&plan, all));
    let mut tally = Tally::default();
    probe_layer(&mut tally, &img, &cam, &g, (lut, dims, 0), |n| {
        Some(node_s(&vol_norm, &cv, qv[at(dims, n)]))
    });
    tally.check("depth slice at k = 0 over the surface", 0);
}

/// Markers are depth-tested. The hypocentre under the top face draws in the
/// occluded style (no pixel of its inner star in the full colour, but its outline is
/// there); with the face below it (a cut past the hypocentre) it draws normally, also on the
/// relief.
#[test]
fn markers_behind_surfaces_draw_in_the_occluded_style() {
    for hill in [false, true] {
        let fx = if hill {
            // The hill scene carrying `fake_single`'s rupture (same origin and lateral
            // extent; `fake_multigrid` has none).
            let mut scene = (**multigrid_store().scene()).clone();
            scene.rupture = single_store().scene().rupture.clone();
            Fixture::with_scene(multigrid_store(), scene)
        } else {
            Fixture::new()
        };
        let g = fx.scene.grid;
        let hypo = fx.scene.rupture.as_ref().unwrap().hypocentre_km;
        let kh = ((-hypo[2] * 1000.0 - g.origin_m[2]) / g.h_m[2]).floor() as u32;
        assert!(kh >= 2 && (kh as usize) + 3 < g.shape[2], "hypocentre layer {kh}");
        let size = [304u32, 336u32];
        let mut cam = map_camera(&fx.scene, KPP, size);
        cam.yaw_deg = 200.0;
        cam.pitch_deg = 60.0;
        let star = |k: u32| {
            let mut state = bare_state(&fx.scene, &[(Axis::Z, k, SliceLayer::Relief)]);
            state.layers.hypocentre = true;
            let img = fx.render(&state, &cam, size, none);
            save(&format!("markers_occlusion_k{k}_hill{hill}.png"), &img);
            // The hypocentre's position as drawn (lifted with the relief).
            let shown = match &fx.scene.topography {
                Some(t) => [hypo[0], hypo[1], hypo[2] + t.source_lift_km(DVec3::from_array(hypo))],
                None => hypo,
            };
            let (c, vis) = cam.project(size, shown);
            assert!(vis);
            let (mut inner_full, mut ring_full) = (0, 0);
            for dy in -9i64..=9 {
                for dx in -9i64..=9 {
                    let r = ((dx * dx + dy * dy) as f64).sqrt();
                    let px = img.rgb(c[0].round() as i64 + dx, c[1].round() as i64 + dy);
                    if px == svs::render::HYPOCENTRE_RGB {
                        if r <= 1.0 { inner_full += 1 } else { ring_full += 1 }
                    }
                }
            }
            (inner_full, ring_full)
        };
        let (inner, ring) = star(0);
        assert!(inner == 0 && ring > 0, "hill {hill}: hidden star inner {inner}, ring {ring}");
        let (inner, _) = star(kh + 2);
        assert!(inner == 5, "hill {hill}: exposed star inner {inner}");
    }
}

/// The block's top face and its i = last side face share their edge without a crack (no
/// background pixel on it, nor one above or below), at VE 1 and 3: on the flat store a
/// level-1 side plane (the store's level 1 then not its coarsest) meets the level-0
/// surface, on the hill the relief faces meet; both are clipped to the same level-0 node
/// box and displaced alike.
#[test]
fn top_and_side_faces_share_their_edge_without_cracks() {
    for hill in [false, true] {
        let fx = if hill { Fixture::multigrid() } else { Fixture::with_unserved_level() };
        let g = fx.scene.grid;
        let last = g.shape.map(|n| n - 1);
        let (lo, hi) = (g.node_world_km([0, 0, 0]), g.node_world_km(last));
        let bx = [lo.min(hi).to_array(), lo.max(hi).to_array()];
        let mut state = bare_state(&fx.scene, &[]);
        if hill {
            state.display.face_layer = SliceLayer::Relief;
            state.display.relief_shading = 0.0;
        } else {
            state.layers.surface = true;
            state.set_frame(&fx.scene, 20);
        }
        let size = [512u32, 400];
        let centre = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
        for (yaw, pitch, ve) in [(0.0, 30.0, 1.0), (20.0, 35.0, 3.0), (-35.0, 20.0, 3.0)] {
            let mut cam = ortho_camera(centre, yaw, pitch, 0.03, size);
            cam.vertical_exaggeration = ve;
            let mut plan = fx.block_plan(&state, &cam, size);
            assert_eq!(plan.block, Some(bx));
            if !hill {
                plan = plan.with_levels(&fx.scene, &|p| if p.surface { 0 } else { 1 }, None);
                let f = fx.scene.levels[1].factors;
                assert!(f[0] > 1, "the fixture's level 1 is coarser along i");
                let li = plane_index_at_level(&g, &g.level_grid(f), Axis::X, last[0]) as u32;
                let side = Source::Plane { axis: Axis::X, index: li, crop: None };
                assert!(plan.pieces.iter().any(|p| p.request.is_some_and(|k| k.source == side)));
                assert!(plan.pieces.iter().any(|p| p.surface));
            }
            let img = fx.draw(&state, &cam, size, &plan, &fx.textures(&plan, |k| k.level < 2));
            save(&format!("edge_hill{hill}_yaw{yaw}_ve{ve}.png"), &img);
            let mut checked = 0;
            // The edge, its two ends (box corners, where background is adjacent) excluded.
            for s in 8..393 {
                let x = bx[0][0] + (bx[1][0] - bx[0][0]) * f64::from(s) / 400.0;
                let p = DVec3::new(x, bx[1][1], bx[1][2]);
                let p = fx.scene.topography.as_ref().map_or(p, |t| t.displace_km(p));
                let (px, vis) = cam.project(size, p.to_array());
                if !vis {
                    continue;
                }
                let (cx, cy) = ((px[0] + 0.5).floor() as i64, (px[1] + 0.5).floor() as i64);
                for dy in -1..=1 {
                    let c = img.rgb(cx, cy + dy);
                    let what =
                        format!("hill {hill} yaw {yaw} VE {ve}: background at ({cx}, {})", cy + dy);
                    assert_ne!(c, svs::render::BACKGROUND_RGB, "{what}");
                }
                checked += 1;
            }
            assert!(checked > 300, "{checked}");
        }
    }
}

/// Regression (NVIDIA): a block one node deep in k with many i rows (a surface frame) was
/// once uploaded as ni slices of a one-texel-wide image, which the driver padded to
/// hundreds of MB at production scale. The memory the device allocates for a 2048 × 64
/// surface frame stays near its ni·nj bytes.
#[test]
fn k_thin_blocks_use_the_ij_layout() {
    let gpu = gpu();
    let t = single_store().read_surface(0, 0, None).unwrap();
    let (_, companding) = t.buf.codes().unwrap();
    let (ni, nj) = (2048usize, 64usize);
    let frame =
        TexFrame { dims: [ni, nj, 1], buf: TexBuf::Codes { data: vec![1; ni * nj], companding } };
    // An offset no other test uses names the allocation.
    let place = TexPlace::Surface { level: 0, offset: [977, 331] };
    let _tex = GpuTex::wave(&gpu, place, &frame).unwrap();
    let report = gpu.device.generate_allocator_report().expect("allocator report");
    let name = format!("svs {place:?}");
    let sizes: Vec<u64> =
        report.allocations.iter().filter(|a| a.name.contains(&name)).map(|a| a.size).collect();
    assert!(!sizes.is_empty(), "no allocation named {name:?}");
    let want = (ni * nj) as u64;
    for s in sizes {
        assert!(s <= 4 * want + (1 << 16), "{s} bytes for a {ni} × {nj} × 1 frame");
    }
}

/// A cropped surface frame (and a cropped depth plane) is drawn where its texels
/// are, exactly as the whole frame there; the rest of the face from the coarse volume, as
/// without the frame; and no pixel of the face is left blank.
#[test]
fn cropped_textures_draw_in_place_with_the_coarse_volume_around_them() {
    use svs::render::BACKGROUND_RGB;
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let frame = 20;
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let crop = [[8, 24], [12, 28]];
    for depth_plane in [false, true] {
        let mut state = if depth_plane {
            bare_state(&fx.scene, &[(Axis::Z, 0, SliceLayer::Wave)])
        } else {
            bare_state(&fx.scene, &[])
        };
        state.layers.surface = !depth_plane;
        state.set_frame(&fx.scene, frame as u32);
        let whole_t = if depth_plane {
            fx.store.read_grid_plane(0, Axis::Z, 0, frame, 0, None).unwrap()
        } else {
            fx.store.read_surface(frame, 0, None).unwrap()
        };
        let (codes, companding) = whole_t.buf.codes().unwrap();
        let c = crop.map(|r| r.map(|x| x as usize));
        let (lo, hi) = ([c[0][0], c[1][0], 0], [c[0][1], c[1][1], 1]);
        let data = sub_box(codes, whole_t.dims, lo, hi);
        let part_t = TexFrame { dims: [16, 16, 1], buf: TexBuf::Codes { data, companding } };
        assert_eq!(part_t.dims, [16, 16, 1]);
        // The level-0 depth plane (a free slice) or the level-0 surface (the block's top
        // face) over the coarsest volume; then the same plan with its request cropped.
        let plan = if depth_plane {
            fx.slices_plan(&state, &cam, size)
        } else {
            fx.block_plan(&state, &cam, size)
        }
        .with_levels(&fx.scene, &|_| 0, None);
        let mut cropped_plan = plan.clone();
        for p in &mut cropped_plan.pieces {
            let k = p.request.as_mut().expect("a level-0 request");
            k.source = match k.source {
                Source::Plane { axis, index, crop: None } => {
                    Source::Plane { axis, index, crop: Some(crop) }
                }
                Source::Surface { crop: None } => Source::Surface { crop: Some(crop) },
                s => panic!("{s:?}"),
            };
        }
        let key = cropped_plan.pieces[0].request.unwrap();
        let mut part = fx.textures(&cropped_plan, volumes);
        part.insert(key, fx.upload(&key, &part_t));
        let whole = fx.draw(&state, &cam, size, &plan, &fx.textures(&plan, all));
        let coarse_only = fx.draw(&state, &cam, size, &plan, &fx.textures(&plan, volumes));
        let cropped = fx.draw(&state, &cam, size, &cropped_plan, &part);
        save(if depth_plane { "cropped_plane.png" } else { "cropped_surface.png" }, &cropped);
        let (mut inside, mut outside) = (0, 0);
        for i in 0..g.shape[0] {
            for j in 0..g.shape[1] {
                // The surface is the block's top face, ending on the edge nodes.
                if !depth_plane && on_face_edge(&g, [i as f64, j as f64]) {
                    continue;
                }
                let px = node_pixel(&cam, size, g.node_world_km([i, j, 0]));
                let got = cropped.at_px(px);
                assert_ne!(got, BACKGROUND_RGB, "node ({i}, {j}) blank");
                let within = |n: usize, [lo, hi]: [u32; 2]| n > lo as usize && n + 1 < hi as usize;
                if within(i, crop[0]) && within(j, crop[1]) {
                    assert_eq!(got, whole.at_px(px), "node ({i}, {j}) inside the crop");
                    inside += 1;
                } else if !(i + 1 >= crop[0][0] as usize
                    && i <= crop[0][1] as usize
                    && j + 1 >= crop[1][0] as usize
                    && j <= crop[1][1] as usize)
                {
                    assert_eq!(got, coarse_only.at_px(px), "node ({i}, {j}) outside the crop");
                    outside += 1;
                }
            }
        }
        assert!(inside > 100 && outside > 500, "{inside} {outside}");
        // No blank pixel anywhere on the face.
        let blank = (cropped.background_pixels(), whole.background_pixels());
        assert_eq!(blank.0, blank.1, "the cropped draw leaves no hole");
    }
}

/// The multi-grid store's west face (its four pieces: grid 0's level-0 slab and level-1
/// rest, grids 1 and 2) face-on from the west, orthographic, centred at depth
/// `centre_km`, `height_km` tall: the image, a row's y at depth z (km), and the checked
/// rect `[c0, c1, r0, r1]` (from 0.3 km down to the bottom, inset 3 px).
fn west_face(
    fx: &Fixture,
    layer: SliceLayer,
    centre_km: f64,
    height_km: f64,
) -> (Image, impl Fn(f64) -> f64, [usize; 4]) {
    let g = fx.scene.grid;
    let (y0, y1) = (g.node_world_km([0, 0, 0]).y, g.node_world_km([g.shape[0] - 1, 0, 0]).y);
    let x0 = g.node_world_km([0, 0, 0]).x;
    let bottom_km = -fx.scene.grids.last().unwrap().depth_bottom_m / 1000.0;
    let mut state = bare_state(&fx.scene, &[]);
    state.display.face_layer = layer;
    let size = [400u32, 400];
    let target = DVec3::new(x0, 0.5 * (y0 + y1), -centre_km);
    let cam = ortho_camera(target, -90.0, 0.0, height_km / f64::from(size[1]), size);
    let plan = fx.block_plan(&state, &cam, size);
    let west = plan.pieces.iter().filter(|p| p.owner == Owner::Face(Face::JLo)).count();
    assert_eq!(west, 4, "{:?}", plan.pieces);
    let img = fx.draw(&state, &cam, size, &plan, &fx.textures(&plan, all));
    let px = move |y: f64, z: f64| cam.project(size, [x0, y, z]).0;
    let (a, b) = (px(y0, -0.3), px(y1, bottom_km + 0.05));
    let clamp = |lo: f64, hi: f64, n: u32| {
        ((lo.ceil().max(0.0) as usize) + 3, (hi.floor() as usize).min(n as usize - 1) - 3)
    };
    let (c0, c1) = clamp(a[0].min(b[0]), a[0].max(b[0]), size[0]);
    let (r0, r1) = clamp(a[1].min(b[1]), a[1].max(b[1]), size[1]);
    assert!(c1 > c0 + 100 && r1 > r0 + 100, "face rect {a:?} {b:?}");
    (img, move |z| px(y0, z)[1], [c0, c1, r0, r1])
}

/// Mean depth (km) of the multi-grid store's slab boundary, halfway between layers 3 and 4.
fn slab_depth_km(fx: &Fixture) -> f64 {
    let d = &fx.scene.grids[0].layer_depth_m;
    0.5 * (d[3] + d[4]) / 1000.0
}

#[test]
fn multigrid_pieces_leave_no_gap_at_the_slab_and_grid_interfaces() {
    let fx = Fixture::multigrid();
    let bg = svs::render::BACKGROUND_RGB;
    for layer in [SliceLayer::Vs, SliceLayer::Wave] {
        let (img, row, [c0, c1, r0, r1]) = west_face(&fx, layer, 2.9, 6.6);
        // The boundaries' rows (slab, then the two interfaces) are inside the checked rect.
        for z in [-slab_depth_km(&fx), -1.0, -2.6] {
            assert!(row(z) > r0 as f64 + 2.0 && row(z) < r1 as f64 - 2.0, "boundary row {z}");
        }
        let mut gaps = 0;
        for r in r0..=r1 {
            for c in c0..=c1 {
                let px = img.rgb(c as i64, r as i64);
                gaps += usize::from((0..3).all(|k| px[k].abs_diff(bg[k]) <= 2));
            }
        }
        assert_eq!(gaps, 0, "{layer:?}: {gaps} background pixels");
    }
}

/// No colour step where the level-0 slab meets the level-1 rest. Both pieces draw
/// level 1 with the slab's lateral detail faded out over one coarse cell, so no single
/// pixel row across the boundary changes colour more than rows a little away from it (a
/// step concentrates the whole difference in one row; the fade spreads it over many rows
/// at this zoom).
#[test]
fn multigrid_slab_boundary_shows_no_colour_step() {
    let fx = Fixture::multigrid();
    let (img, row, [c0, c1, r0, r1]) = west_face(&fx, SliceLayer::Wave, 0.7, 3.0);
    let rb = row(-slab_depth_km(&fx)).round() as usize;
    assert!(rb > r0 + 40 && rb + 40 < r1);
    // Mean colour change between rows r and r + 1 over the face's columns.
    let jump = |r: usize| {
        let mut sum = 0.0;
        for c in c0..=c1 {
            let (a, b) = (img.rgb(c as i64, r as i64), img.rgb(c as i64, r as i64 + 1));
            sum += (0..3).map(|k| f64::from(a[k].abs_diff(b[k]))).sum::<f64>();
        }
        sum / (c1 - c0 + 1) as f64
    };
    // The largest change at the boundary against the largest a few rows away (lavapipe's
    // coarser filtering bands every few rows, so a mean would be too strict there).
    let at = (rb - 3..=rb + 3).map(jump).fold(0.0, f64::max);
    let away: Vec<f64> = (rb - 20..rb - 3).chain(rb + 4..=rb + 24).map(jump).collect();
    let max_away = away.iter().copied().fold(0.0, f64::max);
    assert!(
        at <= 1.5 * max_away + 0.5,
        "boundary row change {at:.2} vs {max_away:.2} away: {away:?}"
    );
}
