//! Headless pixel tests of the renderer against CPU expectations ( colour
//! probes). Every expectation is computed here from the data uploaded and the
//! svs-core colour port; no checked-in images. Runs on any Vulkan adapter (NVIDIA and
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
use half::f16;
use std::collections::HashMap;
use svs_core::colour::{self, display_spec, lut_index, vs_normaliser};
use svs_core::{Axis, Companding, DisplayKind, Scale};
use svs_engine::{DataKey, Source};
use svs_render::upload::plane_index_at_level;
use svs_render::{GpuTex, TexPlace, wave_normalisers};
use svs_session::{Orientation, SliceLayer};
use svs_store::{SceneStore, StaticField, TexBuf, TexFrame};

const KPP: f64 = 0.025; // km per pixel: 8 px per 200 m texel

fn save(name: &str, img: &Image) {
    if std::env::var_os("SVS_SAVE_PNG").is_some() {
        img.save(&sample_path(name));
    }
}

/// Moves an axis-aligned camera's target so that world point `p` projects onto a pixel
/// centre (node centres then land on pixel centres everywhere in the view).
fn align(mut cam: svs_core::Camera, size: [u32; 2], p: DVec3, kpp: f64) -> svs_core::Camera {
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
fn node_s(norm: &svs_core::Normaliser, c: &Companding, q: u8) -> f32 {
    if q == 0 { 0.0 } else { norm.apply(f64::from(c.decode(q))) }
}

/// The expected normalised value at fractional node index `f` of code data `v`: the floor
/// colour if the nearest node is code 0, else the filtered code decoded.
fn filtered_s(
    norm: &svs_core::Normaliser,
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

/// Whether level-0 fractional node (i, j) lies on the edge of the block's top face (the
/// node box), where the top-left rasterisation rule fills the pixel centre or not.
fn on_face_edge(g: &svs_core::NodeGrid, f: [f64; 2]) -> bool {
    (0..2).any(|a| f[a] <= 0.0 || f[a] >= (g.shape[a] - 1) as f64)
}

fn lut(fx: &Fixture, kind: DisplayKind) -> &svs_core::Lut {
    fx.luts().get(display_spec(kind).lut)
}

#[test]
fn depth_slice_probes_every_kind_and_scale() {
    // Level 0 only: the slices sample the level-0 volume, the peak field is level 0.
    let fx = Fixture::level0_only();
    let frame = 20;
    let data = fx.volume(0, frame);
    let peak_data = fx.static_field(StaticField::PeakMag, 0);
    let g = fx.scene.grid;
    let dims = data.dims;
    let (q, comp) = data.buf.codes().unwrap();
    let (qp, comp_p) = peak_data.buf.codes().unwrap();
    let size = [36 * 8 + 16, 40 * 8 + 16];
    let cam = map_camera(&fx.scene, KPP, size);
    use DisplayKind as K;
    let cases: &[(K, Option<Scale>, Option<f64>, Option<f64>)] = &[
        (K::Mag, None, None, None),
        (K::PeakMag, None, None, None),
        (K::Mag, Some(Scale::Linear), None, None),
        (K::PeakMag, Some(Scale::Linear), None, None),
        (K::Mag, Some(Scale::Log), Some(0.006), Some(1.0)),
        (K::Mag, Some(Scale::Log), Some(0.003), Some(4.0)),
    ];
    let mut tally = Tally::default();
    let mut floor_probes = 0usize;
    for k in [0usize, 7] {
        for &(kind, scale, vmax, decades) in cases {
            let mut state =
                bare_state(&fx.scene, &[(Orientation::Depth { k: k as u32 }, SliceLayer::Wave)]);
            state.display.kind = kind;
            state.display.scale = scale;
            state.display.vmax = vmax;
            state.display.decades = decades;
            state.time.frame = frame as u32;
            let img = fx.render(&state, &cam, size, all);
            save(&format!("probe_depth_k{k}_{kind:?}_{scale:?}.png"), &img);
            let (norm, _) = wave_normalisers(&fx.scene, &state);
            let lut = lut(&fx, kind);
            let (codes, c) = if kind == K::PeakMag { (qp, comp_p) } else { (q, comp) };
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    let n = [i, j, k];
                    let px = node_pixel(&cam, size, g.node_world_km(n));
                    let got = img.at_px(px);
                    let code = codes[at(dims, n)];
                    floor_probes += usize::from(code == 0);
                    let s = node_s(&norm, &c, code);
                    tally.add(classify(lut, s, got), || {
                        let x = f64::from(s) * 255.0 + 0.5;
                        format!(
                            "{kind:?} {scale:?} node {n:?}: code {code} s {s} (s·255 + 0.5 = {x:.5}) got {got:?} = LUT {:?}",
                            lut_indices_of(lut, got)
                        )
                    });
                }
            }
        }
    }
    eprintln!("{floor_probes} probes of code 0");
    tally.check("depth-slice probes (L0 codes)", 0);
}

#[test]
fn level_one_samples_its_own_node_centres() {
    let fx = Fixture::new();
    let frame = 20;
    // Only the coarsest volume (level 1) resident: the level-0 slices fall back to it.
    let data = fx.volume(1, frame);
    let g = fx.scene.grid;
    let f1 = fx.scene.levels[1].factors;
    let g1 = g.level_grid(f1);
    let dims = data.dims;
    assert_eq!(dims, g1.shape);
    let (v, comp) = codes_f64(&data);
    let size = [36 * 8 + 16, 40 * 8 + 16];
    let cam = map_camera(&fx.scene, KPP, size);
    let lut = lut(&fx, DisplayKind::Mag);
    let mut tally = Tally::default();
    let mut wrong_offset_exact = 0usize;
    // What a renderer without the (f − 1)·h/2 level offset would sample, in level indices.
    let shift = f1.map(|f| (f64::from(f) - 1.0) / (2.0 * f64::from(f)));
    for k0 in [1usize, 6] {
        let mut state =
            bare_state(&fx.scene, &[(Orientation::Depth { k: k0 as u32 }, SliceLayer::Wave)]);
        state.time.frame = frame as u32;
        let (norm, _) = wave_normalisers(&fx.scene, &state);
        let img = fx.render(&state, &cam, size, volumes);
        save(&format!("probe_L1_k{k0}.png"), &img);
        // Level index of the L0 layer along k (integer when f_k = 1).
        let kf = g1.fractional_index(Axis::Z, g.node_world_km([0, 0, k0]).to_array());
        for il in 0..dims[0] {
            for jl in 0..dims[1] {
                let mut p = g1.node_world_km([il, jl, 0]);
                p.z = g.node_world_km([0, 0, k0]).z;
                let px = node_pixel(&cam, size, p);
                let got = img.at_px(px);
                let f = [il as f64, jl as f64, kf];
                let s = filtered_s(&norm, &comp, &v, dims, f);
                tally.add(classify(lut, s, got), || {
                    format!("L1 ({il}, {jl}) k0 {k0}: s {s} got {got:?}")
                });
                let fw = [0, 1, 2].map(|a| f[a] + shift[a]);
                if classify(lut, filtered_s(&norm, &comp, &v, dims, fw), got) == Probe::Exact {
                    wrong_offset_exact += 1;
                }
            }
        }
    }
    // Along k the probe interpolates between layers only if f_k > 1; allow 2 % then.
    let allowed = if f1[2] > 1 { tally.total() / 50 } else { 0 };
    tally.check(&format!("level-1 probes (factors {f1:?})"), allowed);
    eprintln!(
        "without the level offset {wrong_offset_exact} of {} probes would match",
        tally.total()
    );
    assert!(wrong_offset_exact < tally.total() / 2, "the probe does not discriminate the offset");
}

/// Position along a scan line where the LUT index crosses `threshold` between two
/// adjacent LUT-coloured pixels: returns t with the crossing between t − 1 and t.
fn crossing(
    img: &Image,
    lut: &svs_core::Lut,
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
                Orientation::EastWest { i: 20 },
                ortho_camera(g.node_world_km([20, 18, 10]), 180.0, 0.0, KPP, [304, 176]),
                false,
                [304u32, 176u32],
            ),
            _ => (
                Orientation::Depth { k: 4 },
                map_camera(&fx.scene, KPP, [304, 336]),
                axis == Axis::Y,
                [304, 336],
            ),
        };
        let cam = align(cam_base, size, g.node_world_km([20, 18, 10]), KPP);
        let mut state = bare_state(&fx.scene, &[(orientation, SliceLayer::Wave)]);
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

#[test]
fn sections_east_west_and_north_south_at_every_level() {
    let fx = Fixture::new();
    // The level-0 volume path; and every stored level's plane, requested by the plan
    // when that level is not the scene's coarsest.
    let (fx0, fxp) = (Fixture::level0_only(), Fixture::with_unserved_level());
    let frame = 20;
    let data = fx.volume(0, frame);
    let g = fx.scene.grid;
    let kind = DisplayKind::Mag;
    let lut = lut(&fx, kind);
    // E–W at i = 20 (constant world Y) from the south and from the north; N–S at j = 10
    // (constant world X) from the east and from the west.
    let views: [(Orientation, Axis, usize, f64); 4] = [
        (Orientation::EastWest { i: 20 }, Axis::X, 20, 180.0),
        (Orientation::EastWest { i: 20 }, Axis::X, 20, 0.0),
        (Orientation::NorthSouth { j: 10 }, Axis::Y, 10, 90.0),
        (Orientation::NorthSouth { j: 10 }, Axis::Y, 10, 270.0),
    ];
    for (orientation, axis, index, yaw) in views {
        let a = axis.index();
        let b = if axis == Axis::X { 1 } else { 0 };
        let size = [328u32, 176u32];
        let mut centre = [20, 18, 10];
        centre[a] = index;
        let cam = align(
            ortho_camera(g.node_world_km(centre), yaw, 0.0, KPP, size),
            size,
            g.node_world_km(centre),
            KPP,
        );
        let mut state = bare_state(&fx.scene, &[(orientation, SliceLayer::Wave)]);
        state.time.frame = frame as u32;
        let (norm, _) = wave_normalisers(&fx.scene, &state);
        // (name, image, factors, data, index of the slice in the data along the normal)
        let mut paths = vec![(
            "volume L0".to_owned(),
            fx0.render(&state, &cam, size, all),
            [1u32; 3],
            data.clone(),
            index,
        )];
        for level in 0..fx.scene.levels.len() as u8 {
            let f = fx.scene.levels[usize::from(level)].factors;
            let li = plane_index_at_level(&g, &g.level_grid(f), axis, index);
            let t = fx.store.read_grid_plane(0, axis, li, frame, level, None).unwrap();
            let plan =
                fxp.slices_plan(&state, &cam, size).with_levels(&fxp.scene, &|_| level, None);
            let want = Source::Plane { axis, index: li as u32, crop: None };
            assert!(plan.pieces.iter().all(|p| p.request.is_some_and(|k| k.source == want)));
            let img =
                fxp.draw(&state, &cam, size, &plan, &fxp.textures(&plan, |k| k.level == level));
            paths.push((format!("plane L{level} @{li}"), img, f, t, 0));
        }
        assert!(paths.len() >= 3, "the fixture has a level 1");
        for (path, img, f, t, normal) in paths {
            save(&format!("section_{axis:?}_yaw{yaw}_{path}.png"), &img);
            let (q, c) = t.buf.codes().unwrap();
            let dims = t.dims;
            let other = dims[b];
            let node = |m: usize, k: usize| {
                let mut n = [0; 3];
                n[a] = normal;
                n[b] = m;
                n[2] = k;
                n
            };
            let mut tally = Tally::default();
            let mut mirrored_exact = 0;
            for m in 0..other {
                for k in 0..dims[2] {
                    // The level node's centre in level-0 indices, on the slice.
                    let mut f0 = [0.0; 3];
                    f0[a] = index as f64;
                    for (ax, ix) in [(b, m), (2, k)] {
                        let fa = f64::from(f[ax]);
                        f0[ax] = ix as f64 * fa + (fa - 1.0) / 2.0;
                    }
                    let px = node_pixel(&cam, size, g.node_world_km_f64(f0));
                    let got = img.at_px(px);
                    let s = node_s(&norm, &c, q[at(dims, node(m, k))]);
                    tally.add(classify(lut, s, got), || {
                        format!("{:?}: s {s} got {got:?}", node(m, k))
                    });
                    // A left-right mirrored section would show node other − 1 − m.
                    let mm = other - 1 - m;
                    let sm = node_s(&norm, &c, q[at(dims, node(mm, k))]);
                    if m != mm && classify(lut, sm, got) == Probe::Exact {
                        mirrored_exact += 1;
                    }
                }
            }
            tally.check(&format!("{axis:?} section from yaw {yaw} ({path})"), 0);
            assert!(mirrored_exact < tally.total() / 4, "mirror matches {mirrored_exact}");
        }
    }
}

#[test]
fn rupture_slip_before_during_after() {
    let fx = Fixture::new();
    let r = fx.statics.rupture.clone().unwrap();
    let seg = &r.segments[0];
    let lut = &fx.luts().slip;
    // The fault normal (strike 59°, dip 60°): (sin δ cos φ, −sin δ sin φ, cos δ).
    let (sp, cp) = 59f64.to_radians().sin_cos();
    let (sd, cd) = 60f64.to_radians().sin_cos();
    let n = DVec3::new(sd * cp, -(sd * sp), cd);
    let centre = seg.quad_vertices_km.iter().fold(DVec3::ZERO, |a, v| {
        a + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
    }) / seg.quad_vertices_km.len() as f64;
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
        state.time.time_s = t;
        let img = fx.render(&state, &cam, size, none);
        save(&format!("rupture_t{t:.2}.png"), &img);
        let mut tally = Tally::default();
        for cell in 0..seg.n_cells() {
            let v = &seg.quad_vertices_km[4 * cell..4 * cell + 4];
            let cc = v.iter().fold(DVec3::ZERO, |a, v| {
                a + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
            }) / 4.0;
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
    // with svs-core's `Camera::project` (the same matrices; the shader exaggerates Z).
    let fx = Fixture::new();
    let mut state = bare_state(&fx.scene, &[]);
    state.time.frame = 10;
    // Markers are depth-tested, so no slice may hide them here.
    state.layers.hypocentre = true;
    let mut cam = state.camera.clone();
    cam.vertical_exaggeration = 2.0;
    let size = [800u32, 500u32];
    let img = fx.render(&state, &cam, size, all);
    save("markers_perspective_ve2.png", &img);
    let (px, vis) = cam.project(size, fx.scene.rupture.as_ref().unwrap().hypocentre_km);
    assert!(vis);
    assert_eq!(img.at_px(px), svs_render::HYPOCENTRE_RGB, "hypocentre star");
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
    let mut state =
        bare_state(&fx.scene, &[(Orientation::Depth { k: k as u32 }, SliceLayer::Wave)]);
    state.display.scale = Some(Scale::Linear);
    state.time.frame = frame as u32;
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
    let vsv = f16_values(&vs_data);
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
            let mut state = bare_state(&fx.scene, &[(Orientation::Depth { k }, layer)]);
            state.display.kind = kind;
            state.time.frame = frame as u32;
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
                            tally.add(classify(&fx.luts().vs, svs, got), || {
                                format!("Vs {n:?} s {svs} got {got:?}")
                            });
                        }
                        _ => {
                            // mix(vs, wave, opacity·s) per channel (the floor: s = 0).
                            let s = node_s(&norm, &comp, q[o]);
                            let a = (f64::from(opacity) * f64::from(s)).clamp(0.0, 1.0);
                            let vc = fx.luts().vs.rgb[usize::from(lut_index(svs).unwrap())];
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
fn wavefield_uploads_take_codes() {
    let fx = Fixture::new();
    let dims = fx.scene.grid.shape;
    let f16_frame = TexFrame { dims, buf: TexBuf::F16(vec![f16::ZERO; dims.iter().product()]) };
    assert!(matches!(
        GpuTex::wave(&fx.gpu, TexPlace::Volume { grid: 0, level: 0 }, &f16_frame),
        Err(svs_render::UploadError::NotCodes)
    ));
    let mut pd = dims;
    pd[0] = 1;
    let plane = TexFrame { dims: pd, buf: TexBuf::F16(vec![f16::ZERO; pd.iter().product()]) };
    let place = TexPlace::Plane { grid: 0, level: 0, axis: Axis::X, index: 0, offset: [0; 2] };
    assert!(GpuTex::wave(&fx.gpu, place, &plane).is_err());
    // Statics take either (Vs and the mask are f16).
    assert!(GpuTex::field(&fx.gpu, 0, &f16_frame).is_ok());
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
    state.time.frame = frame as u32;
    state.display.vmax = Some(0.002); // the volume's range: the surface must ignore it
    let (vol_norm, surf_norm) = wave_normalisers(&fx.scene, &state);
    assert_ne!(vol_norm.vmax, surf_norm.vmax);
    // Without a surface texture the surface samples the (coarsest) volume's top layer:
    // with level 0 the only level, the level-0 volume.
    let img = Fixture::level0_only().render_block(&state, &cam, size, volumes);
    save("surface_volume.png", &img);
    let mut tally = Tally::default();
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            let n = [i, j, 0];
            if on_face_edge(&g, [i as f64, j as f64]) {
                continue;
            }
            let got = img.at_px(node_pixel(&cam, size, g.node_world_km(n)));
            let s = node_s(&surf_norm, &cv, qv[at(dims, n)]);
            tally.add(classify(lut, s, got), || format!("{n:?}: s {s} got {got:?}"));
        }
    }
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
    let mut top = bare_state(&fx.scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Wave)]);
    top.layers.surface = true;
    top.time.frame = frame as u32;
    top.display.vmax = Some(0.002);
    top.block.cuts[0][1] = g.shape[0] as u32 - 2;
    let plan = fx.block_plan(&top, &cam, size);
    assert!(plan.pieces.iter().all(|p| !p.surface), "the surface is drawn");
    let img = fx.draw(&top, &cam, size, &plan, &fx.textures(&plan, all));
    let mut tally = Tally::default();
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            let n = [i, j, 0];
            let got = img.at_px(node_pixel(&cam, size, g.node_world_km(n)));
            let s = node_s(&vol_norm, &cv, qv[at(dims, n)]);
            tally.add(classify(lut, s, got), || format!("{n:?}: s {s} got {got:?}"));
        }
    }
    tally.check("depth slice at k = 0 over the surface", 0);
}

#[test]
fn default_view_is_deterministic_and_non_uniform() {
    let fx = Fixture::new();
    let mut state = svs_session::ViewState::with_sections(&fx.scene);
    state.layers.isochrones = true;
    state.time.time_s = 0.9;
    state.time.frame = 30;
    let size = [800u32, 500u32];
    let a = fx.render_block(&state, &state.camera, size, all);
    let b = fx.render_block(&state, &state.camera, size, all);
    save("default_view.png", &a);
    assert!(a.rgba == b.rgba, "two renders of one state differ");
    let n = a.distinct_colours();
    eprintln!("default view: {n} distinct colours");
    assert!(n > 100, "only {n} colours");
}

#[test]
fn missing_data_draws_masked_grey() {
    // A wave slice with no resident volume shows MASKED grey (never stale data); the Vs
    // layer without a Vs texture likewise.
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    for layer in [SliceLayer::Wave, SliceLayer::Vs] {
        let state = bare_state(&fx.scene, &[(Orientation::Depth { k: 5 }, layer)]);
        let img = fx.render(&state, &cam, size, none);
        let px = node_pixel(&cam, size, g.node_world_km([20, 18, 5]));
        assert_eq!(img.at_px(px), colour::MASKED_RGB, "{layer:?}");
    }
}

/// Markers are depth-tested. The hypocentre under the top face draws in the
/// occluded style (no pixel of its inner star in the full colour, but its outline is
/// there); with the face below it (a cut past the hypocentre) it draws normally, also on the
/// relief.
#[test]
fn markers_behind_surfaces_draw_in_the_occluded_style() {
    for hill in [false, true] {
        let fx = if hill { Fixture::multigrid_with_single_rupture() } else { Fixture::new() };
        let g = fx.scene.grid;
        let hypo = fx.scene.rupture.as_ref().unwrap().hypocentre_km;
        let kh = ((-hypo[2] * 1000.0 - g.origin_m[2]) / g.h_m[2]).floor() as u32;
        assert!(kh >= 2 && (kh as usize) + 3 < g.shape[2], "hypocentre layer {kh}");
        let size = [304u32, 336u32];
        let mut cam = map_camera(&fx.scene, KPP, size);
        cam.yaw_deg = 200.0;
        cam.pitch_deg = 60.0;
        let star = |k: u32| {
            let mut state =
                bare_state(&fx.scene, &[(Orientation::Depth { k }, SliceLayer::Relief)]);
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
                    if px == svs_render::HYPOCENTRE_RGB {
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

/// the Vs overlay from Vs decoded from u8 log codes (min..max of the scene in 255
/// steps) is within two Vs-LUT entries of the overlay from the float Vs, pixel by pixel.
#[test]
fn vs_overlay_from_codes_matches_the_float_path() {
    // Level 0 only: the Vs field the plan asks for is level 0.
    let fx = Fixture::level0_only();
    let g = fx.scene.grid;
    let vs_data = fx.static_field(StaticField::Vs, 0);
    let float = f16_values(&vs_data);
    let (lo, hi) = float.iter().fold((f64::MAX, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
    let lut16 = svs_store::vs_decode_lut(lo, hi);
    let coded: Vec<f16> =
        float.iter().map(|&v| lut16[usize::from(svs_store::vs_encode(v, lo, hi))]).collect();
    let coded_frame = TexFrame { dims: vs_data.dims, buf: TexBuf::F16(coded.clone()) };
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let [p1, p99] = fx.scene.vs_range_m_s.unwrap();
    let vs_norm = vs_normaliser(p1, p99).unwrap();
    let k = 2;
    let state = bare_state(&fx.scene, &[(Orientation::Depth { k }, SliceLayer::Vs)]);
    // The plan's Vs field alone resident, from `vs`.
    let plan = fx.slices_plan(&state, &cam, size);
    let [key] = plan.statics[..] else { panic!("{:?}", plan.statics) };
    assert_eq!(key.source, Source::Static(StaticField::Vs));
    let render = |vs: &TexFrame| {
        fx.draw(&state, &cam, size, &plan, &HashMap::from([(key, fx.upload(&key, vs))]))
    };
    let (a, b) = (render(&vs_data), render(&coded_frame));
    save("vs_float.png", &a);
    save("vs_codes.png", &b);
    let lut = &fx.luts().vs;
    let (mut worst, mut differ) = (0usize, 0usize);
    let (mut ta, mut tb) = (Tally::default(), Tally::default());
    for i in 0..g.shape[0] {
        for j in 0..g.shape[1] {
            let n = [i, j, k as usize];
            let px = node_pixel(&cam, size, g.node_world_km(n));
            let (ca, cb) = (a.at_px(px), b.at_px(px));
            let o = at(vs_data.dims, n);
            let (sa, sb) = (vs_norm.apply(float[o]), vs_norm.apply(f64::from(coded[o].to_f32())));
            let (ia, ib) = (lut_index(sa).unwrap(), lut_index(sb).unwrap());
            assert!(ia.abs_diff(ib) <= 2, "{n:?}: LUT {ia} vs {ib}");
            ta.add(classify(lut, sa, ca), || format!("float {n:?}: s {sa} got {ca:?}"));
            tb.add(classify(lut, sb, cb), || format!("codes {n:?}: s {sb} got {cb:?}"));
            worst = worst.max(usize::from(ia.abs_diff(ib)));
            differ += usize::from(ca != cb);
        }
    }
    ta.check("Vs from floats", 0);
    tb.check("Vs from codes", 0);
    eprintln!("Vs codes vs float: {differ} node pixels differ, at most {worst} LUT entries");
}

/// a side face drawn from a level-1 plane (the finest volume level of a store whose
/// volume starts at level 1) meets the top face drawn from the level-0 surface along
/// their shared edge, at VE 1 and 3: both are clipped to the same level-0 node box, so no
/// background pixel lies on the edge.
#[test]
fn level_one_side_face_meets_the_level_zero_surface() {
    use svs_render::BACKGROUND_RGB;
    // Level 1 is then not the coarsest: the side faces request level-1 planes.
    let fx = Fixture::with_unserved_level();
    let g = fx.scene.grid;
    let last = g.shape.map(|n| n - 1);
    let (lo, hi) = (g.node_world_km([0, 0, 0]), g.node_world_km(last));
    let bx = [lo.min(hi).to_array(), lo.max(hi).to_array()];
    let f = fx.scene.levels[1].factors;
    assert!(f[0] > 1, "the fixture's level 1 is coarser along i");
    let li = plane_index_at_level(&g, &g.level_grid(f), Axis::X, last[0]) as u32;
    // The block's faces: the top from the surface at level 0, the sides at level 1.
    let mut state = bare_state(&fx.scene, &[]);
    state.layers.surface = true;
    state.time.frame = 20;
    let size = [512u32, 400];
    let centre = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    for (yaw, pitch, ve) in [(0.0, 30.0, 1.0), (20.0, 35.0, 3.0), (-35.0, 20.0, 3.0)] {
        let mut cam = ortho_camera(centre, yaw, pitch, 0.03, size);
        cam.vertical_exaggeration = ve;
        let plan = (fx.block_plan(&state, &cam, size)).with_levels(
            &fx.scene,
            &|p| if p.surface { 0 } else { 1 },
            None,
        );
        assert_eq!(plan.block, Some(bx));
        let side = Source::Plane { axis: Axis::X, index: li, crop: None };
        assert!(plan.pieces.iter().any(|p| p.request.is_some_and(|k| k.source == side)));
        assert!(plan.pieces.iter().any(|p| p.surface));
        let img = fx.draw(&state, &cam, size, &plan, &fx.textures(&plan, |k| k.level < 2));
        save(&format!("seam_L1_side_L0_top_yaw{yaw}_ve{ve}.png"), &img);
        let mut checked = 0;
        // The edge, its two ends (box corners, where background is adjacent) excluded.
        for s in 8..393 {
            let x = bx[0][0] + (bx[1][0] - bx[0][0]) * f64::from(s) / 400.0;
            let (px, vis) = cam.project(size, [x, bx[1][1], bx[1][2]]);
            if !vis {
                continue;
            }
            let (cx, cy) = ((px[0] + 0.5).floor() as i64, (px[1] + 0.5).floor() as i64);
            for dy in -1..=1 {
                let c = img.rgb(cx, cy + dy);
                assert!(
                    c != BACKGROUND_RGB,
                    "yaw {yaw} VE {ve}: background at ({cx}, {})",
                    cy + dy
                );
            }
            checked += 1;
        }
        assert!(checked > 300, "{checked}");
    }
}

/// A block one node deep in k (surface frame, depth plane, surface static) with
/// several i rows is uploaded as an `nj × ni × 1` image (rows of j), not as ni slices of a
/// one-texel-wide image (which the NVIDIA driver padded to hundreds of MB at production
/// scale); `texture_dims` and `layout_affine` read the layout back. Other blocks keep the
/// `nk × nj × ni` layout.
#[test]
fn k_thin_blocks_use_the_ij_layout() {
    use svs_render::upload::{layout_affine, tex_from_world, texture_3d, texture_dims};
    let gpu = gpu();
    let f16s = |n: usize| TexBuf::F16((0..n).map(|v| f16::from_f32(v as f32)).collect());
    let surface = texture_3d(&gpu, "t", [5, 3, 1], &f16s(15)).unwrap();
    let s = surface.size();
    assert_eq!((s.width, s.height, s.depth_or_array_layers), (3, 5, 1));
    assert_eq!(texture_dims(&surface), [5, 3, 1]);
    let m = tex_from_world([0.0; 3], [100.0; 3], [5, 3, 1]);
    assert_eq!(layout_affine(&surface, m), [m[1], m[2], m[0]]);
    for (dims, wh) in [([1, 3, 4], (4, 3, 1)), ([5, 1, 4], (4, 1, 5)), ([5, 3, 2], (2, 3, 5))] {
        let t = texture_3d(&gpu, "t", dims, &f16s(dims.iter().product())).unwrap();
        let s = t.size();
        assert_eq!((s.width, s.height, s.depth_or_array_layers), wh, "{dims:?}");
        assert_eq!(texture_dims(&t), dims);
        assert_eq!(layout_affine(&t, m), m);
    }
}

/// A cropped surface frame (and a cropped depth plane) is drawn where its texels
/// are, exactly as the whole frame there; the rest of the face from the coarse volume, as
/// without the frame; and no pixel of the face is left blank.
#[test]
fn cropped_textures_draw_in_place_with_the_coarse_volume_around_them() {
    use svs_render::BACKGROUND_RGB;
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let frame = 20;
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let crop = [[8, 24], [12, 28]];
    for depth_plane in [false, true] {
        let mut state = if depth_plane {
            bare_state(&fx.scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Wave)])
        } else {
            bare_state(&fx.scene, &[])
        };
        state.layers.surface = !depth_plane;
        state.time.frame = frame as u32;
        let whole_t = if depth_plane {
            fx.store.read_grid_plane(0, Axis::Z, 0, frame, 0, None).unwrap()
        } else {
            fx.store.read_surface(frame, 0, None).unwrap()
        };
        let (codes, companding) = whole_t.buf.codes().unwrap();
        let c = crop.map(|r| r.map(|x| x as usize));
        let (lo, hi) = ([c[0][0], c[1][0], 0], [c[0][1], c[1][1], 1]);
        let data = svs_store::sub_box(codes, whole_t.dims, lo, hi);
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
        let blank = |img: &Image| img.rgba.chunks(4).filter(|p| p[..3] == BACKGROUND_RGB).count();
        assert_eq!(blank(&cropped), blank(&whole), "the cropped draw leaves no hole");
    }
}
