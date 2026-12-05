//! Headless pixel tests of the renderer against CPU expectations (DESIGN.md §18.5 colour
//! probes, WP-R4, R9). Every expectation is computed here from the data uploaded and the
//! svs-core colour port; no checked-in images. Runs on any Vulkan adapter (NVIDIA and
//! lavapipe in the flake's two shells).
//!
//! R9: the wavefield is `mag` as 8-bit log codes. At a node centre the expected value is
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
use svs_core::colour::{self, display_spec, lut_index, vs_normaliser};
use svs_core::{Axis, Companding, DisplayKind, ObliquePlane, Scale};
use svs_render::upload::plane_index_at_level;
use svs_render::{ResidentPlane, ResidentStatic, ResidentView, wave_normalisers};
use svs_session::{Orientation, Pick, PickTarget, SliceLayer};
use svs_store::{SceneStore, StaticField, TexBuf, TexFrame};

const KPP: f64 = 0.025; // km per pixel: 8 px per 200 m texel (§18.5)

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

/// An interpolated probe: exact or boundary as [`classify`]; otherwise **off by one** when
/// the pixel is within ±1 LUT index of the colour of some filtered code within ±1 of the
/// f64 filtered code (8-bit filter weights, and a sampler that quantises the filtered
/// R8Unorm value to 8 bits, as lavapipe does: measured within ±1 code); else wrong.
fn classify_filtered(
    lut: &svs_core::Lut,
    norm: &svs_core::Normaliser,
    c: &Companding,
    v: &[f64],
    dims: [usize; 3],
    f: [f64; 3],
    got: [u8; 3],
) -> Probe {
    let p = classify(lut, filtered_s(norm, c, v, dims, f), got);
    if p != Probe::Wrong || filtered_s(norm, c, v, dims, f) == 0.0 {
        return p;
    }
    let q = trilinear(v, dims, f);
    let idx = |q: f64| usize::from(lut_index(norm.apply(decode_filtered(c, q))).unwrap());
    let (lo, hi) = (idx(q - 1.0), idx(q + 1.0));
    if lut_indices_of(lut, got).iter().any(|&i| i + 1 >= lo && i <= hi + 1) {
        Probe::OffByOne
    } else {
        Probe::Wrong
    }
}

fn lut(fx: &Fixture, kind: DisplayKind) -> &svs_core::Lut {
    fx.luts().get(display_spec(kind).lut).expect("kind has a LUT")
}

#[test]
fn depth_slice_probes_every_kind_and_scale() {
    let fx = Fixture::new();
    let frame = 20;
    let (vol, data) = fx.volume(0, frame);
    let (peak, peak_data) = fx.static_field(StaticField::PeakMag, 0);
    let resident = ResidentView { volume: Some(vol), peak: Some(peak), ..Default::default() };
    let g = fx.scene.grid;
    let dims = data.dims;
    let (q, comp) = codes(&data);
    let (qp, comp_p) = codes(&peak_data);
    let size = [36 * 8 + 16, 40 * 8 + 16];
    let cam = map_camera(&fx.scene, KPP, size);
    use DisplayKind as K;
    let cases: &[(K, Option<Scale>, Option<f64>, Option<f64>)] = &[
        (K::Mag, None, None, None),
        (K::PeakMag, None, None, None),
        (K::Mag, Some(Scale::Linear), None, None),
        (K::PeakMag, Some(Scale::Linear), None, None),
        (K::Mag, Some(Scale::Asinh), Some(0.006), Some(1.0)),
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
            let img = fx.render(&state, &cam, size, &resident);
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
    // The codes against the analytic field: within half a code step in log10, or code 0
    // at or below the floor.
    let half_step = comp.span() / comp.steps() / 2.0;
    for k in [0usize, 7] {
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                let n = [i, j, k];
                let m = fx.store.mag(n, frame);
                match q[at(dims, n)] {
                    0 => assert!(m <= comp.floor() * (1.0 + 1e-9), "{n:?}: {m} above the floor"),
                    code => {
                        let d = (m.log10() - f64::from(comp.decode(code)).log10()).abs();
                        assert!(d <= half_step + 1e-6, "{n:?}: code {code} for {m} ({d} decades)");
                    }
                }
            }
        }
    }
}

#[test]
fn level_one_samples_its_own_node_centres() {
    let fx = Fixture::new();
    let frame = 20;
    let (vol, data) = fx.volume(1, frame);
    let resident = ResidentView { volume: Some(vol), ..Default::default() };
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
        let state =
            bare_state(&fx.scene, &[(Orientation::Depth { k: k0 as u32 }, SliceLayer::Wave)]);
        let (norm, _) = wave_normalisers(&fx.scene, &state);
        let img = fx.render(&state, &cam, size, &resident);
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
            let frame = codes_frame(dims, comp, |n| if n[a] * fa <= 15 { LO } else { HI });
            let resident = ResidentView {
                volume: Some(upload_frame(&fx.gpu, level as u8, 0, &frame)),
                ..Default::default()
            };
            let img = fx.render(&state, &cam, size, &resident);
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
    let frame = 20;
    let (vol, data) = fx.volume(0, frame);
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
        let state = bare_state(&fx.scene, &[(orientation, SliceLayer::Wave)]);
        let (norm, _) = wave_normalisers(&fx.scene, &state);
        // (name, resident, factors, data, index of the slice in the data along the normal)
        let mut paths = vec![(
            "volume L0".to_owned(),
            ResidentView { volume: Some(vol.clone()), ..Default::default() },
            [1u32; 3],
            data.clone(),
            index,
        )];
        for level in 0..fx.scene.levels.len() as u8 {
            let f = fx.scene.levels[usize::from(level)].factors;
            let li = plane_index_at_level(&g, &g.level_grid(f), axis, index);
            let t = fx.store.read_plane(axis, li, frame, level).unwrap();
            let plane =
                ResidentPlane::upload(&fx.gpu, 1, level, li as u32, frame as u32, &t).unwrap();
            let resident = ResidentView { planes: vec![plane], ..Default::default() };
            paths.push((format!("plane L{level} @{li}"), resident, f, t, 0));
        }
        assert!(paths.len() >= 3, "the fixture has a level 1");
        for (path, resident, f, t, normal) in paths {
            let img = fx.render(&state, &cam, size, &resident);
            save(&format!("section_{axis:?}_yaw{yaw}_{path}.png"), &img);
            let (q, c) = codes(&t);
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

/// World point where the ray through pixel `px` meets the plane (point, normal).
fn hit_plane(cam: &svs_core::Camera, size: [u32; 2], px: [f64; 2], p0: DVec3, n: DVec3) -> DVec3 {
    let ray = cam.ray_through_pixel(size, px);
    let t = n.dot(p0 - ray.origin_km) / n.dot(ray.dir);
    ray.origin_km + ray.dir * t
}

#[test]
fn oblique_planes_through_known_points_at_every_level() {
    let fx = Fixture::new();
    let frame = 20;
    let g = fx.scene.grid;
    let lut = lut(&fx, DisplayKind::Mag);
    for level in 0..fx.scene.levels.len() as u8 {
        let (vol, data) = fx.volume(level, frame);
        let resident = ResidentView { volume: Some(vol), ..Default::default() };
        let lg = g.level_grid(fx.scene.levels[usize::from(level)].factors);
        let dims = data.dims;
        let (v, comp) = codes_f64(&data);
        let (lo, hi) = svs_render::geom::cell_box_km(&g);
        let hypo = fx.store.rupture().unwrap().hypocentre_km;
        let planes = [
            // Strike 0°, dip 45° through node (20, 18, 5): every node with j − k = 13 lies on it.
            ObliquePlane {
                point_km: g.node_world_km([20, 18, 5]).to_array(),
                strike_deg: 0.0,
                dip_deg: 45.0,
            },
            // The fault plane through the hypocentre (the GUI's oblique button).
            ObliquePlane { point_km: hypo, strike_deg: 59.0, dip_deg: 60.0 },
            // Shallow dip, odd strike.
            ObliquePlane { point_km: [9.0, 11.0, -1.3], strike_deg: 133.0, dip_deg: 17.0 },
        ];
        let size = [420u32, 360u32];
        let kpp = 0.025;
        for (pn, plane) in planes.iter().enumerate() {
            let [_, _, n] = plane.axes();
            let p0 = DVec3::from_array(plane.point_km);
            let pitch = n.z.asin().to_degrees();
            let yaw = n.x.atan2(n.y).to_degrees();
            let cam = ortho_camera(p0, yaw, pitch, kpp, size);
            let state = bare_state(
                &fx.scene,
                &[(
                    Orientation::Oblique {
                        point_km: plane.point_km,
                        strike_deg: plane.strike_deg,
                        dip_deg: plane.dip_deg,
                    },
                    SliceLayer::Wave,
                )],
            );
            let (norm, _) = wave_normalisers(&fx.scene, &state);
            let img = fx.render(&state, &cam, size, &resident);
            save(&format!("oblique_L{level}_{pn}.png"), &img);
            let bg = svs_render::BACKGROUND_RGB;
            let frac = |p: DVec3| {
                [0, 1, 2].map(|a| lg.fractional_index([Axis::X, Axis::Y, Axis::Z][a], p.to_array()))
            };
            let mut tally = Tally::default();
            let (mut inside, mut outside) = (0, 0);
            let margin = 2.0 * kpp;
            for y in (0..size[1]).step_by(5) {
                for x in (0..size[0]).step_by(5) {
                    let px = [f64::from(x), f64::from(y)];
                    let p = hit_plane(&cam, size, px, p0, n);
                    let d_in = (p - lo).min_element().min((hi - p).min_element());
                    let got = img.rgb(i64::from(x), i64::from(y));
                    if d_in > margin {
                        let f = frac(p);
                        let s = filtered_s(&norm, &comp, &v, dims, f);
                        tally.add(classify_filtered(lut, &norm, &comp, &v, dims, f, got), || {
                            format!("L{level} plane {pn} px {px:?} at {p}: s {s} got {got:?}")
                        });
                        inside += 1;
                    } else if d_in < -margin {
                        assert_eq!(
                            got, bg,
                            "plane {pn} px {px:?} at {p}: outside the box but drawn"
                        );
                        outside += 1;
                    }
                }
            }
            // Known points: the anchor, and for plane 0 the nodes lying on it (texel centres).
            let mut known = vec![p0];
            if pn == 0 {
                for k in 0..g.shape[2] {
                    for i in (0..g.shape[0]).step_by(3) {
                        known.push(g.node_world_km([i, k + 13, k]));
                    }
                }
            }
            for p in known {
                let (px, vis) = cam.project(size, p.to_array());
                assert!(vis);
                let pr = px.map(|v| v.round());
                let q = hit_plane(&cam, size, pr, p0, n);
                let f = frac(q);
                let s = filtered_s(&norm, &comp, &v, dims, f);
                let got = img.at_px(pr);
                tally.add(classify_filtered(lut, &norm, &comp, &v, dims, f, got), || {
                    format!("plane {pn} known {p}: s {s} got {got:?}")
                });
            }
            assert!(inside > 300 && outside > 50, "plane {pn}: {inside} inside, {outside} outside");
            // Generic positions interpolate between texels: see `classify_filtered`. NVIDIA
            // filters R8Unorm at higher precision: at most 5 % off by one. lavapipe filters in
            // 8-bit fixed point, so the filtered code itself is quantised and most probes are
            // off by one (still none wrong).
            let llvmpipe = fx.gpu.info.adapter.contains("llvmpipe");
            let allowed = if llvmpipe { tally.total() } else { tally.total() / 20 };
            tally.check(&format!("L{level} oblique plane {pn}"), allowed);
        }
    }
}

#[test]
fn rupture_slip_before_during_after() {
    let fx = Fixture::new();
    let r = fx.statics.rupture.clone().unwrap();
    let seg = &r.segments[0];
    let lut = &fx.luts().slip;
    let plane = ObliquePlane { point_km: r.hypocentre_km, strike_deg: 59.0, dip_deg: 60.0 };
    let [_, _, n] = plane.axes();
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
        let img = fx.render(&state, &cam, size, &ResidentView::default());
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
    // Perspective with vertical exaggeration 2: the GPU's projection of markers must agree
    // with svs-core's `Camera::project` (the same matrices; the shader exaggerates Z).
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let (vol, _) = fx.volume(0, 10);
    let resident = ResidentView { volume: Some(vol), ..Default::default() };
    let mut state = bare_state(&fx.scene, &[]);
    // WP-TOPO2: markers are depth-tested now, so no slice may hide them here.
    state.layers.pick_markers = true;
    state.layers.hypocentre = true;
    let nodes = [[5usize, 5, 4], [30, 20, 10], [12, 30, 19], [35, 3, 0]];
    for (n, node) in nodes.iter().enumerate() {
        let p = g.node_world_km(*node).to_array();
        state.picks.push(Pick {
            id: n as u32 + 1,
            target: PickTarget::World,
            node: node.map(|x| x as u32),
            node_km: p,
            hit_km: p,
            colour: svs_session::PICK_PALETTE[n],
            label: String::new(),
        });
    }
    let mut cam = state.camera.clone();
    cam.vertical_exaggeration = 2.0;
    let size = [800u32, 500u32];
    let img = fx.render(&state, &cam, size, &resident);
    save("markers_perspective_ve2.png", &img);
    for (n, node) in nodes.iter().enumerate() {
        let (px, vis) = cam.project(size, g.node_world_km(*node).to_array());
        assert!(vis);
        assert_eq!(img.at_px(px), svs_session::PICK_PALETTE[n], "pick {n} at {px:?}");
    }
    let (px, vis) = cam.project(size, fx.scene.rupture.as_ref().unwrap().hypocentre_km);
    assert!(vis);
    assert_eq!(img.at_px(px), svs_render::HYPOCENTRE_RGB, "hypocentre star");
}

#[test]
fn masked_nodes_are_grey_and_code_zero_draws_the_floor_colour() {
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let dims = g.shape;
    let frame = 20;
    let (_, data) = fx.volume(0, frame);
    let (q, comp) = codes(&data);
    // Code 0 ("below the floor") at a block of nodes.
    let floor_nodes = |n: [usize; 3]| (10..14).contains(&n[0]) && (8..12).contains(&n[1]);
    let with_floor =
        codes_frame(dims, comp, |n| if floor_nodes(n) { 0 } else { q[at(dims, n)].max(1) });
    // A mask texture (f16) marking another block.
    let masked = |n: [usize; 3]| (25..30).contains(&n[0]) && (20..26).contains(&n[1]);
    let mask_data: Vec<f16> = (0..dims.iter().product::<usize>())
        .map(|o| {
            let n = [o / (dims[1] * dims[2]), (o / dims[2]) % dims[1], o % dims[2]];
            f16::from_f32(if masked(n) { 1.0 } else { 0.0 })
        })
        .collect();
    let mask_frame = TexFrame { dims, buf: TexBuf::F16(mask_data) };
    let mask = ResidentStatic::upload(&fx.gpu, 0, &mask_frame).unwrap();
    let resident = ResidentView {
        volume: Some(upload_frame(&fx.gpu, 0, frame as u32, &with_floor)),
        mask: Some(mask),
        ..Default::default()
    };
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let k = 3;
    // Linear scale: s = 0 (LUT entry 0) only at the floor, so the floor colour is
    // distinguishable from the neighbours' values.
    let mut state =
        bare_state(&fx.scene, &[(Orientation::Depth { k: k as u32 }, SliceLayer::Wave)]);
    state.display.scale = Some(Scale::Linear);
    let (norm, _) = wave_normalisers(&fx.scene, &state);
    let lut = lut(&fx, state.display.kind);
    let img = fx.render(&state, &cam, size, &resident);
    save("mask_floor.png", &img);
    let coded = codes(&with_floor).0;
    let mut tally = Tally::default();
    let (mut floor, mut grey) = (0, 0);
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            let n = [i, j, k];
            let got = img.at_px(node_pixel(&cam, size, g.node_world_km(n)));
            if masked(n) {
                assert_eq!(got, colour::MASKED_RGB, "masked node {n:?}");
                grey += 1;
            } else if floor_nodes(n) {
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
    eprintln!("code-0 nodes drawn in the floor colour: {floor}; masked nodes grey: {grey}");
    tally.check("nodes away from the mask and the floor block", 0);
}

#[test]
fn vs_and_wave_over_vs() {
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let frame = 25;
    let (vol, data) = fx.volume(0, frame);
    let (peak, peak_data) = fx.static_field(StaticField::PeakMag, 0);
    let (vs, vs_data) = fx.static_field(StaticField::Vs, 0);
    let dims = data.dims;
    let vsv = f16_values(&vs_data);
    let resident =
        ResidentView { volume: Some(vol), peak: Some(peak), vs: Some(vs), ..Default::default() };
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let [p1, p99] = fx.scene.vs_range_m_s.unwrap();
    let vs_norm = vs_normaliser(p1, p99).unwrap();
    let k = 2;
    for (kind, opacity) in
        [(DisplayKind::Mag, 0.8f32), (DisplayKind::Mag, 1.0), (DisplayKind::PeakMag, 0.5)]
    {
        let (q, comp) = codes(if kind == DisplayKind::PeakMag { &peak_data } else { &data });
        for layer in [SliceLayer::Vs, SliceLayer::WaveOverVs { wave_opacity: opacity }] {
            let mut state = bare_state(&fx.scene, &[(Orientation::Depth { k }, layer)]);
            state.display.kind = kind;
            let (norm, _) = wave_normalisers(&fx.scene, &state);
            let img = fx.render(&state, &cam, size, &resident);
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
        svs_render::ResidentVolume::upload(&fx.gpu, 0, 0, &f16_frame),
        Err(svs_render::UploadError::NotCodes)
    ));
    let mut pd = dims;
    pd[0] = 1;
    let plane = TexFrame { dims: pd, buf: TexBuf::F16(vec![f16::ZERO; pd.iter().product()]) };
    assert!(ResidentPlane::upload(&fx.gpu, 1, 0, 0, 0, &plane).is_err());
    // Statics take either (Vs and the mask are f16).
    assert!(ResidentStatic::upload(&fx.gpu, 0, &f16_frame).is_ok());
}

#[test]
fn surface_uses_its_own_range_at_every_level_and_hides_under_a_top_depth_slice() {
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let frame = 20;
    let (vol, data) = fx.volume(0, frame);
    let (qv, cv) = codes(&data);
    let dims = data.dims;
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let kind = DisplayKind::Mag;
    let lut = lut(&fx, kind);
    let mut state = bare_state(&fx.scene, &[]);
    state.layers.surface = true;
    state.display.vmax = Some(0.002); // the volume's range: the surface must ignore it
    let (vol_norm, surf_norm) = wave_normalisers(&fx.scene, &state);
    assert_ne!(vol_norm.vmax, surf_norm.vmax);
    // Without a surface texture the surface samples the volume's top layer.
    let img = fx.render(
        &state,
        &cam,
        size,
        &ResidentView { volume: Some(vol.clone()), ..Default::default() },
    );
    save("surface_volume.png", &img);
    let mut tally = Tally::default();
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            let n = [i, j, 0];
            let got = img.at_px(node_pixel(&cam, size, g.node_world_km(n)));
            let s = node_s(&surf_norm, &cv, qv[at(dims, n)]);
            tally.add(classify(lut, s, got), || format!("{n:?}: s {s} got {got:?}"));
        }
    }
    tally.check("surface from the volume", 0);
    // The surface pyramid (factors [fi, fj, 1]), probed at its level node centres.
    for level in 0..fx.scene.levels.len() as u8 {
        let [fi, fj, _] = fx.scene.levels[usize::from(level)].factors;
        let surf = fx.store.read_surface(frame, level).unwrap();
        let sd = surf.dims;
        assert_eq!(sd, [g.shape[0].div_ceil(fi as usize), g.shape[1].div_ceil(fj as usize), 1]);
        let (qs, cs) = codes(&surf);
        let resident = ResidentView {
            surface: Some(upload_frame(&fx.gpu, level, frame as u32, &surf)),
            ..Default::default()
        };
        let img = fx.render(&state, &cam, size, &resident);
        save(&format!("surface_L{level}.png"), &img);
        let mut tally = Tally::default();
        for i in 0..sd[0] {
            for j in 0..sd[1] {
                let c = |m: usize, f: u32| m as f64 * f64::from(f) + (f64::from(f) - 1.0) / 2.0;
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
    // A visible depth slice at k = 0 replaces the surface (and uses the volume's range).
    let mut top = bare_state(&fx.scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Wave)]);
    top.layers.surface = true;
    top.display.vmax = Some(0.002);
    let resident = ResidentView { volume: Some(vol), ..Default::default() };
    let img = fx.render(&top, &cam, size, &resident);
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
    let (vol, _) = fx.volume(0, 30);
    let (vs, _) = fx.static_field(StaticField::Vs, 0);
    let resident = ResidentView { volume: Some(vol), vs: Some(vs), ..Default::default() };
    let mut state = svs_session::ViewState::with_sections(&fx.scene);
    state.layers.isochrones = true;
    state.time.time_s = 0.9;
    let size = [800u32, 500u32];
    let a = fx.render(&state, &state.camera, size, &resident);
    let b = fx.render(&state, &state.camera, size, &resident);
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
        let img = fx.render(&state, &cam, size, &ResidentView::default());
        let px = node_pixel(&cam, size, g.node_world_km([20, 18, 5]));
        assert_eq!(img.at_px(px), colour::MASKED_RGB, "{layer:?}");
    }
}

/// WP-TOPO2: markers are depth-tested. The hypocentre under the top face draws in the
/// occluded style (no pixel of its inner star in the full colour, but its outline is
/// there); with the face below it (a cut past the hypocentre) it draws normally. A pick on
/// the face itself wins the depth test (normal style), also on the relief.
#[test]
fn markers_behind_surfaces_draw_in_the_occluded_style() {
    for hill in [false, true] {
        let fx = if hill {
            Fixture::with_store(svs_store::SyntheticStore::analytic().with_hill(100.0, 1000.0))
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
            let mut state =
                bare_state(&fx.scene, &[(Orientation::Depth { k }, SliceLayer::Relief)]);
            state.layers.hypocentre = true;
            state.layers.pick_markers = true;
            let node = [10usize, 25, k as usize];
            let p = g.node_world_km(node).to_array();
            state.picks.push(Pick {
                id: 1,
                target: PickTarget::Slice { id: 1 },
                node: node.map(|x| x as u32),
                node_km: p,
                hit_km: p,
                colour: svs_session::PICK_PALETTE[0],
                label: String::new(),
            });
            let img = fx.render(&state, &cam, size, &ResidentView::default());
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
            // The pick on the face: normal style at its centre.
            let (pc, _) = cam.project(size, {
                let q = DVec3::from_array(p);
                fx.scene.topography.as_ref().map_or(q, |t| t.displace_km(q)).to_array()
            });
            let pick_ok = img.at_px(pc) == svs_session::PICK_PALETTE[0];
            (inner_full, ring_full, pick_ok)
        };
        let (inner, ring, pick) = star(0);
        assert!(inner == 0 && ring > 0, "hill {hill}: hidden star inner {inner}, ring {ring}");
        assert!(pick, "hill {hill}: pick on the top face hidden");
        let (inner, _, pick) = star(kh + 2);
        assert!(inner == 5, "hill {hill}: exposed star inner {inner}");
        assert!(pick, "hill {hill}: pick on the deep face hidden");
    }
}

/// §31: the Vs overlay from Vs decoded from u8 log codes (min..max of the scene in 255
/// steps) is within two Vs-LUT entries of the overlay from the float Vs, pixel by pixel.
#[test]
fn vs_overlay_from_codes_matches_the_float_path() {
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let (vs, vs_data) = fx.static_field(StaticField::Vs, 0);
    let float = f16_values(&vs_data);
    let (lo, hi) = float.iter().fold((f64::MAX, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
    let lut16 = svs_store::vs_decode_lut(lo, hi);
    let coded: Vec<f16> =
        float.iter().map(|&v| lut16[usize::from(svs_store::vs_encode(v, lo, hi))]).collect();
    let coded_frame = TexFrame { dims: vs_data.dims, buf: TexBuf::F16(coded.clone()) };
    let vs_coded = ResidentStatic::upload(&fx.gpu, 0, &coded_frame).unwrap();
    let size = [304u32, 336u32];
    let cam = map_camera(&fx.scene, KPP, size);
    let [p1, p99] = fx.scene.vs_range_m_s.unwrap();
    let vs_norm = vs_normaliser(p1, p99).unwrap();
    let k = 2;
    let state = bare_state(&fx.scene, &[(Orientation::Depth { k }, SliceLayer::Vs)]);
    let render = |vs: ResidentStatic| {
        fx.render(&state, &cam, size, &ResidentView { vs: Some(vs), ..Default::default() })
    };
    let (a, b) = (render(vs), render(vs_coded));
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

/// §31: a side face drawn from a level-1 plane (the finest volume level of a store whose
/// volume starts at level 1) meets the top face drawn from the level-0 surface along
/// their shared edge, at VE 1 and 3: both are clipped to the same level-0 node box, so no
/// background pixel lies on the edge.
#[test]
fn level_one_side_face_meets_the_level_zero_surface() {
    use svs_render::{BACKGROUND_RGB, DrawClips, RenderTarget, ViewInputs};
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let frame = 20;
    let last = g.shape.map(|n| n - 1);
    let (lo, hi) = (g.node_world_km([0, 0, 0]), g.node_world_km(last));
    let bx = [lo.min(hi).to_array(), lo.max(hi).to_array()];
    let f = fx.scene.levels[1].factors;
    assert!(f[0] > 1, "the fixture's level 1 is coarser along i");
    let li = plane_index_at_level(&g, &g.level_grid(f), Axis::X, last[0]);
    let t = fx.store.read_plane(Axis::X, li, frame, 1).unwrap();
    let plane = ResidentPlane::upload(&fx.gpu, 1, 1, li as u32, frame as u32, &t).unwrap();
    let surface = fx.store.read_surface(frame, 0).unwrap();
    let resident = ResidentView {
        planes: vec![plane],
        surface: Some(upload_frame(&fx.gpu, 0, frame as u32, &surface)),
        ..Default::default()
    };
    let mut state =
        bare_state(&fx.scene, &[(Orientation::EastWest { i: last[0] as u32 }, SliceLayer::Wave)]);
    state.layers.surface = true;
    let clips = DrawClips { slices: vec![(1, bx)], surface: Some(bx) };
    let size = [512u32, 400];
    let centre = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    for (yaw, pitch, ve) in [(0.0, 30.0, 1.0), (20.0, 35.0, 3.0), (-35.0, 20.0, 3.0)] {
        let mut cam = ortho_camera(centre, yaw, pitch, 0.03, size);
        cam.vertical_exaggeration = ve;
        let target = RenderTarget::new(&fx.gpu, size);
        let view = ViewInputs { state: &state, camera: &cam, size };
        fx.renderer.draw_clipped(&fx.gpu, &target, &view, &resident, &clips);
        let img = Image { w: size[0], h: size[1], rgba: target.read_rgba(&fx.gpu) };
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

/// WP-L1: a block one node deep in k (surface frame, depth plane, surface static) with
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

/// WP-L2: a cropped surface frame (and a cropped depth plane) is drawn where its texels
/// are, exactly as the whole frame there; the rest of the face from the coarse volume, as
/// without the frame; and no pixel of the face is left blank.
#[test]
fn cropped_textures_draw_in_place_with_the_coarse_volume_around_them() {
    use svs_render::BACKGROUND_RGB;
    let fx = Fixture::new();
    let g = fx.scene.grid;
    let frame = 20;
    let coarse = (fx.scene.levels.len() - 1) as u8;
    let (vol, _) = fx.volume(coarse, frame);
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
        let whole_t = if depth_plane {
            fx.store.read_plane(Axis::Z, 0, frame, 0).unwrap()
        } else {
            fx.store.read_surface(frame, 0).unwrap()
        };
        let part_t = svs_store::crop_frame(&whole_t, Axis::Z, crop);
        assert_eq!(part_t.dims, [16, 16, 1]);
        let id = state.slices.first().map_or(0, |s| s.id);
        let resident = |t: Option<&TexFrame>, offset: [u32; 2]| {
            let mut r = ResidentView { volume: Some(vol.clone()), ..Default::default() };
            if let Some(t) = t {
                if depth_plane {
                    let mut p = ResidentPlane::upload(&fx.gpu, id, 0, 0, frame as u32, t).unwrap();
                    p.offset = offset;
                    r.planes.push(p);
                } else {
                    let mut s = upload_frame(&fx.gpu, 0, frame as u32, t);
                    s.offset = offset;
                    r.surface = Some(s);
                }
            }
            r
        };
        let whole = fx.render(&state, &cam, size, &resident(Some(&whole_t), [0, 0]));
        let coarse_only = fx.render(&state, &cam, size, &resident(None, [0, 0]));
        let cropped = fx.render(&state, &cam, size, &resident(Some(&part_t), [8, 12]));
        save(if depth_plane { "cropped_plane.png" } else { "cropped_surface.png" }, &cropped);
        let (mut inside, mut outside) = (0, 0);
        for i in 0..g.shape[0] {
            for j in 0..g.shape[1] {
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
