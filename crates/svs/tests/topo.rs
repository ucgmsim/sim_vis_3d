//! Relief on the hill of the multi-grid fixture store (`fake_multigrid`):
//! silhouette height against the model at VE 1 and 3 and at far zoom (shared edges:
//! `render.rs`), hill-shading only on slopes, culling on the displaced top face.

mod common;

use common::*;
use glam::DVec3;
use svs::camera::Camera;
use svs::render::BACKGROUND_RGB;
use svs::state::{SliceLayer, ViewState};
use svs_store::Axis;

fn camera(target: DVec3, yaw: f64, pitch: f64, km_per_px: f64, size: [u32; 2], ve: f64) -> Camera {
    Camera { vertical_exaggeration: ve, ..ortho_camera(target, yaw, pitch, km_per_px, size) }
}

fn is_bg(c: [u8; 3]) -> bool {
    c == BACKGROUND_RGB
}

/// The top face as a bare-relief depth slice at k = 0.
fn relief_top(fx: &Fixture) -> ViewState {
    bare_state(&fx.scene, &[(Axis::Z, 0, SliceLayer::Relief)])
}

#[test]
fn silhouette_height_matches_the_model_at_ve_1_and_3() {
    let fx = Fixture::multigrid();
    let topo = fx.scene.topography.clone().expect("hill");
    let g = fx.scene.grid;
    let state = relief_top(&fx);
    let size = [480u32, 400];
    let centre = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    for ve in [1.0, 3.0] {
        let cam = camera(DVec3::new(centre.x, centre.y, 0.6), 30.0, 0.0, 0.025, size, ve);
        let img = fx.render(&state, &cam, size, none);
        img.save(&sample_path(&format!("topo_silhouette_ve{ve}.png")));
        // Expected: the highest projected point per pixel column of the drawn mesh: its
        // vertices are the model at the cell-box lattice (one level-0 cell apart), linear
        // between them; sampled along every lattice line.
        let mut top = vec![f64::INFINITY; size[0] as usize];
        let (ni, nj) = (g.shape[0], g.shape[1]);
        let vertex = |a: usize, b: usize| {
            topo.displace_km(g.node_world_km_f64([a as f64 - 0.5, b as f64 - 0.5, 0.0]))
        };
        let mut add = |p: DVec3| {
            let (px, _) = cam.project(size, p.to_array());
            let c = (px[0] + 0.5).floor();
            if (0.0..f64::from(size[0])).contains(&c) {
                top[c as usize] = top[c as usize].min(px[1]);
            }
        };
        for a in 0..=ni {
            for b in 0..=nj {
                let p = vertex(a, b);
                for q in [(a < ni).then(|| vertex(a + 1, b)), (b < nj).then(|| vertex(a, b + 1))]
                    .into_iter()
                    .flatten()
                {
                    for s in 0..=32 {
                        add(p + (q - p) * (f64::from(s) / 32.0));
                    }
                }
            }
        }
        let mut checked = 0;
        for x in 0..size[0] as usize {
            // Skip columns near the sheet's ends, where the silhouette is an edge.
            if !top[x].is_finite()
                || !top.get(x.wrapping_sub(4)).is_some_and(|t| t.is_finite())
                || !top.get(x + 4).is_some_and(|t| t.is_finite())
            {
                continue;
            }
            let got = (0..size[1] as i64).find(|&y| !is_bg(img.rgb(x as i64, y))).expect("column");
            // The first row whose pixel centre (integer coordinate) the mesh covers.
            let want = top[x].ceil() as i64;
            assert!((got - want).abs() <= 1, "VE {ve} column {x}: top pixel {got}, model {want}");
            checked += 1;
        }
        assert!(checked > 200, "VE {ve}: only {checked} columns checked");
        // The relief is visible: the peak stands well above the plain.
        let rise = top.iter().filter(|t| t.is_finite()).fold(f64::MIN, |a, t| a.max(*t))
            - top.iter().fold(f64::MAX, |a, t| a.min(*t));
        let [lo_m, hi_m] = topo.elevation_range_m();
        let want_rise = (hi_m - lo_m) / 1000.0 * ve / 0.025;
        assert!(rise > 0.8 * want_rise, "VE {ve}: rise {rise} px of ~{want_rise}");
    }
}

#[test]
fn shading_changes_pixels_only_on_slopes() {
    let fx = Fixture::multigrid();
    let topo = fx.scene.topography.clone().unwrap();
    let g = fx.scene.grid;
    let size = [304u32, 336];
    let cam = map_camera(&fx.scene, 0.025, size);
    let mut state = relief_top(&fx);
    state.display.relief_shading = 0.0;
    let flat = fx.render(&state, &cam, size, none);
    state.display.relief_shading = 1.0;
    let shaded = fx.render(&state, &cam, size, none);
    shaded.save(&sample_path("topo_shaded_map.png"));
    // Flat ground gets the uniform sky lift of Topography::shade_rgb with n = Z;
    // anything else is the slope term.
    let light = svs_store::Topography::light_world(&fx.scene.georef);
    let flat_shade = |c: [u8; 3]| {
        let f =
            svs_store::Topography::shade_rgb(c.map(|v| f64::from(v) / 255.0), DVec3::Z, light, 1.0);
        f.map(|v| (v * 255.0).round() as i32)
    };
    let mut changed = 0;
    for y in 0..size[1] as i64 {
        for x in 0..size[0] as i64 {
            let (a, b) = (flat.rgb(x, y), shaded.rgb(x, y));
            if is_bg(a) {
                assert_eq!(a, b);
                continue;
            }
            // Map view: the pixel's world (X, Y); the ground slope there.
            let r = cam.ray_through_pixel(size, [x as f64, y as f64]);
            let [fi, fj, _] = topo.fractional_ijk(r.origin_km);
            let d = 0.5;
            let si = (topo.elevation_at(0, fi + d, fj) - topo.elevation_at(0, fi - d, fj))
                / (2.0 * d * g.h_m[0]);
            let sj = (topo.elevation_at(0, fi, fj + d) - topo.elevation_at(0, fi, fj - d))
                / (2.0 * d * g.h_m[1]);
            let slope = si.hypot(sj);
            let e = flat_shade(a);
            let off = (0..3).map(|c| (e[c] - i32::from(b[c])).abs()).max().unwrap_or(0);
            // (Outline pixels are never shaded: a == b there.)
            if a != b && off > 1 {
                changed += 1;
                assert!(
                    slope > 1e-3,
                    "pixel ({x}, {y}) changed on near-flat ground (slope {slope}): {a:?} -> {b:?}, flat lift {e:?}, fi {fi} fj {fj}"
                );
            }
        }
    }
    assert!(changed > 2000, "only {changed} pixels shaded");
    // Flat stores ignore the setting.
    let fl = Fixture::new();
    let mut s = bare_state(&fl.scene, &[(Axis::Z, 0, SliceLayer::Relief)]);
    let one = fl.render(&s, &map_camera(&fl.scene, 0.025, size), size, none);
    s.display.relief_shading = 1.0;
    let two = fl.render(&s, &map_camera(&fl.scene, 0.025, size), size, none);
    assert_eq!(one.rgba, two.rgba);
}

/// The relief reads on the wavefield's floor colour (near black) and does not
/// wash out the top of the LUT; strength 0 draws the unshaded colours exactly.
#[test]
fn relief_reads_on_dark_floor_colours() {
    let fx = Fixture::multigrid();
    let size = [304u32, 336];
    let cam = map_camera(&fx.scene, 0.025, size);
    // The shading slope scales with VE: exaggerate this store's relief to ~1 km.
    let [lo_m, hi_m] = fx.scene.topography.as_ref().unwrap().elevation_range_m();
    let mut cam = cam;
    cam.vertical_exaggeration = (1000.0 / (hi_m - lo_m)).max(1.0);
    let mut state = bare_state(&fx.scene, &[(Axis::Z, 0, SliceLayer::Wave)]);
    let luma =
        |c: [u8; 3]| 0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]);
    let lumas = |img: &Image| -> Vec<f64> {
        let mut v = Vec::new();
        for y in 0..size[1] as i64 {
            for x in 0..size[0] as i64 {
                if !is_bg(img.rgb(x, y)) {
                    v.push(luma(img.rgb(x, y)));
                }
            }
        }
        v.sort_by(f64::total_cmp);
        v
    };
    // Floor: every node far below vmax / 10^decades.
    state.display.vmax = Some(1e12);
    state.display.relief_shading = 0.0;
    let flat = fx.render(&state, &cam, size, all);
    state.display.relief_shading = 1.0;
    let shaded = fx.render(&state, &cam, size, all);
    shaded.save(&sample_path("topo_shaded_floor.png"));
    let (lf, ls) = (lumas(&flat), lumas(&shaded));
    assert!(lf.len() > 50_000 && lf.len() == ls.len());
    assert!(lf[lf.len() * 95 / 100] - lf[lf.len() * 5 / 100] < 1.0, "unshaded floor not uniform");
    let spread = ls[ls.len() * 95 / 100] - ls[ls.len() * 5 / 100];
    assert!(spread > 25.0, "relief on the floor colour spans only {spread} luma codes");
    // Strength 0 equals a render with shading never requested (flag off): exact.
    state.display.relief_shading = 0.0;
    assert_eq!(fx.render(&state, &cam, size, all).rgba, flat.rgba);
    // Top of the LUT: the median pixel (flat ground) moves by at most a few codes.
    state.display.vmax = Some(1e-12);
    let hi0 = lumas(&fx.render(&state, &cam, size, all));
    state.display.relief_shading = 1.0;
    let hi1 = lumas(&fx.render(&state, &cam, size, all));
    let (m0, m1) = (hi0[hi0.len() / 2], hi1[hi1.len() / 2]);
    assert!(m0 > 200.0 && (m1 - m0).abs() <= 8.0, "bright median {m0} -> {m1}");
}

/// The highest projected row per pixel column of the drawn relief mesh at full resolution:
/// its vertices are the model at the cell-box lattice (one level-0 cell apart), linear
/// between them; sampled along every lattice line.
fn model_top(cam: &Camera, size: [u32; 2], fx: &Fixture) -> Vec<f64> {
    let topo = fx.scene.topography.clone().expect("hill");
    let g = fx.scene.grid;
    let mut top = vec![f64::INFINITY; size[0] as usize];
    let (ni, nj) = (g.shape[0], g.shape[1]);
    let vertex = |a: usize, b: usize| {
        topo.displace_km(g.node_world_km_f64([a as f64 - 0.5, b as f64 - 0.5, 0.0]))
    };
    let mut add = |p: DVec3| {
        let (px, _) = cam.project(size, p.to_array());
        let c = (px[0] + 0.5).floor();
        if (0.0..f64::from(size[0])).contains(&c) {
            top[c as usize] = top[c as usize].min(px[1]);
        }
    };
    for a in 0..=ni {
        for b in 0..=nj {
            let p = vertex(a, b);
            for q in [(a < ni).then(|| vertex(a + 1, b)), (b < nj).then(|| vertex(a, b + 1))]
                .into_iter()
                .flatten()
            {
                for s in 0..=32 {
                    add(p + (q - p) * (f64::from(s) / 32.0));
                }
            }
        }
    }
    top
}

/// Columns (away from the sheet's ends) whose first drawn row is off the model's by more
/// than `tol` px, and the number of columns checked.
fn silhouette_errors(img: &Image, top: &[f64], tol: i64) -> (Vec<String>, usize) {
    let (mut bad, mut checked) = (Vec::new(), 0);
    for x in 0..top.len() {
        if !top[x].is_finite()
            || !top.get(x.wrapping_sub(4)).is_some_and(|t| t.is_finite())
            || !top.get(x + 4).is_some_and(|t| t.is_finite())
        {
            continue;
        }
        let got = (0..img.h as i64).find(|&y| !is_bg(img.rgb(x as i64, y))).expect("column");
        // The first row whose pixel centre (integer coordinate) the mesh covers.
        let want = top[x].ceil() as i64;
        if (got - want).abs() > tol {
            bad.push(format!("column {x}: top pixel {got}, model {want}"));
        }
        checked += 1;
    }
    (bad, checked)
}

/// The relief mesh coarsens with the zoom, but its silhouette stays on the model's: at far
/// zoom (0.1 and 0.2 km per pixel, a 200 m cell spans 2 and 1 px, VE 3) every column's top
/// pixel is within one pixel of the full-resolution mesh's.
#[test]
fn relief_silhouette_holds_at_far_zoom() {
    let fx = Fixture::multigrid();
    let g = fx.scene.grid;
    let state = relief_top(&fx);
    let size = [480u32, 400];
    let centre = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    for kpp in [0.1, 0.2] {
        let cam = camera(DVec3::new(centre.x, centre.y, 0.6), 30.0, 0.0, kpp, size, 3.0);
        let img = fx.render(&state, &cam, size, none);
        let (bad, checked) = silhouette_errors(&img, &model_top(&cam, size, &fx), 1);
        assert!(checked > 25, "{kpp} km/px: only {checked} columns checked");
        assert!(
            bad.is_empty(),
            "{kpp} km/px: {} of {checked} columns off: {:?}",
            bad.len(),
            &bad[..bad.len().min(5)]
        );
    }
}

/// Culling uses the displaced top face: a low, narrow VE-5 camera aimed above the flat
/// block sees only a hill's upper flank and draws it, where the flat store draws nothing.
#[test]
fn a_low_camera_draws_the_hill_flank_above_the_flat_block() {
    let flat = Fixture::new();
    let mut scene = flat.scene.clone();
    let hill = svs_store::Topography::synthetic_hill(scene.grid, 0.0, 1500.0);
    scene.topography = Some(std::sync::Arc::new(hill));
    let hill = Fixture::with_scene(flat.store.clone(), scene);
    let g = flat.scene.grid;
    let c = (g.node_world_km([0, 0, 0]) + g.node_world_km(g.shape.map(|n| n - 1))) / 2.0;
    let cam = Camera {
        target_km: [c.x, c.y, 1.2],
        yaw_deg: 180.0,
        pitch_deg: 0.0,
        distance_km: 60.0,
        projection: svs::camera::Projection::Perspective { fov_y_deg: 4.0 },
        vertical_exaggeration: 5.0,
    };
    let size = [480u32, 300];
    let render = |fx: &Fixture| {
        let state = bare_state(&fx.scene, &[]);
        let plan = fx.block_plan(&state, &cam, size);
        fx.draw(&state, &cam, size, &plan, &fx.textures(&plan, all))
    };
    let (f, h) = (render(&flat), render(&hill));
    h.save(&sample_path("topo_low_flank.png"));
    let total = (size[0] * size[1]) as usize;
    assert_eq!(f.background_pixels(), total, "the flat block is below the view");
    let drawn = total - h.background_pixels();
    assert!(drawn * 50 > total, "the hill flank is drawn: {drawn} of {total} px");
}

/// Zero relief is a no-op. The flat store (`topography() == None`, the pre-topography
/// code path) and the same scene given an all-zero elevation grid (the relief mesh path,
/// displacement 0) draw identical block-face pixels, with the default
/// hill-shading strength, in a perspective view at VE 3 and in map view.
#[test]
fn zero_relief_draws_the_flat_pixels() {
    let flat = Fixture::new();
    let zero = zero_relief(&flat);
    assert!(flat.scene.topography.is_none() && zero.scene.topography.is_some());
    let g = flat.scene.grid;
    let faces = [
        (Axis::Z, 0, SliceLayer::Wave),
        (Axis::X, 0, SliceLayer::Wave),
        (Axis::Y, 0, SliceLayer::Wave),
        (Axis::X, g.shape[0] as u32 - 1, SliceLayer::Vs),
    ];
    let size = [400u32, 320];
    let mut persp = ViewState::initial(&flat.scene).camera;
    persp.vertical_exaggeration = 3.0;
    persp.yaw_deg = 200.0;
    for (name, cam) in [("perspective", persp), ("map", map_camera(&flat.scene, 0.025, size))] {
        let render = |fx: &Fixture| {
            let mut state = bare_state(&fx.scene, &faces);
            state.set_frame(&fx.scene, 20);
            assert!(state.display.relief_shading > 0.0);
            fx.render(&state, &cam, size, all)
        };
        let (a, b) = (render(&flat), render(&zero));
        a.save(&sample_path(&format!("zero_relief_{name}_flat.png")));
        b.save(&sample_path(&format!("zero_relief_{name}_zero.png")));
        // Not bit-identical: the mesh path computes each fragment's texture position from
        // a lattice of small triangles instead of one quad, so f32 rounding flips the
        // nearest-node "floor" test and LUT index at a few texel boundaries. Every such pixel
        // must be one LUT step off or show a colour of the flat render within one pixel (a sub-pixel shift of the
        // texture, not a geometric change), they stay below 1 % of the
        // face pixels and silhouette changes below 0.1 %.
        let (w, h) = (size[0] as i64, size[1] as i64);
        let (mut differ, mut drawn, mut sil) = (0usize, 0usize, 0usize);
        for y in 0..h {
            for x in 0..w {
                let (p, q) = (a.rgb(x, y), b.rgb(x, y));
                if is_bg(p) != is_bg(q) {
                    sil += 1;
                    continue;
                }
                if is_bg(p) {
                    continue;
                }
                drawn += 1;
                if p != q {
                    differ += 1;
                    let lut_step = (0..3).all(|c| (i32::from(p[c]) - i32::from(q[c])).abs() <= 8);
                    let near = lut_step
                        || (-1..=1).any(|dy| {
                            (-1..=1).any(|dx| {
                                let (u, v) = (x + dx, y + dy);
                                u >= 0 && v >= 0 && u < w && v < h && a.rgb(u, v) == q
                            })
                        });
                    assert!(
                        near,
                        "{name}: ({x}, {y}) {q:?} is no colour of the flat render near {p:?}"
                    );
                }
            }
        }
        assert!(drawn > 20_000, "{name}: only {drawn} face pixels");
        eprintln!(
            "{name}: {differ} of {drawn} face pixels differ (texel rounding), {sil} at the silhouette"
        );
        assert!(differ * 100 < drawn, "{name}: {differ} of {drawn} face pixels differ");
        // Rasterising many small triangles instead of two may move an edge pixel.
        assert!(sil * 1000 < drawn, "{name}: {sil} silhouette pixels differ");
    }
}

/// `fx`'s scene with an all-zero elevation grid: layer depth d(k) the flat node depths,
/// weight linear in k.
fn zero_relief(fx: &Fixture) -> Fixture {
    let mut scene = fx.scene.clone();
    let g = scene.grid;
    let [ni, nj, nk] = g.shape;
    let depth = (0..nk).map(|k| (g.origin_m[2] + k as f64 * g.h_m[2]) as f32).collect();
    let weight = (0..nk).map(|k| 1.0 - k as f32 / (nk.max(2) - 1) as f32).collect();
    let topo = svs_store::Topography::new(g, vec![0.0; ni * nj], depth, weight).unwrap();
    scene.topography = Some(std::sync::Arc::new(topo));
    scene.curvilinear = true;
    Fixture::with_scene(fx.store.clone(), scene)
}
