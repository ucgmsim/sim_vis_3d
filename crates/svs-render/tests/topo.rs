//! WP-TOPO: relief on the synthetic store's analytic hill (`SyntheticStore::with_hill`):
//! silhouette height against the model at VE 1 and 3, shared edges without cracks,
//! hill-shading only on slopes, picking on the displaced surface.

mod common;

use common::*;
use glam::DVec3;
use svs_core::{Camera, Projection, Ray};
use svs_render::{BACKGROUND_RGB, DrawClips, RenderTarget, ResidentView, ViewInputs};
use svs_session::{Orientation, PickTarget, SliceLayer, ViewState};
use svs_store::SyntheticStore;

const BASE_M: f64 = 100.0;
const PEAK_M: f64 = 1000.0;

fn hill() -> Fixture {
    Fixture::with_store(SyntheticStore::analytic().with_hill(BASE_M, PEAK_M))
}

fn camera(target: DVec3, yaw: f64, pitch: f64, km_per_px: f64, size: [u32; 2], ve: f64) -> Camera {
    Camera {
        target_km: target.to_array(),
        yaw_deg: yaw,
        pitch_deg: pitch,
        distance_km: 60.0,
        projection: Projection::Orthographic { height_km: km_per_px * f64::from(size[1]) },
        vertical_exaggeration: ve,
    }
}

fn render_clipped(
    fx: &Fixture,
    state: &ViewState,
    cam: &Camera,
    size: [u32; 2],
    clips: &DrawClips,
) -> Image {
    let target = RenderTarget::new(&fx.gpu, size);
    let view = ViewInputs { state, camera: cam, size };
    fx.renderer.draw_clipped(&fx.gpu, &target, &view, &ResidentView::default(), clips);
    Image { w: size[0], h: size[1], rgba: target.read_rgba(&fx.gpu) }
}

fn is_bg(c: [u8; 3]) -> bool {
    c == BACKGROUND_RGB
}

/// The top face as a bare-relief depth slice at k = 0.
fn relief_top(fx: &Fixture) -> ViewState {
    bare_state(&fx.scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Relief)])
}

#[test]
fn silhouette_height_matches_the_model_at_ve_1_and_3() {
    let fx = hill();
    let topo = fx.scene.topography.clone().expect("hill");
    let g = fx.scene.grid;
    let state = relief_top(&fx);
    let size = [480u32, 400];
    let centre = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    for ve in [1.0, 3.0] {
        let cam = camera(DVec3::new(centre.x, centre.y, 0.6), 30.0, 0.0, 0.025, size, ve);
        let img = fx.render(&state, &cam, size, &ResidentView::default());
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
        let want_rise = (PEAK_M - 0.0) / 1000.0 * ve / 0.025;
        assert!(rise > 0.8 * want_rise, "VE {ve}: rise {rise} px of ~{want_rise}");
    }
}

#[test]
fn top_and_side_faces_share_their_edge_without_cracks() {
    let fx = hill();
    let topo = fx.scene.topography.clone().unwrap();
    let g = fx.scene.grid;
    let last = g.shape.map(|n| n - 1);
    let a = g.node_world_km([0, 0, 0]);
    let b = g.node_world_km(last);
    let bx = [a.min(b).to_array(), a.max(b).to_array()];
    // Top face (k = 0) and the i = last face (world Y = max), clipped to the node box as
    // the engine's block faces are.
    let mut state = bare_state(
        &fx.scene,
        &[
            (Orientation::Depth { k: 0 }, SliceLayer::Relief),
            (Orientation::EastWest { i: last[0] as u32 }, SliceLayer::Relief),
        ],
    );
    state.display.relief_shading = 0.0;
    let clips = DrawClips { slices: vec![(1, bx), (2, bx)], surface: None };
    let size = [512u32, 400];
    let centre = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    for (yaw, ve) in [(0.0, 1.0), (20.0, 3.0), (-35.0, 3.0)] {
        // Looking from +Y (the side face's outward normal) and from above.
        let cam = camera(DVec3::new(centre.x, centre.y, -1.0), yaw, 35.0, 0.03, size, ve);
        let img = render_clipped(&fx, &state, &cam, size, &clips);
        img.save(&sample_path(&format!("topo_edge_yaw{yaw}_ve{ve}.png")));
        let mut checked = 0;
        for s in 1..400 {
            let x = bx[0][0] + (bx[1][0] - bx[0][0]) * f64::from(s) / 400.0;
            let p = topo.displace_km(DVec3::new(x, bx[1][1], bx[1][2]));
            let (px, vis) = cam.project(size, p.to_array());
            if !vis {
                continue;
            }
            let (cx, cy) = ((px[0] + 0.5).floor() as i64, (px[1] + 0.5).floor() as i64);
            for dy in -1..=1 {
                let c = img.rgb(cx, cy + dy);
                assert!(
                    !is_bg(c),
                    "yaw {yaw} VE {ve}: background at ({cx}, {}) on the edge",
                    cy + dy
                );
            }
            checked += 1;
        }
        assert!(checked > 300, "{checked}");
    }
}

#[test]
fn shading_changes_pixels_only_on_slopes() {
    let fx = hill();
    let topo = fx.scene.topography.clone().unwrap();
    let g = fx.scene.grid;
    let size = [304u32, 336];
    let cam = map_camera(&fx.scene, 0.025, size);
    let mut state = relief_top(&fx);
    state.display.relief_shading = 0.0;
    let flat = fx.render(&state, &cam, size, &ResidentView::default());
    state.display.relief_shading = 1.0;
    let shaded = fx.render(&state, &cam, size, &ResidentView::default());
    shaded.save(&sample_path("topo_shaded_map.png"));
    // WP-TOPO2: flat ground gets the uniform sky lift of Topography::shade_rgb with n = Z;
    // anything else is the slope term.
    let light = svs_core::Topography::light_world(&fx.scene.georef);
    let flat_shade = |c: [u8; 3]| {
        let f =
            svs_core::Topography::shade_rgb(c.map(|v| f64::from(v) / 255.0), DVec3::Z, light, 1.0);
        f.map(|v| (v * 255.0).round() as i32)
    };
    let (mut changed, mut steep_unchanged_ok) = (0, 0);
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
            } else if slope > 0.2 {
                steep_unchanged_ok += 1;
            }
        }
    }
    assert!(changed > 2000, "only {changed} pixels shaded");
    // Flat stores ignore the setting.
    let fl = Fixture::new();
    let mut s = bare_state(&fl.scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Relief)]);
    let one = fl.render(&s, &map_camera(&fl.scene, 0.025, size), size, &ResidentView::default());
    s.display.relief_shading = 1.0;
    let two = fl.render(&s, &map_camera(&fl.scene, 0.025, size), size, &ResidentView::default());
    assert_eq!(one.rgba, two.rgba);
    let _ = steep_unchanged_ok;
}

#[test]
fn picks_on_the_hill_return_the_node() {
    let fx = hill();
    let topo = fx.scene.topography.clone().unwrap();
    let g = fx.scene.grid;
    let mut state = bare_state(&fx.scene, &[]);
    state.layers.surface = true;
    for node in [[20usize, 18, 0], [14, 20, 0], [30, 5, 0], [5, 30, 0]] {
        let p = topo.displace_km(g.node_world_km(node));
        for dir in
            [DVec3::new(0.0, 0.0, -1.0), DVec3::new(0.4, -0.3, -0.5), DVec3::new(-0.6, 0.2, -0.3)]
        {
            let ray = Ray { origin_km: p - dir * 30.0, dir };
            let hit = svs_render::pick(&fx.scene, &fx.statics, &state, &ray).expect("hit");
            assert_eq!(hit.target, PickTarget::Surface);
            assert!(near(hit.node, node), "{node:?} along {dir}: picked {:?}", hit.node);
            assert!((DVec3::from_array(hit.hit_km) - p).length() < 0.25, "{:?} vs {p}", hit.hit_km);
        }
    }
    // A side section (i = 25): a horizontal ray at a depth below the hill's flank.
    let state = bare_state(&fx.scene, &[(Orientation::EastWest { i: 25 }, SliceLayer::Wave)]);
    let node = [25usize, 12, 6];
    let p = topo.displace_km(g.node_world_km(node));
    let ray = Ray { origin_km: p + DVec3::new(0.0, 20.0, 0.0), dir: DVec3::new(0.0, -1.0, 0.0) };
    let hit = svs_render::pick(&fx.scene, &fx.statics, &state, &ray).expect("side hit");
    assert_eq!(hit.target, PickTarget::Slice { id: 1 });
    assert!(near(hit.node, node), "picked {:?}", hit.node);
}

/// Whether two nodes are within ±1 on every axis.
fn near(a: [u32; 3], b: [usize; 3]) -> bool {
    a.iter().zip(b).all(|(&a, b)| (i64::from(a) - b as i64).abs() <= 1)
}

/// WP-TOPO2: the relief reads on the wavefield's floor colour (near black) and does not
/// wash out the top of the LUT; strength 0 draws the unshaded colours exactly.
#[test]
fn relief_reads_on_dark_floor_colours() {
    let fx = hill();
    let size = [304u32, 336];
    let cam = map_camera(&fx.scene, 0.025, size);
    let (vol, _) = fx.volume(0, 0);
    let resident = ResidentView { volume: Some(vol), ..Default::default() };
    let mut state = bare_state(&fx.scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Wave)]);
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
    let flat = fx.render(&state, &cam, size, &resident);
    state.display.relief_shading = 1.0;
    let shaded = fx.render(&state, &cam, size, &resident);
    shaded.save(&sample_path("topo_shaded_floor.png"));
    let (lf, ls) = (lumas(&flat), lumas(&shaded));
    assert!(lf.len() > 50_000 && lf.len() == ls.len());
    assert!(lf[lf.len() * 95 / 100] - lf[lf.len() * 5 / 100] < 1.0, "unshaded floor not uniform");
    let spread = ls[ls.len() * 95 / 100] - ls[ls.len() * 5 / 100];
    assert!(spread > 40.0, "relief on the floor colour spans only {spread} luma codes");
    // Strength 0 equals a render with shading never requested (flag off): exact.
    state.display.relief_shading = 0.0;
    assert_eq!(fx.render(&state, &cam, size, &resident).rgba, flat.rgba);
    // Top of the LUT: the median pixel (flat ground) moves by at most a few codes.
    state.display.vmax = Some(1e-12);
    let hi0 = lumas(&fx.render(&state, &cam, size, &resident));
    state.display.relief_shading = 1.0;
    let hi1 = lumas(&fx.render(&state, &cam, size, &resident));
    let (m0, m1) = (hi0[hi0.len() / 2], hi1[hi1.len() / 2]);
    assert!(m0 > 200.0 && (m1 - m0).abs() <= 8.0, "bright median {m0} -> {m1}");
}

/// WP-TOPO2: the relief mesh resolution follows the screen: horizontal cells of more than
/// 2 px (never finer than one vertex per two pixels) and at most 4 px unless the base step
/// is already coarser, at the nearest point of the displaced domain box.
#[test]
fn relief_mesh_step_follows_the_screen() {
    let fx = hill();
    let g = fx.scene.grid;
    let size = [304u32, 336];
    let cell_km = g.h_m[0].min(g.h_m[1]) / 1000.0;
    for kpp in [0.01, 0.025, 0.1, 0.3, 1.0] {
        let cam = map_camera(&fx.scene, kpp, size);
        let (s, base) = fx.renderer.relief_mesh_step(&cam, size).unwrap();
        let px = cell_km * f64::from(s) / kpp;
        assert!(px > 2.0 || s == base, "kpp {kpp}: step {s} spans {px} px");
        assert!(px <= 4.0 || s == base, "kpp {kpp}: step {s} spans {px} px");
    }
    // Perspective close to the hill: the base step; far away: coarser.
    let mut cam = ViewState::initial(&fx.scene).camera;
    cam.distance_km = 5.0;
    let near = fx.renderer.relief_mesh_step(&cam, size).unwrap();
    cam.distance_km = 2000.0;
    let far = fx.renderer.relief_mesh_step(&cam, size).unwrap();
    assert_eq!(near.0, near.1);
    assert!(far.0 > far.1, "{far:?}");
    // Flat stores have no relief mesh.
    assert!(Fixture::new().renderer.relief_mesh_step(&cam, size).is_none());
}

/// WP-TOPO2: zero relief is a no-op. The default synthetic store (`topography() == None`,
/// the pre-topography code path) and the same store with an all-zero elevation grid (the
/// relief mesh path, displacement 0) draw identical block-face pixels, with the default
/// hill-shading strength, in a perspective view at VE 3 and in map view.
#[test]
fn zero_relief_draws_the_flat_pixels() {
    let flat = Fixture::new();
    let zero = hill_with(0.0, 0.0);
    assert!(flat.scene.topography.is_none() && zero.scene.topography.is_some());
    let g = flat.scene.grid;
    let faces = [
        (Orientation::Depth { k: 0 }, SliceLayer::Wave),
        (Orientation::EastWest { i: 0 }, SliceLayer::Wave),
        (Orientation::NorthSouth { j: 0 }, SliceLayer::Wave),
        (Orientation::EastWest { i: g.shape[0] as u32 - 1 }, SliceLayer::Vs),
    ];
    let size = [400u32, 320];
    let mut persp = ViewState::initial(&flat.scene).camera;
    persp.vertical_exaggeration = 3.0;
    persp.yaw_deg = 200.0;
    for (name, cam) in [("perspective", persp), ("map", map_camera(&flat.scene, 0.025, size))] {
        let render = |fx: &Fixture| {
            let (vol, _) = fx.volume(0, 20);
            let (vs, _) = fx.static_field(svs_store::StaticField::Vs, 0);
            let resident = ResidentView { volume: Some(vol), vs: Some(vs), ..Default::default() };
            let state = bare_state(&fx.scene, &faces);
            assert!(state.display.relief_shading > 0.0);
            fx.render(&state, &cam, size, &resident)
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

fn hill_with(base: f64, peak: f64) -> Fixture {
    Fixture::with_store(SyntheticStore::analytic().with_hill(base, peak))
}
