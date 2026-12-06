//! The plan (`svs::plan`), the one place that decides what a view draws and requests:
//! properties over arbitrary cameras and cuts (the pieces of each visible plane tile it
//! inside the cut box at levels their part stores, the faces drawn are the front-facing
//! ones, resolving conserves area for any residency, crops cover the view within a chunk
//! of margin), piece levels against the pixel size, and crop hysteresis. No GPU.

mod common;

use glam::{DVec3, DVec4};
use proptest::prelude::*;
use std::collections::HashSet;
use svs::camera::{Camera, Projection};
use svs::plan::{self, CropMemory, DataKey, Face, Owner, Plan, Source};
use svs::render::geom::Quad;
use svs::state::{CutSide, ViewState};
use svs_store::{Axis, Crop, LevelInfo, NodeGrid, SceneInfo};

const VP: [u32; 2] = [320, 240];

fn area(q: &Quad) -> f64 {
    q.edge_x.cross(q.edge_y).length()
}

fn centre(g: &NodeGrid) -> DVec3 {
    (g.node_world_km([0, 0, 0]) + g.node_world_km(g.shape.map(|n| n - 1))) / 2.0
}

fn fixture(multigrid: bool) -> SceneInfo {
    let store = if multigrid { common::multigrid_store() } else { common::single_store() };
    (**store.scene()).clone()
}

/// Raw choices for a camera around the domain and a cut block: yaw, pitch, distance
/// (km), orthographic, exaggeration, and per axis the cut as fractions `lo < hi` of it.
type View = (f64, f64, f64, bool, f64, [(f64, f64); 3]);

fn view() -> impl Strategy<Value = View> {
    let cut = (0.0f64..1.0, 0.0f64..1.0);
    (
        0.0f64..360.0,
        -89.0f64..=90.0,
        3.0f64..80.0,
        any::<bool>(),
        1.0f64..=5.0,
        [cut.clone(), cut.clone(), cut],
    )
}

/// The state of `v` on `scene`: the camera aimed at the domain centre, the block cut to
/// node indices `lo < hi` on each axis.
fn state_of(scene: &SceneInfo, v: &View) -> ViewState {
    let &(yaw, pitch, distance, ortho, ve, cuts) = v;
    let mut s = ViewState::initial(scene);
    s.camera = Camera {
        target_km: centre(&scene.grid).to_array(),
        yaw_deg: yaw,
        pitch_deg: pitch,
        distance_km: distance,
        projection: if ortho {
            Projection::Orthographic { height_km: 0.7 * distance }
        } else {
            Projection::Perspective { fov_y_deg: 40.0 }
        },
        vertical_exaggeration: ve,
    };
    for (a, (axis, (f, g))) in [Axis::X, Axis::Y, Axis::Z].into_iter().zip(cuts).enumerate() {
        let last = scene.grid.shape[a] as u32 - 1;
        let lo = (f.min(g) * f64::from(last - 1)).round() as u32;
        let hi = lo + 1 + (f.max(g) * f64::from(last - lo - 1)).round() as u32;
        s.set_cut_index(scene, axis, CutSide::Hi, hi.min(last));
        s.set_cut_index(scene, axis, CutSide::Lo, lo);
    }
    s
}

/// Whether every point projects into the viewport (with a pixel of margin).
fn in_view(camera: &Camera, points: &[DVec3]) -> bool {
    points.iter().all(|p| {
        let ([x, y], visible) = camera.project(VP, p.to_array());
        let inside = |v: f64, n: u32| v > 1.0 && v < f64::from(n) - 2.0;
        visible && inside(x, VP[0]) && inside(y, VP[1])
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, failure_persistence: None, ..ProptestConfig::default() })]

    /// For any camera and cut block on either fixture: the faces planned are exactly those
    /// facing the eye; the pieces of each drawn plane lie in the cut box, do not overlap and
    /// cover at most the plane (all of it when it is wholly in view); every piece, and every
    /// piece of the coarsened plan, takes a level its part stores and requests that level.
    #[test]
    fn plan_tiles_visible_planes(multigrid in any::<bool>(), v in view()) {
        let scene = fixture(multigrid);
        let s = state_of(&scene, &v);
        let g = &scene.grid;
        let cuts = s.cut_indices(&scene);
        let (a, b) = (
            g.node_world_km([cuts[0][0], cuts[1][0], cuts[2][0]].map(|n| n as usize)),
            g.node_world_km([cuts[0][1], cuts[1][1], cuts[2][1]].map(|n| n as usize)),
        );
        let (lo, hi) = (a.min(b), a.max(b));

        // Front-facing: the eye (or, orthographic, the view direction) on a face's outward
        // side. Faces seen edge-on are not compared.
        let (_, _, forward) = s.camera.basis();
        let eye = s.camera.eye_km();
        let planes = plan::planes(&scene, &s);
        for f in Face::ALL {
            let n = f.outward_normal();
            let on_face = if n.x + n.y + n.z > 0.0 { hi } else { lo }; // world lo/hi box corner
            let side = match s.camera.projection {
                Projection::Perspective { .. } => (eye - on_face).dot(n) / s.camera.distance_km,
                Projection::Orthographic { .. } => -forward.dot(n),
            };
            if side.abs() < 1e-6 {
                continue;
            }
            let drawn = planes.iter().any(|p| p.owner == Owner::Face(f));
            prop_assert_eq!(drawn, side > 0.0, "{:?}: side {}", f, side);
        }

        let p = plan::plan(&scene, &s, VP, None);
        for pl in p.planes.iter().filter(|pl| !pl.hidden) {
            let pieces: Vec<_> = p.pieces.iter().filter(|pc| pc.owner == pl.owner).collect();
            let o = pl.outline;
            let whole = (o[1] - o[0]).cross(o[3] - o[0]).length();
            let sum: f64 = pieces.iter().map(|pc| area(&pc.quad)).sum();
            prop_assert!(sum <= whole * (1.0 + 1e-9) + 1e-12, "{:?}: {sum} > {whole}", pl.owner);
            if in_view(&s.camera, &o) && scene.topography.is_none() {
                prop_assert!((sum - whole).abs() <= 1e-9 * whole.max(1.0), "{:?}: {sum} of {whole}", pl.owner);
            }
            for pc in &pieces {
                for c in pc.quad.corners() {
                    prop_assert!(c.cmpge(lo - 1e-9).all() && c.cmple(hi + 1e-9).all(), "{c} outside the cut");
                }
            }
            // Vertical planes split into depth bands; a depth plane is one piece.
            let mut bands: Vec<[f64; 2]> = pieces
                .iter()
                .map(|pc| pc.quad.corners().iter().fold([f64::MAX, f64::MIN], |a, c| [a[0].min(c.z), a[1].max(c.z)]))
                .collect();
            if pl.axis == Axis::Z {
                prop_assert!(pieces.len() <= 1);
            }
            bands.sort_by(|a, b| a[0].total_cmp(&b[0]));
            for w in bands.windows(2) {
                prop_assert!(w[0][1] <= w[1][0] + 1e-9, "overlapping bands {:?}", bands);
            }
        }
        for pc in p.pieces.iter().chain(&p.coarsened(&scene, None).pieces).filter(|pc| !pc.surface) {
            let gi = &scene.grids[usize::from(pc.part.grid)];
            prop_assert!(pc.part.allows(gi, pc.level), "{:?} at {}", pc.owner, pc.level);
            if let Some(k) = pc.request {
                prop_assert_eq!((k.grid, k.level), (pc.part.grid, pc.level));
            }
        }
    }

    /// For any camera, crop chunking and set of resident keys, the resolved pieces (crop
    /// insides and the strips around them) cover each planned piece exactly once, and each
    /// outline is drawn once.
    #[test]
    fn resolve_conserves_area(
        multigrid in any::<bool>(),
        v in view(),
        chunk in 2usize..=8,
        mask in any::<u64>(),
        close in 0.3f64..5.0,
        aim in (0.0f64..1.0, 0.0f64..1.0),
    ) {
        let scene = fixture(multigrid);
        let mut s = state_of(&scene, &v);
        s.reset_cuts();
        // Close to a point of the top: crops and strips.
        let g = &scene.grid;
        let at = g.node_world_km([(aim.0 * (g.shape[0] - 1) as f64) as usize, (aim.1 * (g.shape[1] - 1) as f64) as usize, 0]);
        s.camera.target_km = at.to_array();
        s.camera.distance_km = close;
        if let Projection::Orthographic { height_km } = &mut s.camera.projection {
            *height_km = 0.7 * close;
        }
        let mut mem = CropMemory::new(common::uniform_chunks(&scene, [chunk; 2]));
        let p = plan::plan(&scene, &s, VP, Some(&mut mem));
        let keys: Vec<DataKey> = p.keys(p.frame);
        let resident: HashSet<DataKey> =
            keys.iter().enumerate().filter(|(n, _)| mask >> (n % 64) & 1 == 1).map(|(_, k)| *k).collect();
        let r = p.resolve(&scene, &|k| resident.contains(k));
        let a: f64 = p.pieces.iter().map(|pc| area(&pc.quad)).sum();
        let b: f64 = r.pieces.iter().map(|d| area(&d.quad)).sum();
        prop_assert!((a - b).abs() <= 1e-9 * a.max(1.0), "area {a} -> {b}");
        prop_assert_eq!(
            r.pieces.iter().filter(|d| d.outline.is_some()).count(),
            p.pieces.iter().filter(|pc| pc.outline.is_some()).count()
        );
    }
}

/// A close-up: top-down-ish over the surface (`face == None`) or nearly level, facing a
/// side face, from 0.5–5 km.
type CloseUp = (Option<Face>, f64, f64, f64, (f64, f64), usize);

fn close_up_view() -> impl Strategy<Value = CloseUp> {
    let face = prop_oneof![
        Just(None),
        prop::sample::select(vec![Face::ILo, Face::IHi, Face::JLo, Face::JHi]).prop_map(Some)
    ];
    (face, -20.0f64..20.0, 0.0f64..1.0, 0.5f64..5.0, (0.25f64..0.75, 0.25f64..0.75), 2usize..=8)
}

/// The fractional level-0 node box `[[i_lo, i_hi], [j_lo, j_hi]]` where the viewport's
/// corner rays meet the plane world[`comp`] = `value` (only the in-plane axes are meaningful).
fn seen_on(g: &NodeGrid, camera: &Camera, vp: [u32; 2], comp: usize, value: f64) -> [[f64; 2]; 2] {
    let inv = camera.matrices(vp).view_proj.inverse();
    let mut b = [[f64::MAX, f64::MIN], [f64::MAX, f64::MIN]];
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let p = |z: f64| {
            let v = inv * DVec4::new(x, y, z, 1.0);
            DVec3::new(v.x / v.w, v.y / v.w, v.z / v.w)
        };
        let (a, f) = (p(0.0), p(1.0));
        let w = a + (f - a) * ((a[comp] - value) / (a[comp] - f[comp]));
        // World Y ↔ i, world X ↔ j.
        let (i, j) =
            ((w.y * 1000.0 - g.origin_m[0]) / g.h_m[0], (w.x * 1000.0 - g.origin_m[1]) / g.h_m[1]);
        b = [[b[0][0].min(i), b[0][1].max(i)], [b[1][0].min(j), b[1][1].max(j)]];
    }
    b
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, failure_persistence: None, ..ProptestConfig::default() })]

    /// For any close-up over the surface or a side face, the cropped requests are chunk
    /// aligned, whole along a vertical plane's normal, within one chunk of margin around the
    /// seen node box, and (on the surface) contain the seen part of the surface.
    #[test]
    fn crops_cover_view_plus_margin(c in close_up_view()) {
        let (face, jitter, pitch_f, distance, (u, w), chunk) = c;
        let mut scene = fixture(false);
        scene.topography = None; // the seen box is met with the flat surface
        let g = scene.grid;
        let mut s = ViewState::initial(&scene);
        let n = g.shape.map(|n| n - 1);
        let at = |f: [f64; 3]| g.node_world_km([0, 1, 2].map(|a| (f[a] * n[a] as f64).round() as usize));
        let (target, yaw, pitch, plane) = match face {
            None => (at([u, w, 0.0]), 180.0 + 9.0 * jitter, 60.0 + 30.0 * pitch_f, (2, 0.0)),
            Some(f) => {
                let side = if f.is_hi() { 1.0 } else { 0.0 };
                let (t, yaw) = match f.axis() {
                    Axis::X => (at([side, u, w]), if f.is_hi() { 0.0 } else { 180.0 }),
                    _ => (at([u, side, w]), if f.is_hi() { 90.0 } else { 270.0 }),
                };
                let comp = if f.axis() == Axis::X { 1 } else { 0 };
                (t, yaw + jitter, 10.0 * pitch_f, (comp, t[comp]))
            }
        };
        s.camera.target_km = target.to_array();
        (s.camera.yaw_deg, s.camera.pitch_deg, s.camera.distance_km) = (yaw, pitch, distance);
        let mut mem = CropMemory::new(common::uniform_chunks(&scene, [chunk; 2]));
        let p = plan::plan(&scene, &s, CROP_VIEW, Some(&mut mem));
        let seen0 = seen_on(&g, &s.camera, CROP_VIEW, plane.0, plane.1);
        for k in p.keys(p.frame) {
            let (normal, crop) = match k.source {
                Source::Surface { crop: Some(c) } => (None, c),
                Source::Plane { axis, crop: Some(c), .. } if axis != Axis::Z => (Some(axis.index()), c),
                _ => continue,
            };
            let lv = &scene.grids[usize::from(k.grid)].levels[usize::from(k.level)];
            for a in 0..2 {
                let size = lv.shape[a];
                let [lo, hi] = crop[a].map(|v| v as usize);
                if normal == Some(a) {
                    prop_assert_eq!([lo, hi], [0, size], "the normal's range is the plane");
                    continue;
                }
                prop_assert!(lo < hi && lo % chunk == 0 && (hi % chunk == 0 || hi == size), "aligned: {crop:?}");
                let f = f64::from(lv.factors[a]);
                let seen = seen0[a].map(|v| v / f);
                let first = (seen[0].floor().max(0.0) as usize / chunk).saturating_sub(1) * chunk;
                let last = ((seen[1].ceil().max(0.0) as usize).min(size - 1) / chunk + 2) * chunk;
                prop_assert!(lo >= first && hi <= last.min(size), "axis {a}: {crop:?} vs {seen:?}");
                if face.is_none() && normal.is_none() {
                    prop_assert!(lo as f64 <= seen[0].max(0.0) && hi as f64 >= seen[1].min(size as f64 - 1.0), "axis {a}: {crop:?} vs {seen:?}");
                }
            }
        }
    }
}

/// The analytic scene with levels whose factors stop halving k at level 1.
fn level_scene() -> SceneInfo {
    common::with_levels(common::scene(), &[[1, 1, 1], [2, 2, 2], [4, 4, 2], [8, 8, 2]])
}

#[test]
fn piece_levels_follow_the_pixel_size_at_the_nearest_point() {
    let scene = level_scene();
    let c = centre(&scene.grid);
    let vp = [64, 48];
    // Orthographic: (km per pixel, normal axis of the one face seen, exaggeration) → level.
    let table: [(f64, Axis, f64, u8); 12] = [
        (0.1, Axis::Z, 1.0, 0), // finer than L0: L0 (never finer than stored)
        (0.2, Axis::Z, 1.0, 0), // exactly one L0 texel per pixel
        (0.39, Axis::Z, 1.0, 0),
        (0.4, Axis::Z, 1.0, 1),
        (0.8, Axis::Z, 1.0, 2),
        (1.6, Axis::Z, 1.0, 3),
        (50.0, Axis::Z, 1.0, 3), // coarsest
        // Vertical planes include k, which stops at h_k = 400 m from L1 on.
        (0.8, Axis::X, 1.0, 2),
        (0.8, Axis::Y, 1.0, 2),
        // Exaggeration 4: k texels look 4× taller, so k (400 m · 4) needs 1.6 km pixels.
        (0.8, Axis::X, 4.0, 0),
        (1.6, Axis::X, 4.0, 3),
        // A depth plane ignores exaggeration.
        (0.8, Axis::Z, 4.0, 2),
    ];
    for (kpp, axis, ve, want) in table {
        // A map view, or face-on from the south (the i = 0 face) or the west (j = 0).
        let (yaw, pitch) = match axis {
            Axis::Z => (180.0, 90.0),
            Axis::X => (180.0, 0.0),
            Axis::Y => (270.0, 0.0),
        };
        let mut s = ViewState::initial(&scene);
        s.camera =
            Camera { vertical_exaggeration: ve, ..common::ortho_camera(c, yaw, pitch, kpp, vp) };
        let got: Vec<_> =
            plan::plan(&scene, &s, vp, None).pieces.iter().map(|p| (p.axis, p.level)).collect();
        assert_eq!(got, [(axis, want)], "{kpp} km/px, {axis:?}, VE {ve}");
    }
    // Perspective from 100 km above, fov 90°: a pixel at depth w spans 2 w / 500 km; the
    // top face is nearest straight below (w = 100) → 0.4 km → L1. Tilted and close, its
    // nearest point needs L0; turned away, nothing is planned.
    let vp = [500, 500];
    let mut s = ViewState::initial(&scene);
    s.camera = Camera {
        projection: Projection::Perspective { fov_y_deg: 90.0 },
        distance_km: 100.0,
        ..common::ortho_camera(DVec3::new(c.x, c.y, 0.0), 180.0, 90.0, 1.0, vp)
    };
    let levels = |s: &ViewState| -> Vec<u8> {
        plan::plan(&scene, s, vp, None).pieces.iter().map(|p| p.level).collect()
    };
    assert_eq!(levels(&s), [1]);
    (s.camera.pitch_deg, s.camera.distance_km) = (30.0, 20.0);
    assert!(levels(&s).contains(&0), "{:?}", levels(&s));
    s.camera.target_km[0] += 1000.0;
    assert!(levels(&s).is_empty());
}

/// Level selection at production dimensions (the 1 Hz top grid stored at 200 m,
/// 3261 × 1541 × 18, pyramid factors 1, 2, 4, 8 in i and j): the whole-domain default view
/// at 1080p never asks for level 0 of the surface or the faces, every chosen plane fits a
/// 2048-texel texture side, and a close view refines to level 0.
#[test]
fn level_selection_at_production_dimensions() {
    // The fixture store's scene with the grid, levels and grids replaced.
    let mut scene = (**common::single_store().scene()).clone();
    let grid = NodeGrid::isotropic(200.0, [0.0, 0.0, 0.0], [3261, 1541, 18]);
    scene.grid = grid;
    scene.levels = [[1, 1, 1], [2, 2, 1], [4, 4, 1], [8, 8, 1]]
        .iter()
        .enumerate()
        .map(|(l, &f)| LevelInfo::of(&grid, l as u8, f))
        .collect();
    scene.volume_finest_level = 0;
    scene.grids = vec![svs_store::GridInfo::new(grid, scene.levels.clone(), 0, 18, None, false)];
    scene.topography = None;
    let state = ViewState::initial(&scene);
    let p = plan::plan(&scene, &state, [1920, 1080], None);
    let table: Vec<(String, u8)> = p.pieces.iter().map(|pl| (pl.label(), pl.level)).collect();
    assert!(!p.pieces.is_empty());
    for pl in &p.pieces {
        assert!(pl.level >= 1, "the whole domain at 1080p needs no level 0: {table:?}");
        let shape = scene.levels[usize::from(pl.level)].shape;
        let side = match pl.axis {
            Axis::Z => shape[0].max(shape[1]),
            Axis::X => shape[1].max(shape[2]),
            Axis::Y => shape[0].max(shape[2]),
        };
        assert!(side <= 2048, "{}: level {} is {side} texels wide", pl.label(), pl.level);
    }
    // Close to the middle of the surface: level 0.
    let mut close = state.clone();
    let c = grid.node_world_km([1630, 770, 0]);
    close.camera.target_km = [c.x, c.y, 0.0];
    close.camera.distance_km = 5.0;
    let p = plan::plan(&scene, &close, [1920, 1080], None);
    let top = p.pieces.iter().find(|pl| pl.label() == "face:top").expect("top face");
    assert_eq!(top.level, 0);
}

// ---------------------------------------------------------------------------------------
// crops
// ---------------------------------------------------------------------------------------

const CROP_VIEW: [u32; 2] = [400, 300];
const CHUNK: usize = 4;

/// A top-down close-up of the domain centre from 1.5 km, offset by `dx_km` east.
fn close_up(scene: &SceneInfo, dx_km: f64) -> ViewState {
    let c = scene.grid.node_world_km(scene.grid.shape.map(|n| n / 2));
    let mut s = ViewState::initial(scene);
    let cam = &mut s.camera;
    cam.target_km = [c.x + dx_km, c.y, 0.0];
    (cam.distance_km, cam.pitch_deg, cam.yaw_deg) = (1.5, 90.0, 180.0);
    s
}

/// The level-0 node box `[[i_lo, i_hi], [j_lo, j_hi]]` (fractional) of the ground (z = 0)
/// seen by the camera: the viewport's corner rays met with z = 0.
fn seen_nodes(g: &NodeGrid, camera: &Camera) -> [[f64; 2]; 2] {
    seen_on(g, camera, CROP_VIEW, 2, 0.0)
}

/// The level and crop of `p`'s surface request.
fn surface_request(p: &Plan) -> (u8, Option<Crop>) {
    let k = p.pieces.iter().find(|pc| pc.surface).and_then(|pc| pc.request).expect("surface");
    let Source::Surface { crop } = k.source else { panic!("{k:?}") };
    (k.level, crop)
}

#[test]
fn a_close_up_requests_the_chunks_in_view_and_keeps_them_while_panning_within_the_margin() {
    let scene = (**common::single_store().scene()).clone();
    let mut mem = CropMemory::new(common::uniform_chunks(&scene, [CHUNK; 2]));
    let mut at = |dx: f64| {
        surface_request(&plan::plan(&scene, &close_up(&scene, dx), CROP_VIEW, Some(&mut mem)))
    };
    let (level, crop) = at(0.0);
    assert_eq!(level, 0, "a 1.5 km top-down view needs level 0");
    let crop = crop.expect("a close-up surface request is cropped");
    let shape = scene.grid.shape;
    let seen = seen_nodes(&scene.grid, &close_up(&scene, 0.0).camera);
    for a in 0..2 {
        let [lo, hi] = crop[a].map(|v| v as usize);
        assert!(lo % CHUNK == 0 && (hi % CHUNK == 0 || hi == shape[a]), "aligned: {crop:?}");
        assert!(hi - lo < shape[a], "smaller than the surface: {crop:?}");
        // Every chunk touches the view or is the one chunk of margin.
        let first = (seen[a][0].floor().max(0.0) as usize / CHUNK).saturating_sub(1) * CHUNK;
        let last = ((seen[a][1].ceil() as usize).min(shape[a] - 1) / CHUNK + 2) * CHUNK;
        assert!(lo >= first && hi <= last.min(shape[a]), "axis {a}: {crop:?} vs {seen:?}");
        assert!(
            lo as f64 <= seen[a][0].max(0.0) && hi as f64 >= seen[a][1].min(shape[a] as f64 - 1.0)
        );
    }
    // 0.3 km = 1.5 nodes, less than one chunk: the same request. 3 km leaves the margin.
    assert_eq!(at(0.3), (0, Some(crop)));
    let (_, moved) = at(3.0);
    assert!(moved.is_some() && moved != Some(crop), "{moved:?}");
}

/// The scene with one more (synthetic) coarser level on every grid, so level 1 is not
/// the coarsest and has plane requests (no store reads: planning and resolving only).
fn with_extra_level(mut scene: SceneInfo) -> SceneInfo {
    for g in &mut scene.grids {
        let mut extra = *g.levels.last().unwrap();
        extra.level += 1;
        extra.factors = extra.factors.map(|f| f * 2);
        extra.shape = extra.shape.map(|s| s.div_ceil(2));
        extra.h_m = extra.h_m.map(|h| h * 2.0);
        g.levels.push(extra);
    }
    scene
}

// Left as a plan test: both fixture stores have two levels, so a slab piece never has an
// intermediate plane to fall back on under the engine (needs a three-level store).
#[test]
fn while_data_arrives_a_piece_draws_the_finest_resident_texture_its_part_allows() {
    let scene = with_extra_level((**common::single_store().scene()).clone());
    let s = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s, VP, None);
    // Slab pieces at level 0, rest pieces at level 1 (a plane request: not the coarsest).
    let p = p.with_levels(&scene, &|pc| if pc.surface || pc.part.slab { 0 } else { 1 }, None);
    let i = (p.pieces.iter())
        .position(|pc| pc.part.slab && pc.axis != Axis::Z)
        .expect("a vertical slab piece");
    let (own, rest) = (
        p.pieces[i].request.unwrap(),
        p.pieces.iter().find(|pc| {
            pc.owner == p.pieces[i].owner && !pc.part.slab && pc.part.grid == p.pieces[i].part.grid
        }),
    );
    let rest = rest.and_then(|pc| pc.request).expect("the rest piece's level-1 plane");
    assert_eq!((own.level, rest.level), (0, 1));
    let keys: HashSet<DataKey> = p.keys(s.frame(&scene)).into_iter().collect();
    let at = |r: &svs::render::DrawList| r.pieces[i].tex;
    // Everything resident: the slab's own level 0.
    assert_eq!(at(&p.resolve(&scene, &|k| keys.contains(k))), Some(own));
    // Its level 0 still decoding: the rest's level-1 plane (the slab part allows it), not
    // the coarsest volume.
    assert_eq!(at(&p.resolve(&scene, &|k| *k != own && keys.contains(k))), Some(rest));
    // Neither: the coarsest volume.
    let r = p.resolve(&scene, &|k| *k != own && *k != rest && keys.contains(k));
    assert_eq!(at(&r), Some(p.pieces[i].fallback));
    // The rest part never draws level 0.
    let j = p.pieces.iter().position(|pc| pc.request == Some(rest)).unwrap();
    let r = p.resolve(&scene, &|k| *k != rest && keys.contains(k));
    assert_eq!(r.pieces[j].tex, Some(p.pieces[j].fallback));
}
