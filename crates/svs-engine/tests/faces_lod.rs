//! Pure parts of §27: visible block faces per camera octant and in map view, cuts clipping
//! faces, hidden free slices, frustum culling and the level-selection table.

use glam::DVec3;
use svs_core::{Axis, Camera, LevelInfo, NodeGrid, Projection};
use svs_engine::{Face, level_for_pixel, select_level, slice_hidden_by_block, visible_faces};
use svs_session::{BlockState, Orientation};

/// The analytic grid (40 × 36 × 20 nodes, 200 m).
fn grid() -> NodeGrid {
    NodeGrid::isotropic(200.0, [6000.0, 6000.0, 0.0], [40, 36, 20])
}

fn full(g: &NodeGrid) -> BlockState {
    BlockState { cuts: [0, 1, 2].map(|a| [0, g.shape[a] as u32 - 1]) }
}

fn centre(g: &NodeGrid) -> DVec3 {
    let a = g.node_world_km([0, 0, 0]);
    let b = g.node_world_km(g.shape.map(|n| n - 1));
    (a + b) / 2.0
}

fn camera(target: DVec3, yaw: f64, pitch: f64, projection: Projection) -> Camera {
    Camera {
        target_km: target.to_array(),
        yaw_deg: yaw,
        pitch_deg: pitch,
        distance_km: 60.0,
        projection,
        vertical_exaggeration: 1.0,
    }
}

const PERSPECTIVE: Projection = Projection::Perspective { fov_y_deg: 40.0 };
const ORTHO: Projection = Projection::Orthographic { height_km: 20.0 };

fn faces_of(g: &NodeGrid, b: &BlockState, c: &Camera) -> Vec<Face> {
    visible_faces(g, b, c).into_iter().map(|f| f.face).collect()
}

#[test]
fn three_faces_in_each_octant() {
    let g = grid();
    // to_eye = (sin yaw cos pitch, cos yaw cos pitch, sin pitch): X east, Y north, Z up.
    for projection in [PERSPECTIVE, ORTHO] {
        for (yaw, x, y) in [
            (45.0, Face::JHi, Face::IHi),
            (135.0, Face::JHi, Face::ILo),
            (225.0, Face::JLo, Face::ILo),
            (315.0, Face::JLo, Face::IHi),
        ] {
            for (pitch, z) in [(30.0, Face::Top), (-30.0, Face::Bottom)] {
                let c = camera(centre(&g), yaw, pitch, projection);
                let mut want = vec![x, y, z];
                want.sort();
                assert_eq!(
                    faces_of(&g, &full(&g), &c),
                    want,
                    "yaw {yaw} pitch {pitch} {projection:?}"
                );
            }
        }
    }
}

#[test]
fn map_view_shows_the_top_face_only() {
    let g = grid();
    for projection in [PERSPECTIVE, ORTHO] {
        for yaw in [0.0, 180.0, 225.0] {
            let c = camera(centre(&g), yaw, 90.0, projection);
            assert_eq!(faces_of(&g, &full(&g), &c), vec![Face::Top], "{projection:?} yaw {yaw}");
        }
    }
    // Looking straight up from below: the bottom only.
    let c = camera(centre(&g), 0.0, -90.0, ORTHO);
    assert_eq!(faces_of(&g, &full(&g), &c), vec![Face::Bottom]);
}

#[test]
fn cuts_clip_faces() {
    let g = grid();
    let cut = BlockState { cuts: [[5, 30], [0, 35], [4, 19]] };
    let c = camera(centre(&g), 225.0, 30.0, PERSPECTIVE);
    let f = visible_faces(&g, &cut, &c);
    assert_eq!(f.iter().map(|f| f.face).collect::<Vec<_>>(), vec![Face::ILo, Face::JLo, Face::Top]);
    let lo = g.node_world_km([5, 0, 19]);
    let hi = g.node_world_km([30, 35, 4]);
    for p in &f {
        assert_eq!(p.clip, [lo.to_array(), hi.to_array()]);
        for v in p.corners {
            assert!(
                v.cmpge(lo - 1e-12).all() && v.cmple(hi + 1e-12).all(),
                "{v} outside the cut box"
            );
        }
    }
    // Each face at its cut index; the top face at k = 4 has moved off the free surface.
    let by = |face| f.iter().find(|p| p.face == face).unwrap();
    assert_eq!(by(Face::ILo).index0, 5);
    assert_eq!(by(Face::JLo).index0, 0);
    assert_eq!(by(Face::Top).index0, 4);
    assert!(by(Face::Top).corners.iter().all(|v| (v.z - hi.z).abs() < 1e-12));
    // The E–W face is shortened in depth by the top cut and spans only the cut range.
    let ew = by(Face::ILo).corners;
    assert!(ew.iter().all(|v| v.z <= hi.z + 1e-12 && v.y == lo.y));
    // Eye inside the block: nothing is front-facing.
    let mut inside = camera(centre(&g), 225.0, 30.0, PERSPECTIVE);
    inside.distance_km = 0.5;
    assert!(visible_faces(&g, &full(&g), &inside).is_empty());
}

#[test]
fn free_slices_inside_the_block_are_hidden() {
    let g = grid();
    let c = camera(centre(&g), 225.0, 30.0, PERSPECTIVE);
    let depth = Orientation::Depth { k: 10 };
    assert!(slice_hidden_by_block(&g, &full(&g), &c, &depth));
    // Cut the top below the slice: it is exposed.
    let cut = BlockState { cuts: [[0, 39], [0, 35], [12, 19]] };
    assert!(!slice_hidden_by_block(&g, &cut, &c, &depth));
    // Cut the side: the depth slice now pokes out of the block.
    let side = BlockState { cuts: [[0, 20], [0, 35], [0, 19]] };
    assert!(!slice_hidden_by_block(&g, &side, &c, &depth));
    // An E–W section inside an i cut is still hidden; oblique slices never are.
    assert!(slice_hidden_by_block(&g, &side, &c, &Orientation::EastWest { i: 10 }));
    assert!(!slice_hidden_by_block(&g, &side, &c, &Orientation::EastWest { i: 30 }));
    let obl =
        Orientation::Oblique { point_km: centre(&g).to_array(), strike_deg: 30.0, dip_deg: 60.0 };
    assert!(!slice_hidden_by_block(&g, &full(&g), &c, &obl));
}

/// Levels with factors that stop halving k at 16 nodes (§27.1): 200 m grid of 400 × 400 × 32.
fn levels() -> (NodeGrid, Vec<LevelInfo>) {
    let g = NodeGrid::isotropic(200.0, [0.0; 3], [400, 400, 32]);
    let f = [[1, 1, 1], [2, 2, 2], [4, 4, 2], [8, 8, 2]];
    (g, f.iter().enumerate().map(|(l, f)| LevelInfo::of(&g, l as u8, *f)).collect())
}

#[test]
fn level_selection_table() {
    let (_, lv) = levels();
    // (pixel km, normal axis, exaggeration) → level.
    let table: [(f64, Option<Axis>, f64, u8); 12] = [
        (0.1, Some(Axis::Z), 1.0, 0), // finer than L0: L0 (never finer than stored)
        (0.2, Some(Axis::Z), 1.0, 0), // exactly one L0 texel per pixel
        (0.39, Some(Axis::Z), 1.0, 0),
        (0.4, Some(Axis::Z), 1.0, 1),
        (0.8, Some(Axis::Z), 1.0, 2),
        (1.6, Some(Axis::Z), 1.0, 3),
        (50.0, Some(Axis::Z), 1.0, 3), // coarsest
        // Vertical planes include k, which stops at h_k = 400 m from L1 on.
        (0.8, Some(Axis::X), 1.0, 2),
        (0.8, Some(Axis::Y), 1.0, 2),
        // Exaggeration 4: k texels look 4× taller, so k (400 m · 4) needs 1.6 km pixels.
        (0.8, Some(Axis::X), 4.0, 0),
        (1.6, Some(Axis::X), 4.0, 3),
        // A depth plane ignores exaggeration.
        (0.8, Some(Axis::Z), 4.0, 2),
    ];
    for (px, axis, e, want) in table {
        assert_eq!(level_for_pixel(px, e, axis, &lv), want, "px {px} axis {axis:?} e {e}");
    }
}

#[test]
fn select_level_uses_the_nearest_visible_point_and_culls() {
    let (g, lv) = levels();
    let quad = |k: usize| {
        let a = g.node_world_km([0, 0, k]);
        let b = g.node_world_km([399, 399, k]);
        [a, DVec3::new(b.x, a.y, a.z), b, DVec3::new(a.x, b.y, a.z)]
    };
    let c0 = (quad(0)[0] + quad(0)[2]) / 2.0;
    // Orthographic map view: 0.8 km per pixel everywhere → L2.
    let ortho = Camera {
        target_km: c0.to_array(),
        yaw_deg: 180.0,
        pitch_deg: 90.0,
        distance_km: 100.0,
        projection: Projection::Orthographic { height_km: 0.8 * 500.0 },
        vertical_exaggeration: 1.0,
    };
    assert_eq!(select_level(&ortho, [500, 500], &quad(0), Some(Axis::Z), &lv), Some(2));
    // Perspective from 100 km above the centre, fov 90°: a pixel at depth w spans
    // 2 w / 500 km; the plane is nearest straight below (w = 100) → 0.4 km → L1.
    let mut persp = ortho.clone();
    persp.projection = Projection::Perspective { fov_y_deg: 90.0 };
    assert_eq!(select_level(&persp, [500, 500], &quad(0), Some(Axis::Z), &lv), Some(1));
    // Tilted: the nearest visible point is still found on the clipped polygon.
    persp.pitch_deg = 30.0;
    persp.distance_km = 20.0;
    let l = select_level(&persp, [500, 500], &quad(0), Some(Axis::Z), &lv).unwrap();
    assert_eq!(l, 0, "close tilted view needs L0 at its nearest point");
    // Behind the camera or off-screen: culled.
    let mut away = ortho.clone();
    away.target_km = [c0.x + 1000.0, c0.y, 0.0];
    assert_eq!(select_level(&away, [500, 500], &quad(0), Some(Axis::Z), &lv), None);
}

/// WP-TOPO2: culling and level selection use the displaced geometry. A low, narrow
/// camera at VE 5 sees only the hill's upper flank: the flat top face is below the view
/// (culled by the flat test), the displaced one is in it; without relief the shown
/// selection equals the flat one.
#[test]
fn level_selection_uses_the_displaced_top_face_at_ve_5() {
    let g = grid();
    let topo = svs_core::Topography::synthetic_hill(g, 0.0, 1500.0);
    let c = centre(&g);
    let levels: Vec<LevelInfo> = (0..3u8)
        .map(|l| {
            let f = 1u32 << l;
            LevelInfo {
                level: l,
                factors: [f; 3],
                shape: g.shape.map(|n| (n - 1) / f as usize + 1),
                h_m: [200.0 * f64::from(f); 3],
            }
        })
        .collect();
    let cam = Camera {
        target_km: [c.x, c.y, 1.2],
        yaw_deg: 180.0,
        pitch_deg: 0.0,
        distance_km: 60.0,
        projection: Projection::Perspective { fov_y_deg: 4.0 },
        vertical_exaggeration: 5.0,
    };
    let vp = [1600u32, 1000];
    let top = visible_faces(&g, &full(&g), &cam)
        .into_iter()
        .find(|f| f.face == Face::Top)
        .expect("top face faces the camera");
    assert_eq!(select_level(&cam, vp, &top.corners, Some(Axis::Z), &levels), None);
    let shown =
        svs_engine::select_level_shown(&cam, vp, &top.corners, Some(Axis::Z), &levels, Some(&topo));
    assert!(shown.is_some(), "displaced top face culled");
    // Without relief: identical to the flat selection, for a visible face too.
    let mut seen = cam.clone();
    seen.target_km = [c.x, c.y, 0.0];
    seen.pitch_deg = 20.0;
    seen.projection = PERSPECTIVE;
    let flat = select_level(&seen, vp, &top.corners, Some(Axis::Z), &levels);
    assert!(flat.is_some());
    assert_eq!(
        svs_engine::select_level_shown(&seen, vp, &top.corners, Some(Axis::Z), &levels, None),
        flat
    );
    // With relief the level is never coarser than the flat one.
    let rel = svs_engine::select_level_shown(
        &seen,
        vp,
        &top.corners,
        Some(Axis::Z),
        &levels,
        Some(&topo),
    );
    assert!(rel.unwrap() <= flat.unwrap(), "{rel:?} vs {flat:?}");
}

/// WP-L1: level selection at production dimensions (the 1 Hz top grid stored at 200 m,
/// 3261 × 1541 × 18, pyramid factors 1, 2, 4, 8 in i and j): the whole-domain default view
/// at 1080p never asks for level 0 of the surface or the faces, every chosen plane fits a
/// 2048-texel texture side, and a close view refines to level 0.
#[test]
fn level_selection_at_production_dimensions() {
    let mut scene = svs_store::scene_info(&svs_store::SyntheticStore::analytic());
    let grid = NodeGrid::isotropic(200.0, [0.0, 0.0, 0.0], [3261, 1541, 18]);
    scene.grid = grid;
    scene.levels = [[1, 1, 1], [2, 2, 1], [4, 4, 1], [8, 8, 1]]
        .iter()
        .enumerate()
        .map(|(l, &f)| LevelInfo::of(&grid, l as u8, f))
        .collect();
    scene.volume_finest_level = 0;
    scene.grids.clear();
    scene.topography = None;
    let state = svs_session::ViewState::initial(&scene);
    let p = svs_engine::plan(&scene, &state, [1920, 1080]);
    let table: Vec<(String, u8)> = p.planes.iter().map(|pl| (pl.label(), pl.level)).collect();
    println!("default view at 1080p: {table:?}");
    assert!(!p.planes.is_empty());
    for pl in &p.planes {
        assert!(pl.level >= 1, "the whole domain at 1080p needs no level 0: {table:?}");
        let shape = scene.levels[usize::from(pl.level)].shape;
        let side = match pl.orientation {
            Orientation::Depth { .. } => shape[0].max(shape[1]),
            Orientation::EastWest { .. } => shape[1].max(shape[2]),
            Orientation::NorthSouth { .. } => shape[0].max(shape[2]),
            _ => 0,
        };
        assert!(side <= 2048, "{}: level {} is {side} texels wide", pl.label(), pl.level);
    }
    // Close to the middle of the surface: level 0.
    let mut close = state.clone();
    let c = grid.node_world_km([1630, 770, 0]);
    close.camera.target_km = [c.x, c.y, 0.0];
    close.camera.distance_km = 5.0;
    let p = svs_engine::plan(&scene, &close, [1920, 1080]);
    let top = p.planes.iter().find(|pl| pl.label() == "face:top").expect("top face");
    assert_eq!(top.level, 0);
}
