//! WP-MG2: the engine on a multi-grid store with a slab (`SyntheticStore::stacked`: a
//! 200 m grid, level 0 for k < 12 of 20, over a 400 m grid of 8 layers on a shifted
//! lateral window): planes split into one piece per part meeting at the part boundaries;
//! a depth cut just above / below the interface samples the grid that owns that depth; no
//! request for level 0 below the slab; the lower grid is not requested when cut away or
//! not visible; and (GPU, both adapters) the pieces of a side face leave no background
//! pixel between them, flat and with relief.

mod common;

use common::*;
use glam::{DVec3, DVec4};
use std::time::Duration;
use svs_core::{Axis, Projection};
use svs_engine::{PlaneKind, Source, plan};
use svs_session::{
    CameraPatch, Command, CutAxis, CutSide, DisplayPatch, LayersPatch, SessionHandle, SliceLayer,
    SlicePosition, ViewState,
};
use svs_store::SyntheticStore;

const SLAB: f64 = 11.5;
const INTERFACE: f64 = 19.0;

#[test]
fn side_faces_split_into_pieces_meeting_at_the_part_boundaries() {
    let scene = svs_store::scene_info(&SyntheticStore::stacked());
    assert_eq!(scene.grid.shape, [40, 36, 28]);
    let state = ViewState::initial(&scene);
    // Close enough for level 0 everywhere it exists.
    let p = plan(&scene, &state, [4000, 3000]);
    for face in ["face:i_lo", "face:j_lo"] {
        let pieces: Vec<_> = p.planes.iter().filter(|pl| pl.label() == face).collect();
        let summary: Vec<_> = pieces.iter().map(|pl| (pl.grid, pl.level, pl.k_range)).collect();
        assert_eq!(pieces.len(), 3, "{face}: {summary:?}");
        assert_eq!(summary[0], (0, 0, Some([0.0, SLAB])), "{face}");
        assert_eq!(summary[1], (0, 1, Some([SLAB, INTERFACE])), "{face}");
        assert_eq!(summary[2], (1, 0, Some([INTERFACE, 27.0])), "{face}");
        // Level 0 of each grid is a plane request; grid 0's level 1 is its coarsest,
        // sampled from the resident volume.
        assert!(matches!(pieces[0].source, Some(Source::Plane { .. })), "{face}");
        assert_eq!(pieces[1].source, None, "{face}");
        assert!(matches!(pieces[2].source, None | Some(Source::Plane { .. })), "{face}");
    }
    // The top face is the surface; one piece.
    let top: Vec<_> = p.planes.iter().filter(|pl| pl.label() == "face:top").collect();
    assert_eq!(top.len(), 1);
    assert!(top[0].surface && top[0].source == Some(Source::Surface { crop: None }));
    // Both grids' coarsest volumes are wanted (grid 1 has one level).
    assert_eq!(p.lower, vec![(1, 0)]);
    let keys = p.keys(0);
    assert!(keys.iter().any(|k| k.grid == 1 && k.source == Source::Volume));

    // Far away: grid 0's slab and rest both at level 1 merge into one piece.
    let far = plan(&scene, &state, [16, 12]);
    let j: Vec<_> = far.planes.iter().filter(|pl| pl.label() == "face:j_lo").collect();
    assert!(
        j.len() <= 2,
        "{:?}",
        j.iter().map(|p| (p.grid, p.level, p.k_range)).collect::<Vec<_>>()
    );
    assert_eq!(j[0].grid, 0);
    assert_eq!(j[0].k_range.unwrap()[0], 0.0);
    let last = j.last().unwrap();
    assert_eq!(last.k_range.unwrap()[1], 27.0);
    for w in j.windows(2) {
        assert_eq!(w[0].k_range.unwrap()[1], w[1].k_range.unwrap()[0]);
    }
}

fn cut(e: &svs_engine::Engine, side: CutSide, km: f64) {
    submit(
        e,
        vec![Command::SetCut { axis: CutAxis::Depth, side, to: SlicePosition::PositionKm(km) }],
    );
}

#[test]
fn a_depth_cut_above_and_below_the_interface_samples_the_owning_grid() {
    let store = Counting::stacked();
    let e = engine(store.clone(), None, options(3, [4000, 3000]));
    // 3.79 km: grid 0's last layer (the interface at 3.8 km belongs to grid 0).
    cut(&e, CutSide::Lo, 3.79);
    assert_eq!(e.snapshot().state.block.cuts[2][0], 19);
    tick_until_ready(&e);
    let p = e.current_plan().unwrap();
    let top: Vec<_> = p.planes.iter().filter(|pl| pl.label() == "face:top").collect();
    assert_eq!(top.len(), 1);
    assert_eq!((top[0].grid, top[0].level), (0, 1), "below the slab: level 1");
    // Level 1 is grid 0's coarsest: drawn from its resident volume, no level-0 request.
    assert_eq!(top[0].source, None);
    assert!(store.calls().iter().all(|c| !matches!(c.kind, Kind::Plane(Axis::Z, _))));

    // 3.81 km: owned by grid 1 (its first layer, k = 0 at 4.2 km).
    store.clear();
    cut(&e, CutSide::Lo, 3.81);
    assert_eq!(e.snapshot().state.block.cuts[2][0], 20);
    tick_until_ready(&e);
    let p = e.current_plan().unwrap();
    let top: Vec<_> = p.planes.iter().filter(|pl| pl.label() == "face:top").collect();
    assert_eq!(top.len(), 1);
    assert_eq!((top[0].grid, top[0].level), (1, 0));
    assert_eq!(top[0].k_range, Some([20.0, 20.0]));
    // Grid 1 has one level: drawn from its (resident) volume.
    assert_eq!(top[0].source, None);
    let keys = p.keys(e.snapshot().state.time.frame);
    assert!(keys.iter().any(|k| k.grid == 1 && k.source == Source::Volume), "{keys:?}");
    let calls = store.calls();
    // With grid 0 cut away only its always-resident coarsest volume is read.
    assert!(
        calls
            .iter()
            .filter(|c| c.grid == 0)
            .all(|c| c.kind == Kind::Frame || c.kind == Kind::Surface)
    );
    // Its depth reads back as the grid's layer depth.
    let status = e.status();
    assert!(status.ready);
}

#[test]
fn level_zero_below_the_slab_and_hidden_lower_grids_are_never_requested() {
    let store = Counting::stacked();
    let e = engine(store.clone(), None, options(3, [4000, 3000]));
    let views = [
        // The block as it opens, a depth cut inside the slab and one below it.
        vec![],
        vec![Command::SetCut {
            axis: CutAxis::Depth,
            side: CutSide::Lo,
            to: SlicePosition::Index(5),
        }],
        vec![Command::SetCut {
            axis: CutAxis::Depth,
            side: CutSide::Lo,
            to: SlicePosition::Index(15),
        }],
        vec![Command::SetDisplay {
            display: DisplayPatch { face_layer: Some(SliceLayer::Vs), ..Default::default() },
        }],
    ];
    for commands in views {
        submit(&e, commands);
        tick_until_ready(&e);
    }
    let calls = store.calls();
    assert!(calls.iter().any(|c| c.grid == 0 && c.level == 0 && matches!(c.kind, Kind::Plane(..))));
    for c in &calls {
        if c.grid == 0 && c.level == 0 {
            match c.kind {
                Kind::Plane(Axis::Z, k) => assert!(k < 12, "level 0 below the slab: {c:?}"),
                Kind::Plane(..) | Kind::Surface => {}
                _ => panic!("no level-0 volume or static: {c:?}"),
            }
        }
    }

    // The lower grid cut away (depth hi at 2 km): no grid-1 request.
    submit(
        &e,
        vec![
            Command::ResetCuts,
            Command::SetDisplay {
                display: DisplayPatch { face_layer: Some(SliceLayer::Wave), ..Default::default() },
            },
        ],
    );
    cut(&e, CutSide::Hi, 2.0);
    tick_until_ready(&e);
    store.clear();
    submit(&e, vec![Command::SetFrame { frame: 3 }]);
    tick_until_ready(&e);
    let calls = store.calls();
    assert!(!calls.is_empty());
    assert!(calls.iter().all(|c| c.grid == 0), "grid 1 cut away: {calls:?}");
    assert!(e.current_plan().unwrap().lower.is_empty());

    // Uncut, seen from straight above: only the top face, no grid-1 request.
    submit(
        &e,
        vec![
            Command::ResetCuts,
            Command::SetCamera {
                camera: CameraPatch { pitch_deg: Some(90.0), ..Default::default() },
            },
        ],
    );
    tick_until_ready(&e);
    store.clear();
    submit(&e, vec![Command::SetFrame { frame: 5 }]);
    tick_until_ready(&e);
    let calls = store.calls();
    assert!(calls.iter().all(|c| c.grid == 0), "grid 1 not visible: {calls:?}");
}

/// Pixel of a world point (true km) under the screenshot's camera.
fn pixel(cam: &svs_core::Camera, size: [u32; 2], p: DVec3) -> [f64; 2] {
    let m = cam.matrices(size).view_proj;
    let v = m * DVec4::new(p.x, p.y, p.z * cam.exaggeration(), 1.0);
    let (x, y) = (v.x / v.w, v.y / v.w);
    [(x + 1.0) / 2.0 * f64::from(size[0]), (1.0 - y) / 2.0 * f64::from(size[1])]
}

/// The west face seen face-on from the west with an orthographic camera: the pixels, the
/// camera, the size, the checked rect `[c0, c1, r0, r1]` and the face's x.
fn west_face(
    store: SyntheticStore,
    layer: SliceLayer,
) -> (Vec<u8>, svs_core::Camera, [u32; 2], [usize; 4], f64) {
    let counting = Counting::new(store);
    let e = engine(counting, Some(gpu()), options(2, [400, 400]));
    let g = e.scene().grid;
    let (y0, y1) = (g.node_world_km([0, 0, 0]).y, g.node_world_km([g.shape[0] - 1, 0, 0]).y);
    let x0 = g.node_world_km([0, 0, 0]).x;
    let bottom_km = -7.0;
    submit(
        &e,
        vec![
            Command::SetLayers {
                layers: LayersPatch {
                    rupture: Some(false),
                    hypocentre: Some(false),
                    pick_markers: Some(false),
                    domain_box: Some(false),
                    grid_outlines: Some(false),
                    ..Default::default()
                },
            },
            Command::SetDisplay {
                display: DisplayPatch { face_layer: Some(layer), ..Default::default() },
            },
            Command::SetCamera {
                camera: CameraPatch {
                    target_km: Some([x0, 0.5 * (y0 + y1), -3.5]),
                    yaw_deg: Some(-90.0),
                    pitch_deg: Some(0.0),
                    distance_km: Some(30.0),
                    projection: Some(Projection::Orthographic { height_km: 9.0 }),
                    vertical_exaggeration: Some(1.0),
                },
            },
        ],
    );
    let size = [400u32, 400];
    let (rgba, _) =
        e.screenshot_rgba_with(size[0], size[1], None, Duration::from_secs(30)).unwrap();
    let rec = e.last_screenshot_draw().unwrap();
    // The face's pieces were drawn.
    let pieces =
        rec.plan.planes.iter().filter(|p| p.kind == PlaneKind::Face(svs_engine::Face::JLo)).count();
    assert_eq!(
        pieces,
        3,
        "{:?}",
        rec.plan.planes.iter().map(|p| (p.label(), p.grid, p.level)).collect::<Vec<_>>()
    );
    let a = pixel(&rec.camera, size, DVec3::new(x0, y0, -1.0));
    let b = pixel(&rec.camera, size, DVec3::new(x0, y1, bottom_km + 0.05));
    let (c0, c1) = (a[0].min(b[0]).ceil() as usize + 3, a[0].max(b[0]).floor() as usize - 3);
    let (r0, r1) = (a[1].min(b[1]).ceil() as usize + 3, a[1].max(b[1]).floor() as usize - 3);
    assert!(c1 > c0 + 100 && r1 > r0 + 100, "face rect {a:?} {b:?}");
    (rgba, rec.camera.clone(), size, [c0, c1, r0, r1], x0)
}

/// Background pixels inside the west face (true-depth rows `[z_top, z_bottom]` km).
fn gaps_in_west_face(store: SyntheticStore, layer: SliceLayer) -> (usize, usize) {
    let (rgba, camera, size, [c0, c1, r0, r1], x0) = west_face(store, layer);
    let y0 = 0.0;
    let bg = svs_render::BACKGROUND_RGB;
    let mut gaps = 0;
    for r in r0..=r1 {
        for c in c0..=c1 {
            let px = &rgba[(r * size[0] as usize + c) * 4..][..3];
            if (0..3).all(|k| (i32::from(px[k]) - i32::from(bg[k])).abs() <= 2) {
                gaps += 1;
            }
        }
    }
    // The boundaries' rows are inside the checked rect.
    for z in [-2.3, -3.8] {
        let p = pixel(&camera, size, DVec3::new(x0, y0, z));
        assert!(p[1] > r0 as f64 + 2.0 && p[1] < r1 as f64 - 2.0, "boundary row {p:?}");
    }
    (gaps, (r1 - r0 + 1) * (c1 - c0 + 1))
}

#[test]
fn pieces_leave_no_gap_at_the_slab_and_grid_interfaces_flat() {
    for layer in [SliceLayer::Vs, SliceLayer::Wave] {
        let (gaps, n) = gaps_in_west_face(SyntheticStore::stacked(), layer);
        assert_eq!(gaps, 0, "{layer:?}: {gaps} background pixels of {n}");
    }
}

#[test]
fn pieces_leave_no_gap_at_the_slab_and_grid_interfaces_with_relief() {
    let (gaps, n) =
        gaps_in_west_face(SyntheticStore::stacked().with_hill(100.0, 600.0), SliceLayer::Vs);
    assert_eq!(gaps, 0, "{gaps} background pixels of {n}");
}

/// WP-MG3: no colour step where the level-0 slab meets the level-1 rest. Both pieces draw
/// level 1 with the slab's lateral detail faded out over one coarse cell, so no single
/// pixel row across the boundary changes colour more than rows a little away from it (a
/// step concentrates the whole difference in one row; the fade spreads it over ~9 rows
/// here).
#[test]
fn slab_boundary_shows_no_colour_step() {
    let (rgba, camera, size, [c0, c1, r0, r1], x0) =
        west_face(SyntheticStore::stacked(), SliceLayer::Wave);
    let rb = pixel(&camera, size, DVec3::new(x0, 0.0, -2.3))[1].round() as usize;
    assert!(rb > r0 + 40 && rb + 40 < r1);
    // Mean colour change between rows r and r + 1 over the face's columns.
    let jump = |r: usize| {
        let mut sum = 0.0;
        for c in c0..=c1 {
            let a = &rgba[(r * size[0] as usize + c) * 4..][..3];
            let b = &rgba[((r + 1) * size[0] as usize + c) * 4..][..3];
            sum += (0..3).map(|k| (f64::from(a[k]) - f64::from(b[k])).abs()).sum::<f64>();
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
