//! The engine on the multi-grid fixture store (`fake_multigrid`: a curvilinear 200 m
//! grid over a hill, level 0 for k < 4 of 6, over a 400 m grid of 4 layers and an 800 m
//! grid of 4 layers on a shifted lateral window; scene layers 0-5, 6-9 and 10-13):
//! planes split into one piece per part meeting at the part boundaries; a depth cut just
//! above / below the first interface samples the grid that owns that depth; no request
//! for level 0 below the slab; the lower grids are not requested when cut away or not
//! visible; and (GPU, both adapters) the pieces of a side face leave no background pixel
//! between them.

mod common;

use common::*;
use glam::{DVec3, DVec4};
use std::time::Duration;
use svs_core::{Axis, Projection};
use svs_engine::{Owner, Piece, Source, plan};
use svs_session::{
    CameraPatch, Command, CutSide, DisplayPatch, LayersPatch, SliceLayer, SlicePosition, ViewState,
};
use svs_store::SceneStore;

/// Scene k of grid 0's slab boundary and of the two grid interfaces.
const SLAB: f64 = 3.5;
const INTERFACES: [f64; 2] = [5.0, 9.0];
/// The last scene layer.
const BOTTOM: f64 = 13.0;

#[test]
fn side_faces_split_into_pieces_meeting_at_the_part_boundaries() {
    let scene = svs_store::scene_info(&*multigrid());
    assert_eq!(scene.grid.shape, [41, 37, 14]);
    let state = ViewState::initial(&scene);
    // The scene-k range of a piece's part, within the block.
    let k_range = |pc: &Piece| [pc.part.k_range[0].max(0.0), pc.part.k_range[1].min(BOTTOM)];
    // Close enough for level 0 everywhere it exists.
    let p = plan(&scene, &state, [4000, 3000], None);
    for face in ["face:i_lo", "face:j_lo"] {
        let pieces: Vec<_> = p.pieces.iter().filter(|pc| pc.label() == face).collect();
        let summary: Vec<_> =
            pieces.iter().map(|pc| (pc.part.grid, pc.level, k_range(pc))).collect();
        assert_eq!(pieces.len(), 4, "{face}: {summary:?}");
        assert_eq!(summary[0], (0, 0, [0.0, SLAB]), "{face}");
        assert_eq!(summary[1], (0, 1, [SLAB, INTERFACES[0]]), "{face}");
        assert_eq!(summary[2], (1, 0, [INTERFACES[0], INTERFACES[1]]), "{face}");
        assert_eq!(summary[3], (2, 0, [INTERFACES[1], BOTTOM]), "{face}");
        // Level 0 of grid 0 is a plane request; grid 0's level 1 is its coarsest,
        // sampled from the resident volume.
        let source = |pc: &Piece| pc.request.map(|k| k.source);
        assert!(matches!(source(pieces[0]), Some(Source::Plane { .. })), "{face}");
        assert_eq!(source(pieces[1]), None, "{face}");
        for pc in &pieces[2..] {
            assert!(matches!(source(pc), None | Some(Source::Plane { .. })), "{face}");
        }
        // Adjacent pieces meet on the part boundary.
        for w in pieces.windows(2) {
            let z = |pc: &Piece, f: fn(f64, f64) -> f64| {
                pc.quad.corners().iter().map(|c| c.z).fold(pc.quad.corner.z, f)
            };
            assert_eq!(z(w[0], f64::min), z(w[1], f64::max), "{face}");
        }
    }
    // The top face is the surface; one piece.
    let top: Vec<_> = p.pieces.iter().filter(|pc| pc.label() == "face:top").collect();
    assert_eq!(top.len(), 1);
    assert!(
        top[0].surface && top[0].request.map(|k| k.source) == Some(Source::Surface { crop: None })
    );
    // Every grid's coarsest volume is wanted (the lower grids have one level).
    let vols: Vec<(u8, u8)> = p.volumes[1..].iter().map(|k| (k.grid, k.level)).collect();
    assert_eq!(vols, [(1, 0), (2, 0)]);
    let keys = p.keys(0);
    assert!(keys.iter().any(|k| k.grid == 1 && k.source == Source::Volume));

    // Far away: grid 0's slab and rest both at level 1, its coarsest: no plane request.
    let far = plan(&scene, &state, [16, 12], None);
    let j: Vec<_> = far.pieces.iter().filter(|pc| pc.label() == "face:j_lo").collect();
    let summary: Vec<_> = j.iter().map(|pc| (pc.part.grid, pc.level, k_range(pc))).collect();
    assert!(j.len() >= 2, "{summary:?}");
    assert_eq!(summary[0], (0, 1, [0.0, SLAB]));
    assert_eq!(summary[1], (0, 1, [SLAB, INTERFACES[0]]));
    assert!(j[..2].iter().all(|pc| pc.request.is_none()), "{summary:?}");
    for w in summary.windows(2) {
        assert_eq!(w[0].2[1], w[1].2[0]);
    }
}

fn cut(e: &svs_engine::Engine, side: CutSide, km: f64) {
    submit(e, vec![Command::SetCut { axis: Axis::Z, side, to: SlicePosition::PositionKm(km) }]);
}

#[test]
fn a_depth_cut_above_and_below_the_interface_samples_the_owning_grid() {
    let store = Counting::multigrid();
    let e = engine(store.clone(), None, options(3, [4000, 3000]));
    // 0.99 km: grid 0's last layer (the interface at 1 km belongs to grid 0).
    cut(&e, CutSide::Lo, 0.99);
    assert_eq!(e.snapshot().state.block.cuts[2][0], 5);
    tick_until_ready(&e);
    let p = e.current_plan().unwrap();
    let top: Vec<_> = p.pieces.iter().filter(|pl| pl.label() == "face:top").collect();
    assert_eq!(top.len(), 1);
    assert_eq!((top[0].part.grid, top[0].level), (0, 1), "below the slab: level 1");
    // Level 1 is grid 0's coarsest: drawn from its resident volume, no level-0 request.
    assert_eq!(top[0].request, None);
    assert!(store.calls().iter().all(|c| !matches!(c.kind, Kind::Plane(Axis::Z, _))));

    // 1.01 km: owned by grid 1 (its first layer, k = 0 at 1.4 km).
    store.clear();
    cut(&e, CutSide::Lo, 1.01);
    assert_eq!(e.snapshot().state.block.cuts[2][0], 6);
    tick_until_ready(&e);
    let p = e.current_plan().unwrap();
    let top: Vec<_> = p.pieces.iter().filter(|pl| pl.label() == "face:top").collect();
    assert_eq!(top.len(), 1);
    assert_eq!((top[0].part.grid, top[0].level), (1, 0));
    assert_eq!(top[0].index0, 6);
    // Grid 1 has one level: drawn from its (resident) volume.
    assert_eq!(top[0].request, None);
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
    let store = Counting::multigrid();
    let e = engine(store.clone(), None, options(3, [4000, 3000]));
    let views = [
        // The block as it opens, a depth cut inside the slab and one below it.
        vec![],
        vec![Command::SetCut { axis: Axis::Z, side: CutSide::Lo, to: SlicePosition::Index(2) }],
        vec![Command::SetCut { axis: Axis::Z, side: CutSide::Lo, to: SlicePosition::Index(5) }],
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
                Kind::Plane(Axis::Z, k) => assert!(k < 4, "level 0 below the slab: {c:?}"),
                Kind::Plane(..) | Kind::Surface => {}
                _ => panic!("no level-0 volume or static: {c:?}"),
            }
        }
    }

    // The lower grids cut away (depth hi at 0.5 km): no grid-1 or grid-2 request.
    submit(
        &e,
        vec![
            Command::ResetCuts,
            Command::SetDisplay {
                display: DisplayPatch { face_layer: Some(SliceLayer::Wave), ..Default::default() },
            },
        ],
    );
    cut(&e, CutSide::Hi, 0.5);
    tick_until_ready(&e);
    store.clear();
    submit(&e, vec![Command::SetFrame { frame: 3 }]);
    tick_until_ready(&e);
    let calls = store.calls();
    assert!(!calls.is_empty());
    assert!(calls.iter().all(|c| c.grid == 0), "lower grids cut away: {calls:?}");
    assert_eq!(e.current_plan().unwrap().volumes.len(), 1);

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
    assert!(calls.iter().all(|c| c.grid == 0), "lower grids not visible: {calls:?}");
}

/// Pixel of a world point (true km) under the screenshot's camera.
fn pixel(cam: &svs_core::Camera, size: [u32; 2], p: DVec3) -> [f64; 2] {
    let m = cam.matrices(size).view_proj;
    let v = m * DVec4::new(p.x, p.y, p.z * cam.exaggeration(), 1.0);
    let (x, y) = (v.x / v.w, v.y / v.w);
    [(x + 1.0) / 2.0 * f64::from(size[0]), (1.0 - y) / 2.0 * f64::from(size[1])]
}

/// The west face seen face-on from the west with an orthographic camera centred at depth
/// `centre_km`, `height_km` tall: the pixels, the camera, the size, the checked rect
/// `[c0, c1, r0, r1]` (from 0.3 km down to the bottom, clamped to the image) and the
/// face's x.
fn west_face(
    layer: SliceLayer,
    centre_km: f64,
    height_km: f64,
) -> (Vec<u8>, svs_core::Camera, [u32; 2], [usize; 4], f64) {
    let e = engine(Counting::multigrid(), Some(gpu()), options(2, [400, 400]));
    let g = e.scene().grid;
    let (y0, y1) = (g.node_world_km([0, 0, 0]).y, g.node_world_km([g.shape[0] - 1, 0, 0]).y);
    let x0 = g.node_world_km([0, 0, 0]).x;
    let bottom_km = -e.scene().grids.last().unwrap().depth_bottom_m / 1000.0;
    submit(
        &e,
        vec![
            Command::SetLayers {
                layers: LayersPatch {
                    rupture: Some(false),
                    hypocentre: Some(false),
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
                    target_km: Some([x0, 0.5 * (y0 + y1), -centre_km]),
                    yaw_deg: Some(-90.0),
                    pitch_deg: Some(0.0),
                    distance_km: Some(30.0),
                    projection: Some(Projection::Orthographic { height_km }),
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
        rec.plan.pieces.iter().filter(|p| p.owner == Owner::Face(svs_engine::Face::JLo)).count();
    assert_eq!(
        pieces,
        4,
        "{:?}",
        rec.plan.pieces.iter().map(|p| (p.label(), p.part.grid, p.level)).collect::<Vec<_>>()
    );
    let a = pixel(&rec.state.camera, size, DVec3::new(x0, y0, -0.3));
    let b = pixel(&rec.state.camera, size, DVec3::new(x0, y1, bottom_km + 0.05));
    let clamp = |lo: f64, hi: f64, n: u32| {
        ((lo.ceil().max(0.0) as usize) + 3, (hi.floor() as usize).min(n as usize - 1) - 3)
    };
    let (c0, c1) = clamp(a[0].min(b[0]), a[0].max(b[0]), size[0]);
    let (r0, r1) = clamp(a[1].min(b[1]), a[1].max(b[1]), size[1]);
    assert!(c1 > c0 + 100 && r1 > r0 + 100, "face rect {a:?} {b:?}");
    (rgba, rec.state.camera.clone(), size, [c0, c1, r0, r1], x0)
}

/// Background pixels inside the west face, the whole face in view.
fn gaps_in_west_face(layer: SliceLayer) -> (usize, usize) {
    let (rgba, camera, size, [c0, c1, r0, r1], x0) = west_face(layer, 2.9, 6.6);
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
    // The boundaries' rows (slab, then the two interfaces) are inside the checked rect.
    for z in [-slab_depth_km(), -1.0, -2.6] {
        let p = pixel(&camera, size, DVec3::new(x0, y0, z));
        assert!(p[1] > r0 as f64 + 2.0 && p[1] < r1 as f64 - 2.0, "boundary row {p:?}");
    }
    (gaps, (r1 - r0 + 1) * (c1 - c0 + 1))
}

/// Mean depth (km) of grid 0's slab boundary, halfway between layers 3 and 4.
fn slab_depth_km() -> f64 {
    let store = multigrid();
    let d = &store.meta().grids[0].layer_depth_m;
    0.5 * (d[3] + d[4]) / 1000.0
}

#[test]
fn pieces_leave_no_gap_at_the_slab_and_grid_interfaces() {
    for layer in [SliceLayer::Vs, SliceLayer::Wave] {
        let (gaps, n) = gaps_in_west_face(layer);
        assert_eq!(gaps, 0, "{layer:?}: {gaps} background pixels of {n}");
    }
}

/// No colour step where the level-0 slab meets the level-1 rest. Both pieces draw
/// level 1 with the slab's lateral detail faded out over one coarse cell, so no single
/// pixel row across the boundary changes colour more than rows a little away from it (a
/// step concentrates the whole difference in one row; the fade spreads it over many rows
/// at this zoom).
#[test]
fn slab_boundary_shows_no_colour_step() {
    let (rgba, camera, size, [c0, c1, r0, r1], x0) = west_face(SliceLayer::Wave, 0.7, 3.0);
    let rb = pixel(&camera, size, DVec3::new(x0, 0.0, -slab_depth_km()))[1].round() as usize;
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
