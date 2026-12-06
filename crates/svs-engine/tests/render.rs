//! The engine on a headless GPU (run on both adapters): ticks render the block,
//! screenshots wait for residency and equal a direct svs-render draw of the same textures,
//! overlays paint over them, and the ticking thread makes no store calls.

mod common;

use common::*;
use std::sync::Arc;
use std::time::Duration;
use svs_render::{RenderTarget, Renderer, StaticScene};
use svs_session::{Axis, Command, CutSide, SlicePosition};
use svs_store::SceneStore;

fn distinct(rgba: &[u8]) -> usize {
    let mut v: Vec<[u8; 3]> = rgba.chunks(4).map(|c| [c[0], c[1], c[2]]).collect();
    v.sort_unstable();
    v.dedup();
    v.len()
}

#[test]
fn screenshot_equals_a_direct_render_of_the_same_textures() {
    let store = Counting::single();
    let gpu = gpu();
    let e = engine(store.clone(), Some(gpu.clone()), options(2, [640, 400]));
    // A cut block, so clipped faces and the volume-sourced top face are exercised.
    submit(
        &e,
        vec![Command::SetCut { axis: Axis::X, side: CutSide::Lo, to: SlicePosition::Index(8) }],
    );
    let (w, h) = (800, 500);
    let me = std::thread::current().id();
    let (rgba, meta) = e.screenshot_rgba_with(w, h, None, Duration::from_secs(30)).unwrap();
    assert!(store.calls().iter().all(|c| c.thread != me), "the screenshot caller decoded");
    assert_eq!(rgba.len(), (w * h * 4) as usize);
    assert!(distinct(&rgba) > 50, "faces drawn ({} colours)", distinct(&rgba));
    assert_eq!(meta.revision, e.snapshot().revision);
    assert_eq!(meta.levels.len(), 3, "three faces: {:?}", meta.levels);

    let rec = e.last_screenshot_draw().unwrap();
    assert_eq!(rec.size, [w, h]);
    // Each side face is two pieces: the level-0 slab and the level-1 rest.
    let side = rec.plan.pieces.iter().filter(|p| !p.surface).count();
    assert_eq!(side, 4, "two side faces clipped to the cut block");
    assert!(rec.plan.block.is_some());
    assert!(rec.plan.pieces.last().unwrap().surface, "the top face is the surface, clipped too");
    let scene = e.scene().clone();
    let statics = StaticScene {
        luts: store.meta().luts.clone(),
        rupture: store.rupture().cloned().map(Arc::new),
    };
    let r = Renderer::new(&gpu, &scene, &statics);
    let target = RenderTarget::new(&gpu, [w, h]);
    r.draw(&gpu, &target, &rec.view(), &rec.draw_list(&scene), &rec.textures);
    let direct = target.read_rgba(&gpu);
    let differ = direct.chunks(4).zip(rgba.chunks(4)).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} pixels differ from the direct render");

    // With overlays: same scene underneath, overlays on top.
    let with = e.screenshot_rgba(w, h, Duration::from_secs(30)).unwrap();
    if let Ok(dir) = std::env::var("SVS_ENGINE_PNG_DIR") {
        let p = std::path::Path::new(&dir).join("engine_screenshot.png");
        image::save_buffer(&p, &with, w, h, image::ExtendedColorType::Rgba8).unwrap();
    }
    let changed = with.chunks(4).zip(rgba.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(changed > 1000, "overlays painted {changed} pixels");
}

#[test]
fn ticks_render_the_block_and_report_stats() {
    let store = Counting::single();
    let e = engine(store.clone(), Some(gpu()), options(2, [480, 320]));
    tick_until_ready(&e);
    let (rgba, size) = e.read_frame_rgba().unwrap();
    assert_eq!(size, [480, 320]);
    assert!(distinct(&rgba) > 50);
    let st = e.status();
    let fs = &st.frame_stats;
    assert!(fs.complete && fs.values_decoded > 0 && fs.bytes_requested == fs.values_decoded);
    assert!(fs.upload_ms > 0.0 && fs.render_ms > 0.0, "{fs:?}");
    let planes: Vec<&str> = fs.levels.iter().map(|l| l.plane.as_str()).collect();
    // Each side face is two pieces: the level-0 slab and the level-1 rest.
    assert_eq!(planes, ["volume", "face:i_lo", "face:i_lo", "face:j_lo", "face:j_lo", "face:top"]);
    assert!(st.memory.vram_bytes > 0);
    let me = std::thread::current().id();
    assert!(store.calls().iter().all(|c| c.thread != me));
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)).sqrt()
}

/// At vertical exaggeration 2, with a cut on the
/// camera-facing side, the domain box is the cut block's outline (no edge of the uncut
/// domain in front of the cut face, no disagreement in depth extent) and its hidden edges
/// are depth-tested away behind the faces: every box pixel lies on a visible block edge.
#[test]
fn domain_box_outlines_the_cut_block_and_hides_behind_its_faces_at_ve_two() {
    use svs_engine::{Face, visible_faces};
    use svs_session::{CameraPatch, LayersPatch};
    let store = Counting::single();
    let e = engine(store, Some(gpu()), options(2, [640, 400]));
    let g = e.scene().grid;
    let centre = (g.node_world_km([0, 0, 0]) + g.node_world_km(g.shape.map(|n| n - 1))) / 2.0;
    submit(
        &e,
        vec![
            Command::SetCut { axis: Axis::X, side: CutSide::Hi, to: SlicePosition::Index(22) },
            Command::SetLayers {
                layers: LayersPatch {
                    rupture: Some(false),
                    hypocentre: Some(false),
                    ..Default::default()
                },
            },
            Command::SetCamera {
                camera: CameraPatch {
                    target_km: Some(centre.to_array()),
                    yaw_deg: Some(25.0),
                    pitch_deg: Some(28.0),
                    distance_km: Some(28.0),
                    vertical_exaggeration: Some(2.0),
                    ..Default::default()
                },
            },
        ],
    );
    let (w, h) = (800u32, 500u32);
    let (rgba, _) = e.screenshot_rgba_with(w, h, None, Duration::from_secs(30)).unwrap();
    let rec = e.last_screenshot_draw().unwrap();
    let cam = &rec.state.camera;
    assert_eq!(cam.vertical_exaggeration, 2.0);
    let cuts = rec.state.block.clamped(g.shape);
    let (a, b) = (
        g.node_world_km(cuts.map(|c| c[0] as usize)),
        g.node_world_km(cuts.map(|c| c[1] as usize)),
    );
    let (lo, hi) = (a.min(b), a.max(b));
    let corner = |x: bool, y: bool, z: bool| {
        glam::DVec3::new(
            if x { hi.x } else { lo.x },
            if y { hi.y } else { lo.y },
            if z { hi.z } else { lo.z },
        )
    };
    let vis: Vec<Face> = visible_faces(&g, &rec.state.block, cam).iter().map(|f| f.face).collect();
    let xf = |x: bool| if x { Face::JHi } else { Face::JLo };
    let yf = |y: bool| if y { Face::IHi } else { Face::ILo };
    let zf = |z: bool| if z { Face::Top } else { Face::Bottom };
    let mut edges = Vec::new();
    for s in [false, true] {
        for t in [false, true] {
            edges.push((corner(false, s, t), corner(true, s, t), yf(s), zf(t)));
            edges.push((corner(s, false, t), corner(s, true, t), xf(s), zf(t)));
            edges.push((corner(s, t, false), corner(s, t, true), xf(s), yf(t)));
        }
    }
    let visible_edges: Vec<([f64; 2], [f64; 2])> = edges
        .iter()
        .filter(|e| vis.contains(&e.2) || vis.contains(&e.3))
        .map(|e| (cam.project([w, h], e.0.to_array()).0, cam.project([w, h], e.1.to_array()).0))
        .collect();
    assert_eq!(visible_edges.len(), 9, "three visible faces have nine edges");
    let bx = svs_render::BOX_RGB;
    let mut n = 0;
    for (i, px) in rgba.chunks(4).enumerate() {
        if (0..3).any(|c| (i32::from(px[c]) - i32::from(bx[c])).abs() > 2) {
            continue;
        }
        n += 1;
        let p = [(i as u32 % w) as f64, (i as u32 / w) as f64];
        let d = visible_edges.iter().map(|(a, b)| seg_dist(p, *a, *b)).fold(f64::MAX, f64::min);
        assert!(d <= 1.5, "box pixel {p:?} is {d:.1} px from every visible block edge");
    }
    assert!(n > 200, "the box is drawn ({n} px)");
}

/// The faces' layer (`face_layer`, the GUI's Vs overlay) reaches the draw; the top face
/// then samples the volume instead of the surface dataset.
#[test]
fn face_layer_draws_the_faces_with_vs() {
    use svs_session::{DisplayPatch, SliceLayer};
    let store = Counting::single();
    let e = engine(store, Some(gpu()), options(2, [640, 400]));
    let (wave, _) = e.screenshot_rgba_with(400, 300, None, Duration::from_secs(30)).unwrap();
    assert!(e.last_screenshot_draw().unwrap().plan.pieces.iter().any(|p| p.surface));
    let layer = SliceLayer::WaveOverVs { wave_opacity: 0.3 };
    submit(
        &e,
        vec![Command::SetDisplay {
            display: DisplayPatch { face_layer: Some(layer), ..Default::default() },
        }],
    );
    let (vs, _) = e.screenshot_rgba_with(400, 300, None, Duration::from_secs(30)).unwrap();
    let rec = e.last_screenshot_draw().unwrap();
    assert!(rec.plan.pieces.iter().all(|p| !p.surface));
    // Two pieces (slab and rest) per side face and the top face.
    assert!(rec.plan.pieces.len() == 5 && rec.plan.pieces.iter().all(|p| p.layer == layer));
    let vs_key = svs_engine::Source::Static(svs_store::StaticField::Vs);
    assert!(rec.plan.statics.iter().any(|k| k.source == vs_key));
    assert_ne!(wave, vs);
}

/// With the faces showing Vs the uncut top face draws the stored full-resolution
/// surface Vs (`StaticField::SurfaceVs`, grid 0 only), not the coarse volume's top layer;
/// a cut top face goes back to the volume.
#[test]
fn top_face_draws_the_stored_surface_vs() {
    use svs_session::{DisplayPatch, SliceLayer};
    use svs_store::StaticField;
    let e = engine(Counting::single(), Some(gpu()), options(2, [640, 400]));
    submit(
        &e,
        vec![
            Command::SetDisplay {
                display: DisplayPatch { face_layer: Some(SliceLayer::Vs), ..Default::default() },
            },
            Command::SetCamera {
                camera: svs_session::CameraPatch { pitch_deg: Some(90.0), ..Default::default() },
            },
        ],
    );
    let (with, _) = e.screenshot_rgba_with(400, 300, None, Duration::from_secs(30)).unwrap();
    let rec = e.last_screenshot_draw().unwrap();
    let has = |rec: &svs_engine::DrawRecord, f: StaticField| {
        rec.plan.statics.iter().any(|k| k.source == svs_engine::Source::Static(f))
    };
    assert!(has(&rec, StaticField::SurfaceVs), "{:?}", rec.plan.statics);
    let surface_vs = *(rec.textures.keys())
        .find(|k| k.source == svs_engine::Source::Static(StaticField::SurfaceVs))
        .expect("surface Vs resident");
    let [ni, nj, _] = e.scene().grid.shape;
    let sv = rec.textures[&surface_vs].texture();
    assert_eq!(svs_render::upload::texture_dims(sv), [ni, nj, 1]);
    let keys = rec.plan.keys(rec.plan.frame);
    assert!(
        keys.iter()
            .filter(|k| k.source == svs_engine::Source::Static(StaticField::SurfaceVs))
            .all(|k| k.grid == 0)
    );
    // The same view sampling the volume's Vs (surface Vs withheld) looks different: the
    // volume's Vs is the coarsest level's, the surface's is level 0.
    let mut volume_only = rec.clone();
    volume_only.textures.remove(&surface_vs);
    let r = e.renderer().unwrap();
    let gpu = e.gpu().unwrap();
    let scene = e.scene();
    let target = RenderTarget::new(gpu, [400, 300]);
    r.draw(gpu, &target, &rec.view(), &rec.draw_list(scene), &rec.textures);
    let direct = target.read_rgba(gpu);
    let list = volume_only.draw_list(scene);
    r.draw(gpu, &target, &volume_only.view(), &list, &volume_only.textures);
    let coarse = target.read_rgba(gpu);
    assert_eq!(direct, with, "the screenshot is the direct render");
    assert_ne!(direct, coarse, "surface Vs must change the top face");

    // Cut the top: the face is interior, no surface Vs.
    submit(
        &e,
        vec![Command::SetCut {
            axis: Axis::Z,
            side: CutSide::Lo,
            to: SlicePosition::DeltaNodes(2),
        }],
    );
    e.screenshot_rgba_with(400, 300, None, Duration::from_secs(30)).unwrap();
    let rec = e.last_screenshot_draw().unwrap();
    assert!(!has(&rec, StaticField::SurfaceVs));
}
