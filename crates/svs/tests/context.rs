//! Geographic context of the fixture stores, flat (`fake_single`) and draped on the hill
//! (`fake_multigrid`): draped vertices on the relief, the town marker's pixel and label, crowding, layer toggles, cuts, attribution.

mod common;

use common::*;
use glam::DVec3;
use svs::render::FrameView;
use svs::render::context::{self as cx, LIFT_KM};
use svs::state::{SliceLayer, ViewState};
use svs_store::SceneStore;
use svs_store::{Axis, LineKind, PlaceKind};

fn fixture(hill: bool) -> Fixture {
    if hill { Fixture::multigrid() } else { Fixture::new() }
}

/// The store's context, as the reader gives it.
fn context(fx: &Fixture) -> std::sync::Arc<svs_store::Context> {
    fx.store.context().expect("fixture context")
}

/// The relief top face with every context layer of `Layers::default()` on.
fn context_state(fx: &Fixture) -> ViewState {
    let mut s = bare_state(&fx.scene, &[(Axis::Z, 0, SliceLayer::Relief)]);
    let d = svs::state::Layers::default();
    s.layers.towns = d.towns;
    s.layers.stations = d.stations;
    s.layers.lakes = d.lakes;
    s.layers.coast = d.coast;
    s.layers.basins = d.basins;
    s
}

fn lists(
    fx: &Fixture,
    state: &ViewState,
    cam: &svs::camera::Camera,
    size: [u32; 2],
) -> svs::render::ContextDrawLists {
    let state = ViewState { camera: cam.clone(), ..state.clone() };
    fx.renderer.context_draw_lists(&FrameView { state: &state, size, block: None })
}

/// The labels the overlay would place (egui's fonts, as `overlay::paint_context`).
fn labels(scene: &svs_store::SceneInfo, state: &ViewState, size: [u32; 2]) -> Vec<cx::PlacedLabel> {
    let ctx = egui::Context::default();
    let mut out = Vec::new();
    let mut full = ctx.run_ui(egui::RawInput::default(), |ui| {
        let painter = ui.ctx().layer_painter(egui::LayerId::background());
        out = svs::render::overlay::context_labels(&painter, scene, state, size);
    });
    full.textures_delta.clear();
    out
}

#[test]
fn draped_vertices_sit_on_the_relief_model() {
    let fx = fixture(true);
    let topo = fx.scene.topography.clone().expect("hill");
    let state = context_state(&fx);
    let size = [480u32, 400];
    // Close enough that the frame's mesh step is the base step (exact ground).
    let mut cam = map_camera(&fx.scene, 0.004, size);
    cam.pitch_deg = 50.0;
    let step = fx.renderer.relief_mesh_step(&cam, size).unwrap();
    assert_eq!(step.0, step.1, "fine view");
    let l = lists(&fx, &state, &cam, size);
    let g = fx.scene.grid;
    let cell = g.h_m[0].min(g.h_m[1]) / 1000.0;
    let mut n = 0;
    for (_, pieces) in &l.lines {
        for piece in pieces {
            for w in piece.windows(2) {
                let d = DVec3::new(w[1].x - w[0].x, w[1].y - w[0].y, 0.0).length();
                assert!(d <= cell + 1e-6, "segment {d} km > one cell");
            }
            for p in piece {
                let q = topo.displace_km_at(0, DVec3::new(p.x, p.y, 0.0));
                assert!((p.z - (q.z + LIFT_KM)).abs() < 1e-9, "{p:?} vs {q:?}");
                n += 1;
            }
        }
    }
    assert!(n > 50, "{n} vertices");
    for (_, p) in &l.places {
        let q = topo.displace_km(DVec3::new(p[0], p[1], 0.0));
        assert!((p[2] - (q.z + LIFT_KM)).abs() < 1e-9);
    }
    // A coarse view: vertices never below the coarse mesh's own lattice interpolation,
    // and on the model at lattice nodes.
    let far = map_camera(&fx.scene, 0.2, size);
    let coarse = fx.renderer.relief_mesh_step(&far, size).unwrap();
    assert!(coarse.0 > coarse.1, "coarse view {coarse:?}");
    let lc = lists(&fx, &state, &far, size);
    for (_, pieces) in &lc.lines {
        for p in pieces.iter().flatten() {
            let q = topo.displace_km_at(0, DVec3::new(p.x, p.y, 0.0));
            assert!(p.z.is_finite() && p.z >= q.z - 0.2, "{p:?} far below {q:?}");
        }
    }
}

#[test]
fn town_marker_lands_on_its_pixel_with_a_clear_label() {
    for hill in [false, true] {
        let fx = fixture(hill);
        let mut state = context_state(&fx);
        state.layers.stations = false;
        let size = [400u32, 400];
        let cam = map_camera(&fx.scene, 0.025, size);
        state.camera = cam.clone();
        let img = fx.render(&state, &cam, size, none);
        save_sample(&format!("context_map_hill{hill}.png"), &img);
        let ctx = context(&fx);
        let wanaka = ctx.places.iter().find(|p| p.rank == 0 && p.kind == PlaceKind::Town).unwrap();
        let pos = cx::Ground::of(&fx.scene).point(wanaka.xy_km[0], wanaka.xy_km[1]);
        let (px, vis) = cam.project(size, pos.to_array());
        assert!(vis);
        // The map camera puts the store's (X, Y) of the town at a known pixel.
        let [x, y] = wanaka.xy_km;
        let expect =
            [(x - cam.target_km[0]) / 0.025 + 199.5, 199.5 - (y - cam.target_km[1]) / 0.025];
        assert!(
            (px[0] - expect[0]).abs() < 1e-6 && (px[1] - expect[1]).abs() < 1e-6,
            "{px:?} {expect:?}"
        );
        assert_eq!(img.at_px(px), cx::TOWN_RGB, "town dot at {px:?}");
        let placed = labels(&fx.scene, &state, size);
        let l = placed.iter().find(|l| l.text == "Wānaka").expect("Wānaka labelled");
        assert_eq!(l.anchor_px, [px[0] as f32, px[1] as f32]);
        for o in placed.iter().filter(|o| o.text != l.text) {
            let r = (&l.rect, &o.rect);
            assert!(
                r.0[2] <= r.1[0] || r.1[2] <= r.0[0] || r.0[3] <= r.1[1] || r.1[3] <= r.0[1],
                "{} overlaps {}",
                l.text,
                o.text
            );
        }
        // The basin is named once, in view.
        assert_eq!(placed.iter().filter(|l| l.text == "Wanaka").count(), 1);
    }
}

#[test]
fn crowded_views_drop_the_lower_ranks() {
    let fx = fixture(false);
    let mut state = context_state(&fx);
    state.layers.basins = false;
    state.layers.stations = false;
    let towns = context(&fx).places.iter().filter(|p| p.kind == PlaceKind::Town).count();
    // Zoomed far out in a small view: the towns are a few pixels apart and every label is
    // tried; the ones placed are a prefix by rank among the towns that compete for the
    // same space, and the most prominent always wins.
    // (The fixture has two towns, 2.6 km apart: a short view at 0.3 km/px, narrow enough
    // that the outcome does not hinge on egui's font metrics, which differ between the
    // crate's and the workspace's feature sets.)
    let size = [120u32, 50];
    state.camera = map_camera(&fx.scene, 0.3, size);
    let placed = labels(&fx.scene, &state, size);
    let names: Vec<&str> = placed.iter().map(|l| l.text.as_str()).collect();
    assert!(names.contains(&"Wānaka"), "{names:?}");
    assert!(names.len() < towns, "crowded view kept every label: {names:?}");
    // The cap keeps the most prominent: density 0.025 (cap 1) keeps rank 0.
    state.camera = map_camera(&fx.scene, 0.025, [400, 400]);
    state.display.label_density = 0.025;
    let names: Vec<String> =
        labels(&fx.scene, &state, [400, 400]).into_iter().map(|l| l.text).collect();
    assert_eq!(names, ["Wānaka"]);
    // Density 0: no labels at all; the markers stay.
    state.display.label_density = 0.0;
    assert!(labels(&fx.scene, &state, [400, 400]).is_empty());
    assert_eq!(lists(&fx, &state, &state.camera.clone(), [400, 400]).places.len(), towns);
}

#[test]
fn layer_toggles_change_the_draw_lists_and_the_attribution() {
    let fx = fixture(true);
    let size = [400u32, 400];
    let cam = map_camera(&fx.scene, 0.025, size);
    let mut state = context_state(&fx);
    let kinds = |s: &ViewState| -> Vec<LineKind> {
        lists(&fx, s, &cam, size).lines.iter().map(|l| l.0).collect()
    };
    let ctx = context(&fx);
    assert_eq!(kinds(&state), [LineKind::Lake, LineKind::Coast, LineKind::Basin]);
    assert_eq!(lists(&fx, &state, &cam, size).places.len(), ctx.places.len());
    assert!(cx::attribution_shown(&fx.scene, &state));
    state.layers.rivers = true;
    state.layers.roads = true;
    assert_eq!(kinds(&state).len(), 5);
    state.layers.towns = false;
    let p = lists(&fx, &state, &cam, size).places;
    assert!(p.len() == 1 && p[0].0 == PlaceKind::Station);
    for l in [
        &mut state.layers.stations,
        &mut state.layers.lakes,
        &mut state.layers.coast,
        &mut state.layers.rivers,
        &mut state.layers.roads,
        &mut state.layers.basins,
    ] {
        *l = false;
    }
    let l = lists(&fx, &state, &cam, size);
    assert!(l.lines.is_empty() && l.places.is_empty());
    assert!(!cx::attribution_shown(&fx.scene, &state));
    // A scene without context: nothing, and no attribution even with the layers on.
    let mut scene = fx.scene.clone();
    (scene.context, scene.context_summary) = (None, None);
    let plain = Fixture::with_scene(fx.store.clone(), scene);
    let s = context_state(&plain);
    assert!(lists(&plain, &s, &cam, size).lines.is_empty());
    assert!(!cx::attribution_shown(&plain.scene, &s));
}

#[test]
fn cuts_remove_lines_and_labels() {
    let fx = fixture(true);
    let size = [400u32, 400];
    let cam = map_camera(&fx.scene, 0.025, size);
    let mut state = context_state(&fx);
    state.camera = cam.clone();
    // Cut the east part away at X = 9 km (j index of the node nearest 9 km).
    let g = fx.scene.grid;
    let j = ((9.0 * 1000.0 - g.origin_m[1]) / g.h_m[1]).round() as u32;
    cut_at(&fx.scene, &mut state, 1, 1, j);
    let x_cut = g.node_world_km([0, j as usize, 0]).x;
    let l = lists(&fx, &state, &cam, size);
    assert!(!l.lines.is_empty());
    for p in l.lines.iter().flat_map(|k| k.1.iter().flatten()) {
        assert!(p.x <= x_cut + 1e-9, "line vertex at {} beyond the cut {x_cut}", p.x);
    }
    assert!(l.places.iter().all(|p| p.1[0] <= x_cut));
    let names: Vec<String> = labels(&fx.scene, &state, size).into_iter().map(|l| l.text).collect();
    assert!(!names.iter().any(|n| n == "Wānaka"), "{names:?}");
    assert!(names.iter().any(|n| n == "Glenorchy"), "{names:?}");
    // The top cut down: nothing is draped.
    cut_at(&fx.scene, &mut state, 2, 0, 2);
    let l = lists(&fx, &state, &cam, size);
    assert!(l.lines.is_empty() && l.places.is_empty());
    assert!(labels(&fx.scene, &state, size).is_empty());
}

#[test]
fn hidden_places_lose_their_labels() {
    // Low oblique across the hill: a town behind the summit is hidden, one in front is not.
    let fx = fixture(true);
    let size = [480u32, 360];
    let g = fx.scene.grid;
    let c = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    let mut state = context_state(&fx);
    state.layers.basins = false;
    let mut cam = ortho_camera(DVec3::new(c.x, c.y, 0.5), 0.0, 3.0, 0.03, size);
    cam.vertical_exaggeration = 3.0;
    state.camera = cam.clone();
    let ground = cx::Ground::of(&fx.scene);
    let clip = cx::clip_rect(&fx.scene, &state).unwrap();
    let proj = cx::Projector::new(&cam, size);
    let ctx = context(&fx);
    let hidden: Vec<bool> = ctx
        .places
        .iter()
        .map(|p| proj.occluded(&ground, &fx.scene, &clip, ground.point(p.xy_km[0], p.xy_km[1])))
        .collect();
    assert!(hidden.iter().any(|h| *h) && hidden.iter().any(|h| !*h), "{hidden:?}");
    let names: Vec<String> = labels(&fx.scene, &state, size).into_iter().map(|l| l.text).collect();
    for (p, h) in ctx.places.iter().zip(&hidden) {
        if *h {
            assert!(!names.contains(&p.name), "{} is hidden but labelled", p.name);
        }
    }
    // From straight above nothing is hidden.
    let top = map_camera(&fx.scene, 0.025, size);
    let proj = cx::Projector::new(&top, size);
    assert!(ctx.places.iter().all(|p| !proj.occluded(
        &ground,
        &fx.scene,
        &clip,
        ground.point(p.xy_km[0], p.xy_km[1])
    )));
}

fn save_sample(name: &str, img: &Image) {
    img.save(&sample_path(name));
}

/// The texts the overlays paint for a state (galleys of the painted text shapes).
fn painted_texts(fx: &Fixture, state: &ViewState) -> Vec<String> {
    let scene = &fx.scene;
    let ctx = egui::Context::default();
    // The context only: no colour bar, compass, time or slice labels.
    let mut state = state.clone();
    let l = &mut state.layers;
    (l.colour_bar, l.compass, l.time_label, l.labels) = (false, false, false, false);
    let luts = fx.luts();
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        let painter = ui.ctx().layer_painter(egui::LayerId::background());
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 400.0));
        svs::render::overlay::paint(&painter, rect, scene, luts, &state, false);
    });
    out.textures_delta.clear();
    let mut texts: Vec<String> = out
        .shapes
        .iter()
        .filter_map(|s| match &s.shape {
            egui::Shape::Text(t) => Some(t.galley.text().to_owned()),
            _ => None,
        })
        .collect();
    texts.dedup();
    texts
}

#[test]
fn attribution_is_painted_iff_a_context_layer_is_on() {
    let fx = fixture(false);
    let mut state = context_state(&fx);
    state.camera = map_camera(&fx.scene, 0.025, [400, 400]);
    let attribution = fx.scene.context.as_ref().unwrap().attribution.clone();
    let texts = painted_texts(&fx, &state);
    assert!(texts.contains(&attribution), "{texts:?}");
    assert!(texts.iter().any(|t| t == "Wānaka"));
    // Only rivers on (no labels): still attributed.
    let l = &mut state.layers;
    (l.towns, l.stations, l.lakes, l.coast, l.basins, l.rivers) =
        (false, false, false, false, false, true);
    assert_eq!(painted_texts(&fx, &state), std::slice::from_ref(&attribution));
    state.layers.rivers = false;
    assert!(painted_texts(&fx, &state).is_empty());
}

/// Label placement is cached per thread while nothing it depends on changes: the
/// time never invalidates it; the camera, the layers, the viewport and the scene do.
#[test]
fn label_cache_invalidation() {
    let fx = fixture(true);
    let state = context_state(&fx);
    let size = [480u32, 400];
    let stats = svs::render::overlay::label_cache_stats;
    let (h0, m0) = stats();
    let first = labels(&fx.scene, &state, size);
    assert!(!first.is_empty(), "the view must place labels");
    assert_eq!(stats(), (h0, m0 + 1));
    assert_eq!(labels(&fx.scene, &state, size), first);
    assert_eq!(stats(), (h0 + 1, m0 + 1), "same inputs: a hit");

    let mut later = state.clone();
    later.set_frame(&fx.scene, later.frame(&fx.scene) + 1);
    assert_eq!(labels(&fx.scene, &later, size), first);
    assert_eq!(stats(), (h0 + 2, m0 + 1), "the time does not invalidate");

    let mut turned = state.clone();
    turned.camera.yaw_deg += 30.0;
    labels(&fx.scene, &turned, size);
    assert_eq!(stats(), (h0 + 2, m0 + 2), "the camera invalidates");

    let mut fewer = state.clone();
    fewer.layers.towns = !fewer.layers.towns;
    labels(&fx.scene, &fewer, size);
    assert_eq!(stats().1, m0 + 3, "the layers invalidate");

    labels(&fx.scene, &state, [481, 400]);
    assert_eq!(stats().1, m0 + 4, "the viewport invalidates");

    let other = fixture(false);
    labels(&other.scene, &state, size);
    assert_eq!(stats().1, m0 + 5, "another scene invalidates");
}
