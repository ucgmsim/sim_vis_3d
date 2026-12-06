//! Geographic context of the fixture stores, flat (`fake_single`) and draped on the hill
//! (`fake_multigrid`): draped vertices on the relief, the town marker's pixel and label, and
//! as pixels and painted texts: crowding, layer toggles, cuts, hidden places, attribution.

mod common;

use common::*;
use glam::DVec3;
use svs::render::FrameView;
use svs::render::context::{self as cx, LIFT_KM};
use svs::state::{SliceLayer, ViewState};
use svs_store::{Axis, PlaceKind};

fn fixture(hill: bool) -> Fixture {
    if hill { Fixture::multigrid() } else { Fixture::new() }
}

/// The store's context, as the reader gives it.
fn context(fx: &Fixture) -> std::sync::Arc<svs_store::Context> {
    fx.store.scene().context.clone().expect("fixture context")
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

/// The names of the context's places of `kind`.
fn names_of(fx: &Fixture, kind: PlaceKind) -> Vec<String> {
    context(fx).places.iter().filter(|p| p.kind == kind).map(|p| p.name.clone()).collect()
}

/// The painted texts that are in `names`.
fn painted_among(fx: &Fixture, state: &ViewState, size: [u32; 2], names: &[String]) -> Vec<String> {
    painted_texts_at(fx, state, size).into_iter().filter(|t| names.contains(t)).collect()
}

/// `state` with every context layer off.
fn context_off(state: &ViewState) -> ViewState {
    let mut s = state.clone();
    let l = &mut s.layers;
    (l.towns, l.stations, l.lakes, l.coast, l.basins, l.rivers, l.roads) =
        (false, false, false, false, false, false, false);
    s
}

#[test]
fn crowded_views_drop_the_lower_ranks() {
    let fx = fixture(false);
    let mut state = context_state(&fx);
    state.layers.basins = false;
    state.layers.stations = false;
    let towns = names_of(&fx, PlaceKind::Town);
    // Zoomed far out in a small view: the towns are a few pixels apart and every label is
    // tried; the most prominent always wins and not all fit.
    // (The fixture has two towns, 2.6 km apart: a short view at 0.3 km/px, narrow enough
    // that the outcome does not hinge on egui's font metrics, which differ between the
    // crate's and the workspace's feature sets.)
    let size = [120u32, 50];
    state.camera = map_camera(&fx.scene, 0.3, size);
    let names = painted_among(&fx, &state, size, &towns);
    assert!(names.iter().any(|n| n == "Wānaka"), "{names:?}");
    assert!(names.len() < towns.len(), "crowded view kept every label: {names:?}");
    // The cap keeps the most prominent: density 0.025 (cap 1) keeps rank 0.
    let size = [400u32, 400];
    state.camera = map_camera(&fx.scene, 0.025, size);
    state.display.label_density = 0.025;
    assert_eq!(painted_among(&fx, &state, size, &towns), ["Wānaka"]);
    // Density 0: no labels at all; the town dot stays.
    state.display.label_density = 0.0;
    assert!(painted_among(&fx, &state, size, &towns).is_empty());
    let img = fx.render(&state, &state.camera.clone(), size, none);
    let wanaka = context(&fx).places.iter().find(|p| p.name == "Wānaka").unwrap().xy_km;
    let (px, _) = state
        .camera
        .project(size, cx::Ground::of(&fx.scene).point(wanaka[0], wanaka[1]).to_array());
    assert_eq!(img.at_px(px), cx::TOWN_RGB);
}

#[test]
fn layer_toggles_change_the_picture_and_the_painted_texts() {
    let fx = fixture(true);
    let size = [400u32, 400];
    let cam = map_camera(&fx.scene, 0.025, size);
    let mut state = context_state(&fx);
    state.camera = cam.clone();
    (state.layers.rivers, state.layers.roads) = (true, true);
    let render = |s: &ViewState| fx.render(s, &cam, size, none).rgba;
    let on = render(&state);
    type Toggle = fn(&mut svs::state::Layers);
    // (The fixture's rivers and roads are out of this view.)
    let toggles: [(&str, Toggle); 5] = [
        ("lakes", |l| l.lakes = false),
        ("coast", |l| l.coast = false),
        ("basins", |l| l.basins = false),
        ("towns", |l| l.towns = false),
        ("stations", |l| l.stations = false),
    ];
    for (name, off) in toggles {
        let mut s = state.clone();
        off(&mut s.layers);
        assert!(render(&s) != on, "turning {name} off changed no pixel");
    }
    // Towns off: no town is named; the attribution stays.
    let attribution = fx.scene.context.as_ref().unwrap().attribution.clone();
    let mut s = state.clone();
    s.layers.towns = false;
    let texts = painted_texts(&fx, &s);
    assert!(painted_among(&fx, &s, size, &names_of(&fx, PlaceKind::Town)).is_empty(), "{texts:?}");
    assert!(texts.contains(&attribution), "{texts:?}");
    // Every context layer off: nothing painted, the bare relief drawn.
    let off = context_off(&state);
    assert!(painted_texts(&fx, &off).is_empty());
    let bare = render(&off);
    assert!(bare != on);
    // A scene without context: nothing, even with the layers on.
    let mut scene = fx.scene.clone();
    scene.context = None;
    let plain = Fixture::with_scene(fx.store.clone(), scene);
    assert!(painted_texts(&plain, &state).is_empty());
    assert!(plain.render(&state, &cam, size, none).rgba == bare);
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
    let x_cut = g.node_world_km([0, j as usize, 0]);
    let col = cam.project(size, x_cut.to_array()).0[0];
    let (with, without) =
        (fx.render(&state, &cam, size, none), fx.render(&context_off(&state), &cam, size, none));
    let mut differ = 0;
    for y in 0..size[1] as i64 {
        for x in 0..size[0] as i64 {
            let beyond = x as f64 > col + 2.0;
            if with.rgb(x, y) != without.rgb(x, y) {
                assert!(!beyond, "a context pixel at ({x}, {y}) beyond the cut (column {col})");
                differ += 1;
            }
        }
    }
    assert!(differ > 100, "context drawn west of the cut ({differ} px)");
    let names = painted_texts(&fx, &state);
    assert!(!names.iter().any(|n| n == "Wānaka"), "{names:?}");
    assert!(names.iter().any(|n| n == "Glenorchy"), "{names:?}");
    // The top cut down: nothing is draped or named.
    cut_at(&fx.scene, &mut state, 2, 0, 2);
    let all: Vec<String> = context(&fx).places.iter().map(|p| p.name.clone()).collect();
    assert!(painted_among(&fx, &state, size, &all).is_empty());
    let off = fx.render(&context_off(&state), &cam, size, none).rgba;
    assert!(fx.render(&state, &cam, size, none).rgba == off);
}

/// Places behind the hill (by marching from each place towards a low oblique orthographic
/// camera over the relief model) are not labelled; from straight above they are.
#[test]
fn hidden_places_lose_their_labels() {
    let fx = fixture(true);
    let size = [480u32, 360];
    let g = fx.scene.grid;
    let c = g.node_world_km([g.shape[0] / 2, g.shape[1] / 2, 0]);
    let mut state = context_state(&fx);
    state.layers.basins = false;
    let mut cam = ortho_camera(DVec3::new(c.x, c.y, 0.5), 0.0, 3.0, 0.03, size);
    cam.vertical_exaggeration = 3.0;
    state.camera = cam.clone();
    let topo = fx.scene.topography.clone().unwrap();
    let ve = cam.exaggeration();
    let (_, _, f) = cam.basis();
    let (lo, hi) = (g.node_world_km([0, 0, 0]), g.node_world_km(g.shape.map(|n| n - 1)));
    // The relief's height above the ray towards the eye (exaggerated km), at its highest.
    let clearance = |x: f64, y: f64| {
        let q = topo.displace_km(DVec3::new(x, y, 0.0));
        let p = DVec3::new(q.x, q.y, q.z * ve);
        let mut worst = f64::MIN;
        for s in 5..2000 {
            let r = p - f * (0.01 * f64::from(s));
            if r.x < lo.x.min(hi.x)
                || r.x > lo.x.max(hi.x)
                || r.y < lo.y.min(hi.y)
                || r.y > lo.y.max(hi.y)
            {
                break;
            }
            worst = worst.max(topo.displace_km(DVec3::new(r.x, r.y, 0.0)).z * ve - r.z);
        }
        worst
    };
    let ctx = context(&fx);
    let names: Vec<String> = ctx.places.iter().map(|p| p.name.clone()).collect();
    let shown = painted_among(&fx, &state, size, &names);
    let mut top = state.clone();
    top.camera = map_camera(&fx.scene, 0.025, size);
    let from_above = painted_among(&fx, &top, size, &names);
    let (mut hidden, mut visible) = (0, 0);
    for p in &ctx.places {
        let h = clearance(p.xy_km[0], p.xy_km[1]);
        if h > 0.05 {
            hidden += 1;
            assert!(
                !shown.contains(&p.name),
                "{} is behind the hill ({h} km) but labelled",
                p.name
            );
            assert!(from_above.contains(&p.name), "{} is not labelled from above", p.name);
        } else if h < 0.0 {
            visible += 1;
        }
    }
    assert!(hidden > 0 && visible > 0, "{hidden} hidden, {visible} visible places");
}

fn save_sample(name: &str, img: &Image) {
    img.save(&sample_path(name));
}

/// The texts the overlays paint for a state on a 400 × 400 view.
fn painted_texts(fx: &Fixture, state: &ViewState) -> Vec<String> {
    painted_texts_at(fx, state, [400, 400])
}

/// The texts the overlays paint for a state on a view of `size` (galleys of the painted
/// text shapes).
fn painted_texts_at(fx: &Fixture, state: &ViewState, size: [u32; 2]) -> Vec<String> {
    let scene = &fx.scene;
    let ctx = egui::Context::default();
    // The context only: no colour bar, compass, time or slice labels.
    let mut state = state.clone();
    let l = &mut state.layers;
    (l.colour_bar, l.compass, l.time_label, l.labels) = (false, false, false, false);
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        let painter = ui.ctx().layer_painter(egui::LayerId::background());
        let rect =
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size[0] as f32, size[1] as f32));
        svs::render::overlay::paint(&painter, rect, scene, &state, false);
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
