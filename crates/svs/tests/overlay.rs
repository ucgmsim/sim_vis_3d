//! Overlays as egui paints them (shapes only; rasterising them is the engine's screenshot
//! worker's): compass legibility, and the painted colour-bar texts and badges.

mod common;

/// Compass labels sit beyond their arrowheads and inside the
/// image, whichever way the camera looks.
#[test]
fn compass_labels_clear_the_arrowheads_and_stay_inside() {
    let store = common::single_store();
    let scene = (**store.scene()).clone();
    let mut cam = svs::state::ViewState::initial(&scene).camera;
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
    let label = egui::vec2(40.0, 16.0);
    for pitch in [0.0, 28.0, 60.0, 90.0] {
        for yaw in (0..360).step_by(15) {
            cam.yaw_deg = f64::from(yaw);
            cam.pitch_deg = pitch;
            for a in svs::render::overlay::compass_layout(rect, &scene, &cam, label) {
                if !a.visible {
                    continue;
                }
                let r = egui::Rect::from_center_size(a.label_centre, label);
                assert!(rect.shrink(4.0).contains_rect(r), "yaw {yaw} pitch {pitch}: {r:?}");
                let tip = a.from + a.vec;
                // The arrowhead (the last 30 % of the arrow) is clear of the label.
                for k in 0..=10 {
                    let p = a.from + a.vec * (0.7 + 0.03 * k as f32);
                    assert!(!r.expand(2.0).contains(p), "yaw {yaw} pitch {pitch}: {p:?} in {r:?}");
                }
                assert!(r.distance_to_pos(tip) >= 3.0, "yaw {yaw} pitch {pitch}");
            }
        }
    }
}

/// The texts `paint` puts on a 1600 × 1000 view of `state` with only the colour bar and the
/// time label on (each once: egui paints a shadow under each text).
fn bar_texts(scene: &svs_store::SceneInfo, state: &svs::state::ViewState) -> Vec<String> {
    let mut state = state.clone();
    let l = &mut state.layers;
    (l.colour_bar, l.compass, l.time_label, l.labels) = (true, false, true, false);
    (l.towns, l.stations, l.lakes, l.coast, l.basins, l.rivers, l.roads) =
        (false, false, false, false, false, false, false);
    let ctx = egui::Context::default();
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        let painter = ui.ctx().layer_painter(egui::LayerId::background());
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
        svs::render::overlay::paint(&painter, rect, scene, &state, false);
    });
    out.textures_delta.clear();
    let mut texts: Vec<String> = (out.shapes.iter())
        .filter_map(|s| match &s.shape {
            egui::Shape::Text(t) => Some(t.galley.text().to_owned()),
            _ => None,
        })
        .collect();
    texts.dedup();
    texts
}

/// Tick labels: the texts that parse as numbers.
fn ticks(texts: &[String]) -> Vec<f64> {
    texts.iter().filter_map(|t| t.parse().ok()).collect()
}

/// The colour bars as painted: the title; the surface and volume ranges named only when the
/// surface has its own range and is shown; each decade of a log scale (five ticks on a
/// linear one) from vmin to vmax; a Vs bar when Vs is shown; an envelope store's badge.
#[test]
fn colour_bars_name_their_ranges_ticks_and_badges() {
    use svs::state::{SliceLayer, ViewState};
    let store = common::single_store();
    let mut scene = (**store.scene()).clone();
    let mut s = ViewState::initial(&scene);
    let has = |t: &[String], w: &str| t.iter().any(|x| x == w);
    let own = scene.display.surface_vmax.values().next() != scene.display.vmax.values().next();
    assert!(own, "the fixture's surface has its own range");
    let t = bar_texts(&scene, &s);
    assert!(has(&t, "Speed (m/s)") && has(&t, "surface") && has(&t, "volume"), "{t:?}");
    assert!(!t.iter().any(|x| x.starts_with("envelope")) && !has(&t, "Vs (m/s)"), "{t:?}");
    s.display.surface_own_range = false;
    let t = bar_texts(&scene, &s);
    assert!(!has(&t, "surface") && !has(&t, "volume"), "{t:?}");
    // A cut-down top face is no longer the surface: one range.
    s.display.surface_own_range = true;
    common::cut_at(&scene, &mut s, 2, 0, 3);
    assert!(!has(&bar_texts(&scene, &s), "surface"));
    common::cut_at(&scene, &mut s, 2, 0, 0);
    // Ticks: log, the decades from vmin = vmax / 100 up to vmax; linear, five from 0.
    s.display.surface_own_range = false;
    (s.display.vmax, s.display.decades) = (Some(0.01), Some(2.0));
    let v = ticks(&bar_texts(&scene, &s));
    assert!(v.len() == 3 && (v[0] - 1e-4).abs() < 1e-9 && (v[2] - 0.01).abs() < 1e-9, "{v:?}");
    s.display.scale = Some(svs::colour::Scale::Linear);
    let v = ticks(&bar_texts(&scene, &s));
    assert!(v.len() == 5 && v[0] == 0.0 && (v[4] - 0.01).abs() < 1e-9, "{v:?}");
    s.display = Default::default();
    // Vs on the faces, or under the wave on a slice: a Vs bar with at least its range ends.
    s.display.face_layer = SliceLayer::Vs;
    let t = bar_texts(&scene, &s);
    assert!(has(&t, "Vs (m/s)") && !has(&t, "surface"), "{t:?}");
    let [lo, hi] = scene.vs_range_m_s.unwrap();
    let v = ticks(&t);
    assert!([lo, hi].iter().all(|e| v.iter().any(|x| (x - e.round()).abs() <= 1.0)), "{v:?}");
    s.display.face_layer = SliceLayer::Wave;
    let mut sl = common::with_sections(&scene).slices[0].clone();
    sl.layer = SliceLayer::WaveOverVs { wave_opacity: 0.5 };
    s.slices = vec![sl];
    assert!(has(&bar_texts(&scene, &s), "Vs (m/s)"));
    // An envelope store (`time_aggregate = "max"`) says so in the time label.
    scene.envelope_window_s = Some(0.1);
    let t = bar_texts(&scene, &s);
    assert!(t.iter().any(|x| x.contains("envelope (max over 0.10 s)")), "{t:?}");
}
