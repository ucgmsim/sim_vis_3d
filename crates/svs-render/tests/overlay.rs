//! Overlays paint deterministically in an egui pass (shapes only; rasterising them is the
//! engine's screenshot worker's, with egui-wgpu).

mod common;

#[test]
fn overlays_paint_shapes_deterministically() {
    let store = svs_store::SyntheticStore::analytic();
    let scene = common::scene_info(&store);
    let state = svs_session::ViewState::with_sections(&scene);
    let status = svs_session::Status::default();
    let flags = svs_render::overlay::OverlayFlags {
        colour_bar: true,
        compass: true,
        time: true,
        labels: true,
    };
    let run = || {
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let ctx = ui.ctx();
            let painter = ctx.layer_painter(egui::LayerId::background());
            let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
            let luts = &svs_store::SceneStore::meta(&store).luts;
            svs_render::overlay::paint(&painter, rect, &scene, luts, &state, &status, flags);
        });
        {
            out.textures_delta.clear();
            ctx.tessellate(out.shapes, 1.0)
        }
        .iter()
        .map(|p| match &p.primitive {
            egui::epaint::Primitive::Mesh(m) => m.vertices.len(),
            _ => 0,
        })
        .sum::<usize>()
    };
    let a = run();
    assert!(a > 256 * 4, "colour bar alone is 256 rects; got {a} vertices");
    assert_eq!(a, run());
    assert_eq!(
        svs_render::overlay::slice_label(&scene, 2, &svs_session::Orientation::EastWest { i: 10 }),
        "E–W section 2, grid north 8.0 km"
    );
}

/// R6 (end-to-end review): compass labels sit beyond their arrowheads and inside the
/// image, whichever way the camera looks.
#[test]
fn compass_labels_clear_the_arrowheads_and_stay_inside() {
    let store = svs_store::SyntheticStore::analytic();
    let scene = common::scene_info(&store);
    let mut cam = svs_session::ViewState::initial(&scene).camera;
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 1000.0));
    let label = egui::vec2(40.0, 16.0);
    for pitch in [0.0, 28.0, 60.0, 90.0] {
        for yaw in (0..360).step_by(15) {
            cam.yaw_deg = f64::from(yaw);
            cam.pitch_deg = pitch;
            for a in svs_render::overlay::compass_layout(rect, &scene, &cam, label) {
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

/// R6: the colour bar says which range each visible thing uses, and a Vs bar appears when
/// Vs is shown.
#[test]
fn colour_bars_name_their_ranges_and_add_vs() {
    use svs_render::overlay::colour_bars;
    use svs_session::{SliceLayer, ViewState};
    let store = svs_store::SyntheticStore::analytic();
    let scene = common::scene_info(&store);
    let mut s = ViewState::initial(&scene);
    let own = scene.display.surface_vmax.values().next().copied();
    let bars = colour_bars(&scene, &s);
    assert_eq!(bars.len(), 1);
    if own.is_some_and(|v| Some(v) != scene.display.vmax.values().next().copied()) {
        let b = &bars[0];
        assert_eq!(b.left.as_ref().map(|l| l.1), Some("surface"), "{b:?}");
        assert_eq!(b.right.1, Some("volume"));
    }
    s.display.surface_own_range = false;
    let b = &colour_bars(&scene, &s)[0];
    assert!(b.left.is_none() && b.right.1.is_none(), "{b:?}");
    // A cut-down top face is no longer the surface: one range.
    s.display.surface_own_range = true;
    s.block.cuts[2][0] = 3;
    assert!(colour_bars(&scene, &s)[0].left.is_none());
    s.block.cuts[2][0] = 0;
    // Vs on the faces, or under the wave on a slice: a second, Vs bar.
    s.display.face_layer = SliceLayer::Vs;
    let bars = colour_bars(&scene, &s);
    assert_eq!(bars.len(), 2, "{bars:?}");
    assert_eq!(bars[1].lut, svs_session::LutName::Vs);
    assert!(bars[1].right.0.len() >= 2 && bars[1].title.starts_with("Vs"));
    assert!(bars[0].left.is_none(), "the top face shows Vs, not the surface");
    s.display.face_layer = SliceLayer::Wave;
    let mut sl = ViewState::with_sections(&scene).slices[0].clone();
    sl.layer = SliceLayer::WaveOverVs { wave_opacity: 0.5 };
    s.slices = vec![sl];
    assert_eq!(colour_bars(&scene, &s).len(), 2);
}

/// R6: an envelope store (`time_aggregate = "max"`) is labelled with its window.
#[test]
fn envelope_stores_are_labelled() {
    use svs_render::overlay::OverlayExtras;
    let store = svs_store::SyntheticStore::analytic();
    let scene = common::scene_info(&store);
    assert_eq!(OverlayExtras::of(&scene, "none").envelope_badge(), None);
    let e = OverlayExtras::of(&scene, "max");
    assert_eq!(e.envelope_badge().as_deref(), Some("envelope (max over 0.10 s)"));
}
