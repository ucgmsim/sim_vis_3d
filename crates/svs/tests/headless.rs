//! The GUI without a window: synthetic pointer and key events are fed into
//! `Gui::ui` inside a bare `egui::Context`, against an engine on the headless GPU over the
//! fixture stores; the assertions are on the state the engine holds.

mod common;

use egui::{Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use glam::DVec3;
use std::sync::Arc;
use std::time::Instant;
use svs::camera::Camera;
use svs::engine::Engine;
use svs::gui::Gui;
use svs::gui::interact::{self, Target};
use svs::plan::{Face, Owner};
use svs::state::{CutSide, ViewState};
use svs_store::Hdf5Store;
use svs_store::{Axis, SceneInfo};

const SCREEN: Vec2 = Vec2::new(1280.0, 860.0);

struct Harness {
    ctx: egui::Context,
    gui: Gui,
    t: f64,
    pointer: Pos2,
    mods: Modifiers,
}

impl Harness {
    fn new() -> Self {
        Self::with_store(common::single_store())
    }

    fn with_store(store: Arc<Hdf5Store>) -> Self {
        let engine = Engine::start(store, Some(common::gpu()));
        let state = ViewState::initial(engine.scene());
        let gui = Gui::new(engine, state, "synthetic".into());
        let mut h = Harness {
            ctx: egui::Context::default(),
            gui,
            t: 0.0,
            pointer: Pos2::new(5.0, 5.0),
            mods: Modifiers::NONE,
        };
        h.frame(vec![]);
        h.frame(vec![]);
        h
    }

    fn frame(&mut self, mut events: Vec<Event>) {
        events.insert(0, Event::ModifiersChanged(self.mods));
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.t),
            events,
            ..Default::default()
        };
        let gui = &mut self.gui;
        let mut out = self.ctx.run_ui(raw, |ui| gui.ui(ui));
        out.textures_delta.clear();
        self.t += 1.0 / 60.0;
    }

    fn state(&self) -> ViewState {
        self.gui.state().clone()
    }

    /// Edits the state from outside the GUI (as a test or a loaded view would).
    fn edit(&mut self, f: impl FnOnce(&SceneInfo, &mut ViewState)) {
        self.gui.update(|sc, s, _| f(sc, s));
    }

    fn set_camera(&mut self, c: Camera) {
        self.edit(|_, s| s.camera = c);
    }

    fn move_to(&mut self, p: Pos2) {
        self.pointer = p;
        self.frame(vec![Event::PointerMoved(p)]);
    }

    fn button(&mut self, button: PointerButton, pressed: bool) {
        let ev = Event::PointerButton { pos: self.pointer, button, pressed, modifiers: self.mods };
        self.frame(vec![ev]);
    }

    /// Hover `a`, press, move to `b` in `steps` frames, release.
    fn drag(&mut self, button: PointerButton, a: Pos2, b: Pos2, steps: usize) {
        self.move_to(a);
        self.button(button, true);
        for s in 1..=steps {
            self.move_to(a + (b - a) * (s as f32 / steps as f32));
        }
        self.button(button, false);
        self.frame(vec![]);
    }

    fn click(&mut self, p: Pos2) {
        self.move_to(p);
        self.button(PointerButton::Primary, true);
        self.button(PointerButton::Primary, false);
    }

    fn key(&mut self, key: Key) {
        let ev = |pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: self.mods,
        };
        self.frame(vec![ev(true), ev(false)]);
        self.frame(vec![]);
    }

    fn wheel(&mut self, p: Pos2, dy: f32) {
        self.move_to(p);
        let ev = Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: Vec2::new(0.0, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: self.mods,
        };
        self.frame(vec![ev]);
        self.frame(vec![]);
    }

    fn time_frame(&self) -> u32 {
        self.state().frame(self.gui.engine().scene())
    }

    fn screen(&self, p: DVec3) -> Pos2 {
        self.gui.screen_of(&self.state().camera, p)
    }
}

/// A camera at `distance` looking at the domain centre from direction `to_eye`.
fn look_from(h: &Harness, to_eye: DVec3, distance: f64) -> Camera {
    let g = &h.gui.engine().scene().grid;
    let a = g.node_world_km([0, 0, 0]);
    let b = g.node_world_km(g.shape.map(|n| n - 1));
    let c = (a + b) / 2.0;
    let d = to_eye.normalize();
    Camera {
        target_km: c.to_array(),
        yaw_deg: d.x.atan2(d.y).to_degrees().rem_euclid(360.0),
        pitch_deg: d.z.asin().to_degrees(),
        distance_km: distance,
        ..h.state().camera
    }
}

fn others(n: DVec3) -> (DVec3, DVec3) {
    if n.z != 0.0 {
        (DVec3::X, DVec3::Y)
    } else if n.x != 0.0 {
        (DVec3::Y, DVec3::Z)
    } else {
        (DVec3::X, DVec3::Z)
    }
}

fn full_cuts(h: &Harness) -> [[u32; 2]; 3] {
    h.gui.engine().scene().grid.shape.map(|n| [0, n as u32 - 1])
}

fn h_km(h: &Harness, face: Face) -> f64 {
    h.gui.engine().scene().grid.h_m[face.axis().index()] / 1000.0
}
/// The centre of `face` as drawn (displaced by any relief).
fn face_centre(h: &Harness, face: Face) -> DVec3 {
    let scene = h.gui.engine().scene();
    let planes = svs::plan::planes(scene, &h.state());
    let p = planes.iter().find(|p| p.owner == Owner::Face(face));
    let c = p.unwrap_or_else(|| panic!("{face:?} not visible")).outline.iter().sum::<DVec3>() / 4.0;
    scene.topography.as_ref().map_or(c, |t| t.displace_km(c))
}

/// Drags `face` inwards by `d` km; returns (position before, position after, expected).
fn drag_face(h: &mut Harness, face: Face, d: f64) -> (f64, f64, f64) {
    let n = face.outward_normal();
    let c = face_centre(h, face);
    let scene = h.gui.engine().scene();
    let before = interact::face_position_km(scene, &h.state(), face);
    let want = svs::state::user_position_of(face.axis(), interact::flat_point(scene, c - n * d));
    let (a, b) = (h.screen(c), h.screen(c - n * d));
    assert!((b - a).length() > 12.0, "{face:?}: drag only {} pt", (b - a).length());
    h.drag(PointerButton::Primary, a, b, 5);
    let after = interact::face_position_km(h.gui.engine().scene(), &h.state(), face);
    (before, after, want)
}

/// Dragging a face, at VE 1 and 2 (exaggeration scales the screen, not the cut) and on
/// the multi-grid fixture's hill (the faces drawn displaced by the relief), moves its
/// (index-space) cut alone, inwards by the dragged distance; hovering it first highlights
/// it (on the hill along the displaced edges) and reads its position out. Camera, slices
/// and time are untouched. On the hill, hovering its flank hits the top face there.
#[test]
fn dragging_a_face_moves_only_its_cut_by_the_dragged_distance() {
    for hill in [false, true] {
        let mut h =
            if hill { Harness::with_store(common::multigrid_store()) } else { Harness::new() };
        // The fixture's town sits at the top face's centre; its label would take the hover.
        h.edit(|_, s| s.layers.towns = false);
        let topo = h.gui.engine().scene().topography.clone();
        let rows: Vec<(f64, Face)> = if hill {
            Face::ALL.into_iter().filter(|f| *f != Face::Bottom).map(|f| (1.0, f)).collect()
        } else {
            [1.0, 2.0].into_iter().flat_map(|ve| Face::ALL.map(|f| (ve, f))).collect()
        };
        for (ve, face) in rows {
            let n = face.outward_normal();
            let (a, b) = others(n);
            let lift = if hill { DVec3::Z * 0.3 } else { DVec3::ZERO };
            let cam = look_from(&h, n + a * 0.6 + b * 0.45 + lift, 30.0);
            h.edit(|_, s| {
                s.reset_cuts();
                s.camera = Camera { vertical_exaggeration: ve, ..cam };
            });
            h.frame(vec![]);
            h.move_to(h.screen(face_centre(&h, face)));
            let what = format!("hill {hill} {face:?} VE {ve}");
            assert_eq!(h.gui.hover().map(|x| x.target), Some(Target::Face(face)), "{what}");
            assert!(h.gui.readout().is_some_and(|r| r.contains(face.label())), "{what}");
            if let Some(topo) = &topo {
                // The highlight follows the displaced edges, not the flat rectangle.
                let flat = h.gui.hover().unwrap().outline;
                let shown = h.gui.highlight_outline_km(&h.state()).expect("outline");
                let seg = interact::OUTLINE_SEGMENTS;
                assert_eq!(shown.len(), 4 * seg);
                let mut off_flat = 0.0f64;
                for (n, p) in shown.iter().enumerate() {
                    let (a, b) = (flat[n / seg], flat[(n / seg + 1) % 4]);
                    let q = a + (b - a) * ((n % seg) as f64 / seg as f64);
                    assert!((topo.displace_km(q) - *p).length() < 1e-9, "{what}: outline {n}");
                    off_flat = off_flat.max((p.z - q.z).abs());
                }
                assert!(off_flat > 0.05, "{what}: outline only {off_flat} km off the flat one");
            }
            let s0 = h.state();
            let d = 1.0;
            let (before, after, want) = drag_face(&mut h, face, d);
            let half = h_km(&h, face) / 2.0 + 1e-9;
            let what = format!("{what}: {before} → {after}, want {want}");
            assert!((after - want).abs() <= half, "{what}");
            // Inwards: depth grows for the top, shrinks for the bottom; north/east shrink at
            // the high faces and grow at the low ones.
            // (On the hill by the flat distance between the displaced points.)
            let sign = if face.is_hi() { -1.0 } else { 1.0 };
            let moved = (after - before) * sign;
            assert!(if hill { moved > 0.5 } else { (moved - d).abs() <= half }, "{what}");
            // Exactly one cut changed: the dragged face's.
            let (axis, side) = face.cut();
            let s = h.state();
            let cuts = s.cut_indices(h.gui.engine().scene());
            for (ax, (got, full)) in cuts.iter().zip(full_cuts(&h)).enumerate() {
                for (sd, (g, f)) in got.iter().zip(full).enumerate() {
                    let ours = ax == axis.index() && sd == usize::from(side == CutSide::Hi);
                    assert_eq!(*g != f, ours, "{what}: cuts {cuts:?}");
                }
            }
            assert_eq!((&s.camera, &s.slices, s.time_s), (&s0.camera, &s0.slices, s0.time_s));
        }
        if let Some(topo) = &topo {
            let cam = look_from(&h, DVec3::new(0.3, 0.5, 1.0), 30.0);
            h.edit(|_, s| {
                s.reset_cuts();
                s.camera = cam;
            });
            h.frame(vec![]);
            let p = topo.displace_km(h.gui.engine().scene().grid.node_world_km([14, 20, 0]));
            h.move_to(h.screen(p));
            let hit = h.gui.hover().expect("hover on the hill");
            assert_eq!(hit.target, Target::Face(Face::Top));
            assert!((hit.point_km - p).length() < 0.2, "{} vs {p}", hit.point_km);
        }
    }
}

#[test]
fn orbit_pan_and_zoom_move_the_camera() {
    let mut h = Harness::new();
    h.set_camera(look_from(&h, DVec3::new(-0.6, -0.8, 0.6), 60.0));
    h.frame(vec![]);
    let r = h.gui.view_rect();
    let bg = r.min + Vec2::new(30.0, 30.0);
    assert!(
        h.gui.hover().is_none() || {
            h.move_to(bg);
            h.gui.hover().is_none()
        },
        "background expected"
    );

    // Left-drag on the background orbits: right decreases yaw, down raises pitch.
    let c0 = h.state().camera;
    h.drag(PointerButton::Primary, bg, bg + Vec2::new(40.0, 20.0), 4);
    let c1 = h.state().camera;
    let dyaw = (c1.yaw_deg - c0.yaw_deg + 540.0).rem_euclid(360.0) - 180.0;
    assert!(
        (dyaw + 40.0 * interact::ORBIT_DEG_PER_POINT).abs() < 1e-6,
        "yaw {} → {}",
        c0.yaw_deg,
        c1.yaw_deg
    );
    assert!((c1.pitch_deg - c0.pitch_deg - 20.0 * interact::ORBIT_DEG_PER_POINT).abs() < 1e-6);
    assert_eq!(c1.target_km, c0.target_km);

    // Right-drag pans: the target point follows the pointer.
    let t = DVec3::from_array(c1.target_km);
    let p0 = h.screen(t);
    h.drag(PointerButton::Secondary, bg, bg + Vec2::new(-35.0, 25.0), 4);
    let p1 = h.screen(t);
    assert!(((p1 - p0) - Vec2::new(-35.0, 25.0)).length() < 0.5, "{p0:?} → {p1:?}");
    // Middle-drag pans too.
    let c2 = h.state().camera;
    h.drag(PointerButton::Middle, bg, bg + Vec2::new(10.0, 0.0), 2);
    assert_ne!(h.state().camera.target_km, c2.target_km);

    // Wheel zooms towards the pointer: closer, and the point under it stays put.
    let at = r.center() + Vec2::new(120.0, -60.0);
    let px = (at - r.min) * h.ctx.pixels_per_point();
    // The point under the pointer in the target's view-depth plane.
    let under = |h: &Harness, c3: &Camera| {
        let ray =
            c3.ray_through_pixel(h.gui.view_px(), [f64::from(px.x) - 0.5, f64::from(px.y) - 0.5]);
        let (_, _, f) = c3.basis();
        let te = interact::exaggerate(c3, DVec3::from_array(c3.target_km));
        let (o, d) = (interact::exaggerate(c3, ray.origin_km), interact::exaggerate(c3, ray.dir));
        interact::unexaggerate(c3, o + d * ((te - o).dot(f) / d.dot(f)))
    };
    let c3 = h.state().camera;
    let p = under(&h, &c3);
    h.wheel(at, 100.0);
    let c4 = h.state().camera;
    assert!(c4.distance_km < c3.distance_km * 0.9, "{} → {}", c3.distance_km, c4.distance_km);
    let q = h.screen(p);
    assert!((q - at).length() < 0.5, "{at:?} → {q:?}");

    // Orthographic: the wheel shrinks the view height and keeps the point under the pointer.
    let height = |c: &Camera| match c.projection {
        svs::camera::Projection::Orthographic { height_km } => height_km,
        _ => f64::NAN,
    };
    h.set_camera(Camera {
        projection: svs::camera::Projection::Orthographic { height_km: 20.0 },
        vertical_exaggeration: 2.0,
        ..c4
    });
    h.frame(vec![]);
    let c5 = h.state().camera;
    let p = under(&h, &c5);
    h.wheel(at, 100.0);
    let c6 = h.state().camera;
    assert!(height(&c6) < height(&c5) * 0.9, "{} → {}", height(&c5), height(&c6));
    let q = h.screen(p);
    assert!((q - at).length() < 0.5, "orthographic: {at:?} → {q:?}");
}

#[test]
fn keyboard_shortcuts_and_scrubbing_drive_the_session() {
    let mut h = Harness::new();
    let nt = h.gui.engine().scene().nt() as u32;
    h.key(Key::ArrowRight);
    assert_eq!(h.time_frame(), 1);
    h.mods = Modifiers::SHIFT;
    h.key(Key::ArrowRight);
    h.mods = Modifiers::NONE;
    assert_eq!(h.time_frame(), 11);
    h.key(Key::ArrowLeft);
    assert_eq!(h.time_frame(), 10);
    h.key(Key::End);
    assert_eq!(h.time_frame(), nt - 1);
    h.key(Key::Home);
    assert_eq!(h.time_frame(), 0);
    h.key(Key::Space);
    assert!(h.gui.playback().playing);
    h.key(Key::Space);
    assert!(!h.gui.playback().playing);

    // Map view: map north up (yaw = 180° − azimuth), straight down.
    h.key(Key::M);
    let c = h.state().camera;
    let az = h.gui.engine().scene().georef.azimuth_deg;
    assert!((c.yaw_deg - (180.0 - az)).abs() < 1e-9 && (c.pitch_deg - 90.0).abs() < 1e-9, "{c:?}");
    let (_, up, _) = c.basis();
    let (sa, ca) = h.gui.engine().scene().georef.sin_cos_az();
    assert!((up - DVec3::new(-sa, ca, 0.0)).length() < 1e-9, "screen up {up} is not map north");
    // Orthographic, and the compass reads north up, east right.
    assert!(matches!(c.projection, svs::camera::Projection::Orthographic { .. }), "{c:?}");
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
    let [n, e] = svs::render::overlay::compass_layout(
        rect,
        h.gui.engine().scene(),
        &c,
        egui::vec2(40.0, 14.0),
    );
    assert!(n.vec.y < -30.0 && n.vec.x.abs() < 1e-3, "compass N {:?}", n.vec);
    assert!(e.vec.x > 30.0 && e.vec.y.abs() < 1e-3, "compass E {:?}", e.vec);
    for (k, yaw, pitch) in
        [(Key::Num1, 180.0, 0.0), (Key::Num2, 270.0, 0.0), (Key::Num3, 180.0, 90.0)]
    {
        h.key(k);
        let c = h.state().camera;
        assert!(
            (c.yaw_deg - yaw).abs() < 1e-9 && (c.pitch_deg - pitch).abs() < 1e-9,
            "{k:?}: {c:?}"
        );
    }
    // f frames all (from the current direction); r resets cuts.
    h.edit(|_, s| s.camera.distance_km = 500.0);
    h.key(Key::F);
    assert!(h.state().camera.distance_km < 500.0);
    h.edit(|sc, s| {
        s.set_cut_index(sc, Axis::Z, CutSide::Lo, 5);
    });
    h.key(Key::R);
    assert_eq!(h.state().cuts, svs::state::Cuts::default());

    // Clicking and dragging on the moment-rate plot scrubs.
    let ts = h.gui.engine().scene().frame_times_s.clone();
    let want = 37usize;
    let p = h.gui.plot_pos_of_time(ts[want]).expect("plot drawn");
    h.click(p);
    h.frame(vec![]);
    assert!((h.time_frame() as i64 - want as i64).abs() <= 1, "frame {}", h.time_frame());
    let q = h.gui.plot_pos_of_time(ts[12]).unwrap();
    h.drag(PointerButton::Primary, p, q, 3);
    assert!((h.time_frame() as i64 - 12).abs() <= 1, "frame {}", h.time_frame());
}

#[test]
fn slices_double_click_and_delete() {
    let mut h = Harness::new();
    h.set_camera(look_from(&h, DVec3::new(0.6, 0.5, 1.0), 30.0));
    h.frame(vec![]);
    // Double-click on a cut face resets that cut.
    h.edit(|sc, s| {
        s.set_cut_index(sc, Axis::Z, CutSide::Lo, 6);
    });
    h.frame(vec![]);
    let c = face_centre(&h, Face::Top);
    let p = h.screen(c);
    h.click(p);
    h.click(p);
    h.frame(vec![]);
    let s = h.state();
    assert_eq!(s.cuts.depth_km[0], None, "top cut not reset: {:?} ({:?})", s.cuts, h.gui.message());

    // Shift+click on a face adds a free slice there; dragging it moves it; Delete removes it.
    h.edit(|sc, s| {
        s.set_cut_index(sc, Axis::X, CutSide::Hi, 25);
    });
    h.set_camera(look_from(&h, DVec3::new(0.5, 1.0, 0.6), 30.0));
    h.frame(vec![]);
    let c = face_centre(&h, Face::IHi);
    h.mods = Modifiers::SHIFT;
    h.click(h.screen(c));
    h.mods = Modifiers::NONE;
    h.frame(vec![]);
    let s = h.state();
    assert_eq!(s.slices.len(), 1);
    assert_eq!(
        s.slices[0].axis_index(h.gui.engine().scene()),
        Some((Axis::X, 25)),
        "{:?}",
        s.slices[0]
    );
    assert_eq!(h.gui.selection(), Some(0));
    // The slice lies on the face: it wins the hover, and dragging it outwards moves it north.
    h.move_to(h.screen(c));
    assert_eq!(h.gui.hover().map(|x| x.target), Some(Target::Slice(0)));
    let to = c + DVec3::Y * 1.0;
    h.drag(PointerButton::Primary, h.screen(c), h.screen(to), 4);
    let (_, index) = h.state().slices[0].axis_index(h.gui.engine().scene()).unwrap();
    let pos = h.gui.engine().scene().grid.user_position_km(Axis::X, index as usize);
    assert!((pos - to.y).abs() <= 0.1 + 1e-9, "slice at {pos} km, want {}", to.y);
    h.key(Key::Delete);
    assert!(h.state().slices.is_empty());
}

#[test]
fn gui_follows_state_edits_from_outside() {
    let mut h = Harness::new();
    h.set_camera(look_from(&h, DVec3::new(0.6, 1.0, 0.5), 30.0));
    h.frame(vec![]);
    // The north face moves from outside the GUI; its hover read-out and next drag start there.
    h.edit(|sc, s| {
        s.set_cut(sc, Axis::X, CutSide::Hi, 11.0);
    });
    h.frame(vec![]);
    let at = interact::face_position_km(h.gui.engine().scene(), &h.state(), Face::IHi);
    assert!((at - 11.0).abs() < 0.11);
    let c = face_centre(&h, Face::IHi);
    h.move_to(h.screen(c));
    assert!(
        h.gui.readout().is_some_and(|r| r.contains(&format!("{at:.2} km"))),
        "{:?}",
        h.gui.readout()
    );
    let (before, after, want) = drag_face(&mut h, Face::IHi, 1.5);
    assert!((before - at).abs() < 1e-9);
    assert!(
        (after - want).abs() <= 0.1 + 1e-9 && (after - (at - 1.5)).abs() <= 0.1 + 1e-9,
        "{after}"
    );
    // The GUI knows its 3D view's pixel size (shown in the side panel).
    let [w, hgt] = h.gui.view_px();
    assert!(w > 100 && hgt > 100, "{w}x{hgt}");
}

/// Before the first frame is presented the 3D view shows a loading state (the
/// store's name and a spinner), not a blank rectangle.
#[test]
fn view_shows_a_loading_state_before_the_first_frame() {
    let store = common::single_store();
    // No device: nothing is ever presented.
    let engine = Engine::start(store, None);
    let state = ViewState::initial(engine.scene());
    let mut gui = Gui::new(engine, state, "synthetic".into());
    let ctx = egui::Context::default();
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| gui.ui(ui));
    out.textures_delta.clear();
    let texts: Vec<String> = out
        .shapes
        .iter()
        .filter_map(|c| match &c.shape {
            egui::Shape::Text(t) => Some(t.galley.text().to_owned()),
            _ => None,
        })
        .collect();
    assert!(texts.iter().any(|t| t.starts_with("Loading synthetic")), "{texts:?}");
    assert_eq!(gui.engine().stats().frame.presented, 0);
}

/// "Copy view state" then `svs render`'s path (`spec::load`, a fresh engine from that
/// state, a screenshot at the 3D view's size) reproduces the GUI's frame exactly.
#[test]
fn copied_view_state_renders_the_guis_frame() {
    let mut h = Harness::new();
    h.set_camera(look_from(&h, DVec3::new(0.6, 0.8, 0.5), 25.0));
    h.edit(|sc, s| {
        s.set_frame(sc, 23);
        s.set_cut(sc, Axis::X, CutSide::Hi, 6.0);
        s.add_slice(sc, Axis::Y, 3.1);
        s.slices[0].layer = svs::state::SliceLayer::Vs;
    });
    let t0 = Instant::now();
    loop {
        h.frame(vec![]);
        if h.gui.engine().stats().ready {
            break;
        }
        assert!(t0.elapsed().as_secs() < 20, "GUI frame not ready");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let (gui_px, size) = h.gui.engine().read_frame_rgba().expect("GUI frame");
    assert_eq!(size, h.gui.view_px());
    let json: serde_json::Value =
        serde_json::from_str(&svs::gui::panels::view_state_json(&h.state())).unwrap();

    let store = common::single_store();
    let scene = (**store.scene()).clone();
    let (state, notes) = svs::state::load(&scene, json).expect("loads");
    assert!(notes.is_empty(), "the copied state is canonical: {notes:?}");
    assert_eq!(state, h.state());
    let gpu = Some(common::gpu());
    let mut e = Engine::start(store, gpu);
    // The scene only: the overlays are the same `overlay::paint_with` in both, painted by
    // egui over the frame in the window and over the screenshot by `svs render`.
    let timeout = std::time::Duration::from_secs(30);
    let px = e.screenshot_rgba(&state, size[0], size[1], false, timeout).unwrap();
    e.shutdown();
    let differ = px.iter().zip(&gui_px).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} bytes differ at {size:?}");
}
