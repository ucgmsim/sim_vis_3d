//! The GUI without a window (WP-R6 item 7): synthetic pointer and key events are fed into
//! `Gui::ui` inside a bare `egui::Context`, against an engine on the headless GPU over the
//! analytic `SyntheticStore`; the assertions are on the session the engine holds.

use egui::{Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use glam::DVec3;
use std::sync::Arc;
use std::time::Instant;
use svs_core::Axis;
use svs_engine::{Engine, EngineOptions};
use svs_gui::interact::{self, Face, Target};
use svs_gui::{Gui, GuiOptions, ViewHost};
use svs_session::{
    CameraPatch, Command, CommandBatch, CutAxis, CutSide, Origin, SessionHandle, SlicePosition,
    ViewState,
};
use svs_store::{SceneStore, SyntheticStore};

const SCREEN: Vec2 = Vec2::new(1280.0, 860.0);

struct TestHost {
    engine: Arc<Engine>,
}

impl ViewHost for TestHost {
    fn view_texture(&mut self, size_px: [u32; 2]) -> Option<egui::TextureId> {
        self.engine.set_viewport(size_px);
        self.engine.tick(Instant::now());
        None
    }
    fn set_view_rect(&mut self, rect_px: Option<[f32; 4]>) {
        self.engine.set_gui_view_rect(rect_px);
    }
}

struct Harness {
    ctx: egui::Context,
    gui: Gui,
    host: TestHost,
    engine: Arc<Engine>,
    t: f64,
    pointer: Pos2,
    mods: Modifiers,
}

impl Harness {
    fn new() -> Self {
        Self::with_store(SyntheticStore::analytic())
    }

    fn with_store(store: SyntheticStore) -> Self {
        let gpu = svs_engine::headless_gpu().expect("headless device");
        if let Ok(want) = std::env::var("SVS_EXPECT_ADAPTER") {
            assert!(
                gpu.info.adapter.contains(&want),
                "adapter {:?} lacks {want:?}",
                gpu.info.adapter
            );
        }
        let store = Arc::new(store);
        let luts = store.meta().luts.clone();
        let opts =
            EngineOptions { auto_tick: None, viewport: [800, 600], ..EngineOptions::default() };
        let engine = Engine::start(store, Some(gpu), opts).expect("engine starts");
        let gui = Gui::new(
            engine.clone(),
            GuiOptions { title: "synthetic".into(), luts, extras: Default::default() },
        );
        let mut h = Harness {
            ctx: egui::Context::default(),
            gui,
            host: TestHost { engine: engine.clone() },
            engine,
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
        let (gui, host) = (&mut self.gui, &mut self.host);
        let mut out = self.ctx.run_ui(raw, |ui| gui.ui(ui, host));
        out.textures_delta.clear();
        self.t += 1.0 / 60.0;
    }

    fn state(&self) -> ViewState {
        self.engine.snapshot().state.clone()
    }

    fn api(&self, commands: Vec<Command>) {
        self.engine
            .submit(
                Origin::Api { client: "test".into() },
                CommandBatch { commands, if_revision: None },
            )
            .expect("api command accepted");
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

    fn screen(&self, p: DVec3) -> Pos2 {
        self.gui.screen_of(&self.state().camera, p)
    }
}

/// A camera at `distance` looking at the domain centre from direction `to_eye`.
fn look_from(h: &Harness, to_eye: DVec3, distance: f64) -> CameraPatch {
    let g = &h.engine.scene().grid;
    let a = g.node_world_km([0, 0, 0]);
    let b = g.node_world_km(g.shape.map(|n| n - 1));
    let c = (a + b) / 2.0;
    let d = to_eye.normalize();
    CameraPatch {
        target_km: Some(c.to_array()),
        yaw_deg: Some(d.x.atan2(d.y).to_degrees().rem_euclid(360.0)),
        pitch_deg: Some(d.z.asin().to_degrees()),
        distance_km: Some(distance),
        ..Default::default()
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

fn h_km(h: &Harness, face: Face) -> f64 {
    h.engine.scene().grid.h_m[face.axis().index()] / 1000.0
}

fn face_centre(h: &Harness, face: Face) -> DVec3 {
    let s = h.state();
    let f = interact::visible_faces(&h.engine.scene().grid, &s.block, &s.camera)
        .into_iter()
        .find(|f| f.face == face)
        .unwrap_or_else(|| panic!("{face:?} not visible"));
    f.corners.iter().copied().sum::<DVec3>() / 4.0
}

/// Drags `face` inwards by `d` km; returns (position before, position after, expected).
fn drag_face(h: &mut Harness, face: Face, d: f64) -> (f64, f64, f64) {
    let n = face.outward_normal();
    let c = face_centre(h, face);
    let before = interact::face_position_km(&h.engine.scene().grid, &h.state().block, face);
    let want = interact::user_position_of(face.axis(), c - n * d);
    let (a, b) = (h.screen(c), h.screen(c - n * d));
    assert!((b - a).length() > 12.0, "{face:?}: drag only {} pt", (b - a).length());
    h.drag(PointerButton::Primary, a, b, 5);
    let after = interact::face_position_km(&h.engine.scene().grid, &h.state().block, face);
    (before, after, want)
}

#[test]
fn dragging_each_face_moves_its_cut_by_the_dragged_distance() {
    let mut h = Harness::new();
    for face in Face::ALL {
        let n = face.outward_normal();
        let (a, b) = others(n);
        h.api(vec![
            Command::ResetCuts,
            Command::SetCamera { camera: look_from(&h, n + a * 0.6 + b * 0.45, 30.0) },
        ]);
        h.frame(vec![]);
        // Hovering the face centre highlights the face and reads its position out.
        let c = face_centre(&h, face);
        h.move_to(h.screen(c));
        assert_eq!(h.gui.hover().map(|x| x.target), Some(Target::Face(face)), "{face:?} hover");
        assert!(h.gui.readout().is_some_and(|r| r.contains(face.name())), "{:?}", h.gui.readout());
        let d = 1.0;
        let (before, after, want) = drag_face(&mut h, face, d);
        let half = h_km(&h, face) / 2.0 + 1e-9;
        assert!((after - want).abs() <= half, "{face:?}: {before} → {after}, want {want}");
        // Inwards: depth grows for the top, shrinks for the bottom; north/east shrink at
        // the high faces and grow at the low ones.
        let sign = if face.is_hi() { -1.0 } else { 1.0 };
        assert!(((after - before) - sign * d).abs() <= half, "{face:?}: moved {}", after - before);
        // Exactly one cut changed: the dragged face's.
        let (axis, side) = face.cut();
        let s = h.state();
        let full = svs_session::BlockState::full(h.engine.scene()).cuts;
        for (ax, (got, full)) in s.block.cuts.iter().zip(full).enumerate() {
            for (sd, (g, f)) in got.iter().zip(full).enumerate() {
                let ours = ax == axis.ijk() && sd == usize::from(side == CutSide::Hi);
                assert_eq!(*g != f, ours, "{face:?}: cuts {:?}", s.block.cuts);
            }
        }
    }
}

#[test]
fn drags_send_one_command_per_frame_through_the_session() {
    let mut h = Harness::new();
    h.api(vec![Command::SetCamera { camera: look_from(&h, DVec3::new(0.6, 1.0, 0.5), 30.0) }]);
    h.frame(vec![]);
    let _ = h.gui.take_sent();
    let face = Face::IHi;
    let c = face_centre(&h, face);
    let (a, b) = (h.screen(c), h.screen(c - face.outward_normal() * 2.0));
    let rev0 = h.engine.snapshot().revision;
    h.drag(PointerButton::Primary, a, b, 8);
    let sent = h.gui.take_sent();
    let cuts = sent.iter().filter(|c| matches!(c, Command::SetCut { .. })).count();
    assert!((1..=8).contains(&cuts), "{cuts} set_cut for 8 move frames: {sent:?}");
    assert!(sent.iter().all(|c| matches!(
        c,
        Command::SetCut {
            axis: CutAxis::EastWest,
            side: CutSide::Hi,
            to: SlicePosition::PositionKm(_)
        }
    )));
    let rev1 = h.engine.snapshot().revision;
    assert!(rev1 - rev0 <= 8, "revisions {rev0} → {rev1}");
    assert!(matches!(h.engine.snapshot().last_origin, Origin::Gui));
}

#[test]
fn orbit_pan_and_zoom_move_the_camera() {
    let mut h = Harness::new();
    h.api(vec![Command::SetCamera { camera: look_from(&h, DVec3::new(-0.6, -0.8, 0.6), 60.0) }]);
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
    let c3 = h.state().camera;
    let at = r.center() + Vec2::new(120.0, -60.0);
    let px = (at - r.min) * h.ctx.pixels_per_point();
    let ray = c3.ray_through_pixel(h.gui.view_px(), [f64::from(px.x) - 0.5, f64::from(px.y) - 0.5]);
    let (_, _, f) = c3.basis();
    let te = interact::exaggerate(&c3, DVec3::from_array(c3.target_km));
    let (o, d) = (interact::exaggerate(&c3, ray.origin_km), interact::exaggerate(&c3, ray.dir));
    let under = interact::unexaggerate(&c3, o + d * ((te - o).dot(f) / d.dot(f)));
    h.wheel(at, 100.0);
    let c4 = h.state().camera;
    assert!(c4.distance_km < c3.distance_km * 0.9, "{} → {}", c3.distance_km, c4.distance_km);
    let q = h.screen(under);
    assert!((q - at).length() < 0.5, "{at:?} → {q:?}");
}

#[test]
fn keyboard_shortcuts_and_scrubbing_drive_the_session() {
    let mut h = Harness::new();
    let nt = h.engine.scene().nt() as u32;
    h.key(Key::ArrowRight);
    assert_eq!(h.state().time.frame, 1);
    h.mods = Modifiers::SHIFT;
    h.key(Key::ArrowRight);
    h.mods = Modifiers::NONE;
    assert_eq!(h.state().time.frame, 11);
    h.key(Key::ArrowLeft);
    assert_eq!(h.state().time.frame, 10);
    h.key(Key::End);
    assert_eq!(h.state().time.frame, nt - 1);
    h.key(Key::Home);
    assert_eq!(h.state().time.frame, 0);
    h.key(Key::Space);
    assert!(h.state().time.playing);
    h.key(Key::Space);
    assert!(!h.state().time.playing);

    // Map view: map north up (yaw = 180° − azimuth), straight down.
    h.key(Key::M);
    let c = h.state().camera;
    let az = h.engine.scene().georef.azimuth_deg;
    assert!((c.yaw_deg - (180.0 - az)).abs() < 1e-9 && (c.pitch_deg - 90.0).abs() < 1e-9, "{c:?}");
    let (_, up, _) = c.basis();
    let (sa, ca) = h.engine.scene().georef.sin_cos_az();
    assert!((up - DVec3::new(-sa, ca, 0.0)).length() < 1e-9, "screen up {up} is not map north");
    // WP-TOPO2: orthographic, and the compass reads north up, east right.
    assert!(matches!(c.projection, svs_core::Projection::Orthographic { .. }), "{c:?}");
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
    let [n, e] =
        svs_render::overlay::compass_layout(rect, h.engine.scene(), &c, egui::vec2(40.0, 14.0));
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
    h.api(vec![Command::SetCamera {
        camera: CameraPatch { distance_km: Some(500.0), ..Default::default() },
    }]);
    h.key(Key::F);
    assert!(h.state().camera.distance_km < 500.0);
    h.api(vec![Command::SetCut {
        axis: CutAxis::Depth,
        side: CutSide::Lo,
        to: SlicePosition::Index(5),
    }]);
    h.key(Key::R);
    assert_eq!(h.state().block, svs_session::BlockState::full(h.engine.scene()));

    // Clicking and dragging on the moment-rate plot scrubs.
    let ts = h.engine.scene().frame_times_s.clone();
    let want = 37usize;
    let p = h.gui.plot_pos_of_time(ts[want]).expect("plot drawn");
    h.click(p);
    h.frame(vec![]);
    assert!(
        (h.state().time.frame as i64 - want as i64).abs() <= 1,
        "frame {}",
        h.state().time.frame
    );
    let q = h.gui.plot_pos_of_time(ts[12]).unwrap();
    h.drag(PointerButton::Primary, p, q, 3);
    assert!((h.state().time.frame as i64 - 12).abs() <= 1, "frame {}", h.state().time.frame);
}

#[test]
fn picks_slices_double_click_and_delete() {
    let mut h = Harness::new();
    h.api(vec![Command::SetCamera { camera: look_from(&h, DVec3::new(0.6, 0.5, 1.0), 30.0) }]);
    h.frame(vec![]);
    // Click on the top face drops a pick (the surface) and selects it.
    let c = face_centre(&h, Face::Top);
    h.click(h.screen(c));
    h.frame(vec![]);
    let s = h.state();
    assert_eq!(s.picks.len(), 1, "{:?}", s.picks);
    assert!(matches!(s.picks[0].target, svs_session::PickTarget::Surface));
    assert_eq!(h.gui.selection(), Some(svs_gui::Selection::Pick(s.picks[0].id)));
    // Delete removes it.
    h.key(Key::Delete);
    assert!(h.state().picks.is_empty());

    // Double-click on a cut face resets that cut and takes back its first click's pick.
    h.api(vec![Command::SetCut {
        axis: CutAxis::Depth,
        side: CutSide::Lo,
        to: SlicePosition::Index(6),
    }]);
    h.frame(vec![]);
    let c = face_centre(&h, Face::Top);
    let p = h.screen(c);
    h.t += 0.5; // not a triple click with the first pick's
    h.click(p);
    h.click(p);
    h.frame(vec![]);
    let s = h.state();
    assert_eq!(
        s.block.cuts[2][0],
        0,
        "top cut not reset: {:?} ({:?}, picks {:?})",
        s.block.cuts,
        h.gui.message(),
        s.picks
    );
    assert!(s.picks.is_empty(), "{:?}", s.picks);

    // Shift+click on a face adds a free slice there; dragging it moves it; Delete removes it.
    h.api(vec![Command::SetCut {
        axis: CutAxis::EastWest,
        side: CutSide::Hi,
        to: SlicePosition::Index(25),
    }]);
    h.api(vec![Command::SetCamera { camera: look_from(&h, DVec3::new(0.5, 1.0, 0.6), 30.0) }]);
    h.frame(vec![]);
    let c = face_centre(&h, Face::IHi);
    h.mods = Modifiers::SHIFT;
    h.click(h.screen(c));
    h.mods = Modifiers::NONE;
    h.frame(vec![]);
    let s = h.state();
    assert_eq!(s.slices.len(), 1);
    let id = s.slices[0].id;
    assert!(
        matches!(s.slices[0].orientation, svs_session::Orientation::EastWest { i: 25 }),
        "{:?}",
        s.slices[0]
    );
    assert_eq!(h.gui.selection(), Some(svs_gui::Selection::Slice(id)));
    // The slice lies on the face: it wins the hover, and dragging it outwards moves it north.
    h.move_to(h.screen(c));
    assert_eq!(h.gui.hover().map(|x| x.target), Some(Target::Slice(id)));
    let to = c + DVec3::Y * 1.0;
    h.drag(PointerButton::Primary, h.screen(c), h.screen(to), 4);
    let o = h.state().slices[0].orientation;
    let g = &h.engine.scene().grid;
    let pos = g.user_position_km(Axis::X, svs_render::geom::axis_of(&o).unwrap().1);
    assert!((pos - to.y).abs() <= 0.1 + 1e-9, "slice at {pos} km, want {}", to.y);
    h.key(Key::Delete);
    assert!(h.state().slices.is_empty());
}

#[test]
fn gui_follows_commands_from_the_api() {
    let mut h = Harness::new();
    h.api(vec![Command::SetCamera { camera: look_from(&h, DVec3::new(0.6, 1.0, 0.5), 30.0) }]);
    h.frame(vec![]);
    // An agent moves the north face; the GUI's hover read-out and its next drag start there.
    h.api(vec![Command::SetCut {
        axis: CutAxis::EastWest,
        side: CutSide::Hi,
        to: SlicePosition::PositionKm(11.0),
    }]);
    h.frame(vec![]);
    let at = interact::face_position_km(&h.engine.scene().grid, &h.state().block, Face::IHi);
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
    // The status the API sees carries the GUI's view rectangle.
    h.engine.tick(Instant::now());
    let rect = h.engine.status().gui_view_rect.expect("gui view rect");
    assert!(rect[2] > 100.0 && rect[3] > 100.0, "{rect:?}");
}

#[test]
fn ve_two_face_drag_follows_the_pointer() {
    // Vertical exaggeration scales the screen, not the cut: a 1 km depth drag stays 1 km.
    let mut h = Harness::new();
    h.api(vec![Command::SetCamera {
        camera: CameraPatch {
            vertical_exaggeration: Some(2.0),
            ..look_from(&h, DVec3::new(0.7, 0.9, 0.3), 30.0)
        },
    }]);
    h.frame(vec![]);
    for face in [Face::IHi, Face::Top] {
        let (before, after, want) = drag_face(&mut h, face, 1.0);
        assert!(
            (after - want).abs() <= h_km(&h, face) / 2.0 + 1e-9,
            "{face:?}: {before} → {after}, want {want}"
        );
    }
}

/// WP-TOPO: on the analytic hill the faces are drawn displaced by the relief; hovering the
/// displayed face centre finds the face, and dragging it moves its (index-space) cut by
/// the dragged distance; a click on the top face picks the surface node under it.
#[test]
fn dragging_faces_and_picking_on_the_hill() {
    let mut h = Harness::with_store(SyntheticStore::analytic().with_hill(100.0, 1000.0));
    let topo = h.engine.scene().topography.clone().expect("hill");
    let g = h.engine.scene().grid;
    for face in [Face::Top, Face::IHi, Face::ILo, Face::JHi, Face::JLo] {
        let n = face.outward_normal();
        let (a, b) = others(n);
        h.api(vec![
            Command::ResetCuts,
            Command::SetCamera {
                camera: look_from(&h, n + a * 0.6 + b * 0.45 + DVec3::Z * 0.3, 30.0),
            },
        ]);
        h.frame(vec![]);
        let c = topo.displace_km(face_centre(&h, face));
        h.move_to(h.screen(c));
        assert_eq!(h.gui.hover().map(|x| x.target), Some(Target::Face(face)), "{face:?} hover");
        // WP-TOPO2: the highlight follows the displaced edges, not the flat rectangle.
        let flat = h.gui.hover().unwrap().outline;
        let shown = h.gui.highlight_outline_km(&h.state()).expect("outline");
        assert_eq!(shown.len(), 4 * interact::OUTLINE_SEGMENTS);
        let mut off_flat = 0.0f64;
        for (n, p) in shown.iter().enumerate() {
            let (e, s) = (n / interact::OUTLINE_SEGMENTS, n % interact::OUTLINE_SEGMENTS);
            let (a, b) = (flat[e], flat[(e + 1) % 4]);
            let q = a + (b - a) * (s as f64 / interact::OUTLINE_SEGMENTS as f64);
            assert!((topo.displace_km(q) - *p).length() < 1e-9, "{face:?} outline point {n}");
            off_flat = off_flat.max((p.z - q.z).abs());
        }
        assert!(off_flat > 0.05, "{face:?}: outline only {off_flat} km off the flat rectangle");
        let d = 1.0;
        let before = interact::face_position_km(&g, &h.state().block, face);
        let want = interact::user_position_of(
            face.axis(),
            interact::flat_point(h.engine.scene(), c - n * d),
        );
        let (p, q) = (h.screen(c), h.screen(c - n * d));
        assert!((q - p).length() > 12.0, "{face:?}: drag only {} pt", (q - p).length());
        h.drag(PointerButton::Primary, p, q, 5);
        let after = interact::face_position_km(&g, &h.state().block, face);
        let half = h_km(&h, face) / 2.0 + 1e-9;
        assert!((after - want).abs() <= half, "{face:?}: {before} -> {after}, want {want}");
        assert!((after - before).abs() > 0.5, "{face:?}: did not move ({before} -> {after})");
    }
    // A click on the hill's flank drops a surface pick at the node under the pointer.
    h.api(vec![
        Command::ResetCuts,
        Command::SetCamera { camera: look_from(&h, DVec3::new(0.3, 0.5, 1.0), 30.0) },
    ]);
    h.frame(vec![]);
    let node = [14usize, 20, 0];
    let p = topo.displace_km(g.node_world_km(node));
    h.click(h.screen(p));
    let s = h.state();
    assert_eq!(s.picks.len(), 1, "{:?}", s.picks);
    assert!(matches!(s.picks[0].target, svs_session::PickTarget::Surface));
    let near = s.picks[0].node.iter().zip(node).all(|(&a, b)| (i64::from(a) - b as i64).abs() <= 1);
    assert!(near, "{:?}", s.picks[0].node);
}

/// WP-TOPO2: a relief without `/grid/layer_weight` (linear fallback) is named in the
/// status line; one with stored weights, and a flat store, are not.
#[test]
fn relief_fallback_is_named() {
    let h = Harness::with_store(SyntheticStore::analytic().with_hill(100.0, 1000.0));
    let mut scene = h.engine.scene().clone();
    assert_eq!(svs_gui::relief_note(&scene), None);
    let t = scene.topography.clone().unwrap();
    let rebuilt = svs_core::Topography::new(
        t.grid,
        t.levels[0].elevation_m.clone(),
        t.layer_depth_m.clone(),
        None,
    )
    .unwrap();
    assert!(rebuilt.layer_weight_fallback);
    scene.topography = Some(Arc::new(rebuilt));
    assert!(svs_gui::relief_note(&scene).unwrap().contains("fallback"));
    scene.topography = None;
    assert_eq!(svs_gui::relief_note(&scene), None);
}

/// WP-L1: before the first frame is presented the 3D view shows a loading state (the
/// store's name and a spinner), not a blank rectangle.
#[test]
fn view_shows_a_loading_state_before_the_first_frame() {
    let store = Arc::new(SyntheticStore::analytic());
    let luts = store.meta().luts.clone();
    let opts = EngineOptions { auto_tick: None, viewport: [800, 600], ..EngineOptions::default() };
    // No device: nothing is ever presented.
    let engine = Engine::start(store, None, opts).expect("engine starts");
    let mut gui = Gui::new(
        engine.clone(),
        GuiOptions { title: "synthetic".into(), luts, extras: Default::default() },
    );
    let ctx = egui::Context::default();
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
        ..Default::default()
    };
    let mut host = svs_gui::NoView;
    let mut out = ctx.run_ui(raw, |ui| gui.ui(ui, &mut host));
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
    assert_eq!(engine.status().frame_stats.presented, 0);
}
