//! The window's UI (DESIGN.md §17, revised by §26, §27, §30): side panel, 3D-view
//! interaction, the moment-rate plot and the time bar. Talks to the session only through
//! [`SessionHandle`]; keeps only ephemeral UI state (hover, drag, selection), never a
//! second copy of `ViewState`. Every user action becomes a session [`Command`], submitted
//! once per frame as one batch with [`Origin::Gui`], so the HTTP API sees the GUI's changes
//! and the GUI shows the API's on its next frame.
//!
//! Testable without a window: [`Gui::ui`] runs inside any `egui::Context::run_ui`, so a
//! test feeds synthetic pointer and key events and checks the session (see
//! `tests/headless.rs`).
//!
//! Owner: WP-R6 (with `crates/svs/src/view.rs`, which hosts it in eframe).
//!
//! `// R6:` decisions (design silent or overridden):
//! - Mouse (§17.2 revised by the WP-R6 brief): left-drag on a face moves that cut, on a
//!   free slice moves the slice, elsewhere orbits; right- or middle-drag (or Shift + left
//!   on the background) pans; wheel zooms about the point under the pointer; click (no
//!   drag) drops a pick and selects a clicked slice; double-click on a face resets its cut
//!   and takes back the pick its first click dropped; Shift+click on a face adds a free
//!   slice on it (drag it off the face into the cut-away part).
//! - Drags send absolute positions (`set_cut`/`move_slice` with `position_km`, cameras
//!   from the drag-start camera), so a dropped frame loses nothing; one batch per frame.
//! - Keys: `1` looks along grid north (from the south), `2` along grid east (from the
//!   west), `3` straight down with grid north up; `m` is the map view (map north up).
//! - "Vs overlay" is the block faces' layer (`DisplayState::face_layer`, added in R6).

pub mod interact;
mod panels;

use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use glam::DVec3;
use interact::{Face, Hit, Target};
use std::sync::Arc;
use svs_core::{Axis, Camera, Luts, SceneInfo};
use svs_render::overlay::{OverlayExtras, OverlayFlags};
use svs_session::{
    CameraPatch, Command, CommandBatch, Origin, SessionHandle, SlicePosition, SliceSpec, Snapshot,
    Status, ViewPreset,
};

/// What the host (eframe app in `svs view`, or a test) provides for the 3D view.
///
/// R6: the host renders the scene (the engine ticks at the requested size) and returns an
/// egui texture id for its colour target, registered as a native texture.
pub trait ViewHost {
    /// The 3D view is `size_px` physical pixels: render at that size (the engine's
    /// viewport) and return the texture of the last rendered frame, if any.
    fn view_texture(&mut self, size_px: [u32; 2]) -> Option<egui::TextureId>;
    /// Where the 3D view is in the window (physical px `[x, y, w, h]`), for
    /// `Status.gui_view_rect`.
    fn set_view_rect(&mut self, rect_px: Option<[f32; 4]>) {
        let _ = rect_px;
    }
}

/// A host with no 3D image (tests of the logic; a session without a GPU).
#[derive(Debug, Default)]
pub struct NoView;

impl ViewHost for NoView {
    fn view_texture(&mut self, _size_px: [u32; 2]) -> Option<egui::TextureId> {
        None
    }
}

/// What the GUI is told about the store besides the session.
#[derive(Debug, Clone)]
pub struct GuiOptions {
    /// Title (store file name).
    pub title: String,
    /// The store's LUTs (overlay colour bars).
    pub luts: Luts,
    /// Envelope badge etc. (§30.2).
    pub extras: OverlayExtras,
}

/// What is selected (Delete removes it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    /// A free slice.
    Slice(u32),
    /// A pick.
    Pick(u32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DragMode {
    Orbit,
    Pan,
    Face { face: Face, grab: DVec3 },
    Slice { id: u32, grab: DVec3, normal: DVec3, axis: Option<Axis>, applied: f64 },
}

#[derive(Debug, Clone, PartialEq)]
struct Drag {
    mode: DragMode,
    origin: Pos2,
    camera: Camera,
}

/// The GUI state and drawing.
pub struct Gui {
    session: Arc<dyn SessionHandle>,
    opts: GuiOptions,
    out: Vec<Command>,
    drag_cmd: Option<Command>,
    drag: Option<Drag>,
    hover: Option<Hit>,
    /// WP-CTX2: the name of a clicked town or station, for the status line.
    place_note: Option<String>,
    readout: Option<String>,
    selection: Option<Selection>,
    message: Option<String>,
    last_click_pick: Option<(u32, f64)>,
    pending_pick_select: bool,
    view_rect: Rect,
    view_px: [u32; 2],
    pixels_per_point: f32,
    face_opacity: f32,
    sent: Vec<Command>,
    fps: panels::FpsMeter,
    plot_cache: Option<panels::PlotCache>,
    plot_transform: Option<egui_plot::PlotTransform>,
}

impl Gui {
    /// A GUI over a session.
    pub fn new(session: Arc<dyn SessionHandle>, opts: GuiOptions) -> Self {
        Gui {
            session,
            opts,
            out: Vec::new(),
            drag_cmd: None,
            drag: None,
            hover: None,
            place_note: None,
            readout: None,
            selection: None,
            message: None,
            last_click_pick: None,
            pending_pick_select: false,
            view_rect: Rect::NOTHING,
            view_px: [1, 1],
            pixels_per_point: 1.0,
            face_opacity: 0.6,
            sent: Vec::new(),
            fps: panels::FpsMeter::default(),
            plot_cache: None,
            plot_transform: None,
        }
    }

    /// The session.
    pub fn session(&self) -> &Arc<dyn SessionHandle> {
        &self.session
    }

    /// The 3D view's rectangle in the last frame (points).
    pub fn view_rect(&self) -> Rect {
        self.view_rect
    }

    /// The 3D view's size in the last frame (physical px).
    pub fn view_px(&self) -> [u32; 2] {
        self.view_px
    }

    /// The selection.
    pub fn selection(&self) -> Option<Selection> {
        self.selection
    }

    /// What the pointer is over (last frame).
    pub fn hover(&self) -> Option<Hit> {
        self.hover
    }

    /// WP-TOPO2: the hover / drag highlight as drawn (world km, true scale): the face or
    /// slice outline displaced by the relief ([`interact::shown_outline`]).
    pub fn highlight_outline_km(&self, state: &svs_session::ViewState) -> Option<Vec<DVec3>> {
        let cam = &state.camera;
        let outline = match self.drag.as_ref().map(|d| d.mode) {
            Some(DragMode::Face { face, .. }) => {
                interact::visible_faces(&self.scene().grid, &state.block, cam)
                    .into_iter()
                    .find(|f| f.face == face)
                    .map(|f| f.corners)
            }
            Some(DragMode::Slice { id, .. }) => state
                .slices
                .iter()
                .find(|s| s.id == id)
                .and_then(|s| interact::slice_outline(&self.scene().grid, &s.orientation)),
            Some(_) => None,
            None => self.hover.map(|h| h.outline),
        };
        outline.map(|c| interact::shown_outline(self.scene(), &c))
    }

    /// The live read-out of a drag ("north face: 71.40 km grid north").
    pub fn readout(&self) -> Option<&str> {
        self.readout.as_deref()
    }

    /// The last error or note shown in the status line.
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    /// Where time `t` (s) lies on the moment-rate plot (the plot frame's vertical middle),
    /// last frame.
    pub fn plot_pos_of_time(&self, t: f64) -> Option<Pos2> {
        let tr = self.plot_transform.as_ref()?;
        Some(Pos2::new(tr.position_from_point_x(t), tr.frame().center().y))
    }

    /// Takes the commands submitted so far (tests).
    pub fn take_sent(&mut self) -> Vec<Command> {
        std::mem::take(&mut self.sent)
    }

    /// The screen position (points) of a world point in the last frame's view.
    pub fn screen_of(&self, camera: &Camera, p: DVec3) -> Pos2 {
        let (px, _) = camera.project(self.view_px, p.to_array());
        self.view_rect.min
            + Vec2::new(px[0] as f32 + 0.5, px[1] as f32 + 0.5) / self.pixels_per_point
    }

    fn scene(&self) -> &SceneInfo {
        self.session.scene()
    }

    fn push(&mut self, c: Command) {
        self.out.push(c);
    }

    /// Draws one frame (egui 0.38: `App::ui(ui)`), turning input into commands.
    pub fn ui(&mut self, ui: &mut egui::Ui, host: &mut dyn ViewHost) {
        let snap = self.session.snapshot();
        let status = self.session.status();
        self.fps.observe(status.frame_stats.presented);
        self.keyboard(ui.ctx(), &snap);

        egui::Panel::top("svs_top").show(ui, |ui| self.top_bar(ui, &snap));
        egui::Panel::left("svs_side").resizable(true).default_size(280.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui, &snap, &status));
        });
        egui::Panel::bottom("svs_time").show(ui, |ui| self.time_bar(ui, &snap));
        egui::Panel::bottom("svs_plot")
            .resizable(true)
            .default_size(120.0)
            .show(ui, |ui| self.plot(ui, &snap));
        egui::CentralPanel::no_frame().show(ui, |ui| self.view(ui, host, &snap, &status));
        self.flush();
    }

    fn flush(&mut self) {
        let mut commands = std::mem::take(&mut self.out);
        if let Some(c) = self.drag_cmd.take() {
            commands.push(c);
        }
        if commands.is_empty() {
            return;
        }
        let picks = commands.iter().any(|c| matches!(c, Command::AddPick { .. }));
        let batch = CommandBatch { commands: commands.clone(), if_revision: None };
        match self.session.submit(Origin::Gui, batch) {
            Ok(applied) => {
                self.message = applied.notes.last().map(|n| n.message.clone());
                if let Some(m) = self.place_note.take() {
                    self.message = Some(m);
                }
                if picks && let Some(&id) = applied.created.picks.last() {
                    self.selection = Some(Selection::Pick(id));
                    if self.pending_pick_select {
                        self.last_click_pick = Some((id, self.last_click_time()));
                    }
                }
                if let Some(&id) = applied.created.slices.last() {
                    self.selection = Some(Selection::Slice(id));
                }
            }
            Err(e) => self.message = Some(e.message.clone()),
        }
        self.pending_pick_select = false;
        self.sent.extend(commands);
    }

    fn last_click_time(&self) -> f64 {
        self.last_click_pick.map_or(0.0, |p| p.1)
    }

    // -----------------------------------------------------------------------------------
    // keyboard (§17.2, revised by the WP-R6 brief)
    // -----------------------------------------------------------------------------------

    fn keyboard(&mut self, ctx: &egui::Context, snap: &Snapshot) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        use egui::Key;
        let nt = self.scene().nt().max(1) as u32;
        let (pressed, shift) = ctx.input(|i| {
            let keys = [
                Key::Space,
                Key::ArrowLeft,
                Key::ArrowRight,
                Key::Home,
                Key::End,
                Key::M,
                Key::R,
                Key::F,
                Key::Num1,
                Key::Num2,
                Key::Num3,
                Key::Delete,
                Key::Escape,
            ];
            let p: Vec<Key> = keys.into_iter().filter(|k| i.key_pressed(*k)).collect();
            (p, i.modifiers.shift)
        });
        for k in pressed {
            match k {
                Key::Space => self.push(Command::TogglePlay),
                Key::ArrowLeft => {
                    self.push(Command::StepFrames { delta: if shift { -10 } else { -1 } })
                }
                Key::ArrowRight => {
                    self.push(Command::StepFrames { delta: if shift { 10 } else { 1 } })
                }
                Key::Home => self.push(Command::SetFrame { frame: 0 }),
                Key::End => self.push(Command::SetFrame { frame: nt - 1 }),
                Key::M => self.camera_preset(CameraPreset::Map),
                Key::R => self.push(Command::ResetCuts),
                Key::F => self.push(Command::FrameAll),
                Key::Num1 => self.camera_preset(CameraPreset::AlongNorth),
                Key::Num2 => self.camera_preset(CameraPreset::AlongEast),
                Key::Num3 => self.camera_preset(CameraPreset::Down),
                Key::Delete => self.delete_selected(snap),
                Key::Escape => self.selection = None,
                _ => {}
            }
        }
    }

    fn delete_selected(&mut self, snap: &Snapshot) {
        match self.selection.take() {
            Some(Selection::Slice(id)) if snap.state.slices.iter().any(|s| s.id == id) => {
                self.push(Command::RemoveSlice { id });
            }
            Some(Selection::Pick(id)) if snap.state.picks.iter().any(|p| p.id == id) => {
                self.push(Command::RemovePick { id });
            }
            _ => {}
        }
    }

    /// Queues a camera preset (and frames the domain from its direction).
    /// WP-TOPO2: the same `set_view` command as `svs ctl view`, so the keys and the API
    /// agree (map view: orthographic, map north up).
    pub fn camera_preset(&mut self, preset: CameraPreset) {
        let view = match preset {
            CameraPreset::Default => ViewPreset::Default,
            CameraPreset::Map => ViewPreset::Map,
            CameraPreset::AlongNorth => ViewPreset::Y,
            CameraPreset::AlongEast => ViewPreset::X,
            CameraPreset::Down => ViewPreset::Z,
        };
        self.push(Command::SetView { view });
    }

    // -----------------------------------------------------------------------------------
    // the 3D view
    // -----------------------------------------------------------------------------------

    fn view(
        &mut self,
        ui: &mut egui::Ui,
        host: &mut dyn ViewHost,
        snap: &Snapshot,
        status: &Status,
    ) {
        let ctx = ui.ctx().clone();
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let ppp = ctx.pixels_per_point();
        let size_px = [
            ((rect.width() * ppp).round() as u32).max(1),
            ((rect.height() * ppp).round() as u32).max(1),
        ];
        self.view_rect = rect;
        self.view_px = size_px;
        self.pixels_per_point = ppp;
        host.set_view_rect(Some([
            rect.min.x * ppp,
            rect.min.y * ppp,
            size_px[0] as f32,
            size_px[1] as f32,
        ]));
        let painter = ui.painter_at(rect);
        // WP-L1: until the first frame is presented the view says what it is doing instead
        // of staying blank.
        let presented = self.session.status().frame_stats.presented > 0;
        match host.view_texture(size_px).filter(|_| presented) {
            Some(tex) => {
                let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                painter.image(tex, rect, uv, Color32::WHITE);
            }
            None => {
                painter.rect_filled(rect, 0.0, Color32::from_rgb(24, 24, 28));
                paint_loading(&painter, rect, &self.opts.title, ctx.input(|i| i.time));
                ctx.request_repaint_after(std::time::Duration::from_millis(50));
            }
        }
        let state = &snap.state;
        let l = &state.layers;
        let flags = OverlayFlags {
            colour_bar: l.colour_bar,
            compass: l.compass,
            time: true,
            labels: l.labels,
        };
        svs_render::overlay::paint_with(
            &painter,
            rect,
            self.scene(),
            &self.opts.luts,
            state,
            status,
            flags,
            &self.opts.extras,
        );
        self.interact(&ctx, &resp, snap);
        self.decorate(&painter, snap);
    }

    /// WP-CTX2: "name (town)" of the visible place marker within 8 points of `pos`.
    fn place_under(
        &self,
        scene: &SceneInfo,
        state: &svs_session::ViewState,
        pos: Pos2,
    ) -> Option<String> {
        let px = (pos - self.view_rect.min) * self.pixels_per_point;
        let ppp = f64::from(self.pixels_per_point);
        let at = [f64::from(px.x) - 0.5, f64::from(px.y) - 0.5];
        svs_render::context::place_at_px(scene, state, &state.camera, self.view_px, at, 8.0 * ppp)
            .map(|p| format!("{} ({})", p.name, p.kind.name()))
    }

    fn ray_at(&self, camera: &Camera, pos: Pos2) -> svs_core::Ray {
        let p = (pos - self.view_rect.min) * self.pixels_per_point;
        camera.ray_through_pixel(self.view_px, [f64::from(p.x) - 0.5, f64::from(p.y) - 0.5])
    }

    fn interact(&mut self, ctx: &egui::Context, resp: &egui::Response, snap: &Snapshot) {
        let state = &snap.state;
        let scene = self.session.scene().clone();
        let (hover_pos, press_origin, pointer, shift, time) = ctx.input(|i| {
            (
                i.pointer.hover_pos(),
                i.pointer.press_origin(),
                i.pointer.interact_pos(),
                i.modifiers.shift,
                i.time,
            )
        });

        // Hover (not while dragging).
        if self.drag.is_none() {
            self.hover = if resp.hovered() {
                hover_pos
                    .and_then(|p| interact::hit_test(&scene, state, &self.ray_at(&state.camera, p)))
            } else {
                None
            };
            self.readout = self.hover.map(|h| self.describe(&scene, state, &h));
            // WP-CTX2: a town or station marker under the pointer names itself.
            if resp.hovered()
                && let Some(name) = hover_pos.and_then(|p| self.place_under(&scene, state, p))
            {
                self.readout = Some(name);
            }
        }

        // Wheel: zoom towards the pointer.
        if resp.hovered() {
            let wheel: f32 = ctx.input(|i| {
                i.events
                    .iter()
                    .filter_map(|e| match e {
                        egui::Event::MouseWheel { unit, delta, .. } => Some(match unit {
                            egui::MouseWheelUnit::Point => delta.y,
                            egui::MouseWheelUnit::Line => delta.y * 50.0,
                            egui::MouseWheelUnit::Page => delta.y * 500.0,
                        }),
                        _ => None,
                    })
                    .sum()
            });
            let pinch = ctx.input(|i| i.zoom_delta());
            if (wheel != 0.0 || pinch != 1.0)
                && let Some(p) = hover_pos
            {
                let factor = (-f64::from(wheel) * 0.0025).exp() / f64::from(pinch);
                let ray = self.ray_at(&state.camera, p);
                let (target_km, distance_km, projection) =
                    interact::zoom_towards(&state.camera, &ray, factor);
                self.push(Command::SetCamera {
                    camera: CameraPatch {
                        target_km: Some(target_km),
                        distance_km: Some(distance_km),
                        projection: Some(projection),
                        ..Default::default()
                    },
                });
            }
        }

        // Drag start.
        if resp.drag_started()
            && let Some(origin) = press_origin
        {
            let primary = resp.drag_started_by(egui::PointerButton::Primary);
            let hit = interact::hit_test(&scene, state, &self.ray_at(&state.camera, origin));
            let mode = match hit {
                Some(h) if primary && !shift => match h.target {
                    Target::Face(face) => DragMode::Face { face, grab: h.point_km },
                    Target::Slice(id) => {
                        let o = state.slices.iter().find(|s| s.id == id).map(|s| s.orientation);
                        match o.and_then(|o| interact::slice_normal(&o)) {
                            Some((normal, axis)) => {
                                self.selection = Some(Selection::Slice(id));
                                DragMode::Slice { id, grab: h.point_km, normal, axis, applied: 0.0 }
                            }
                            None => DragMode::Orbit,
                        }
                    }
                },
                _ if primary && !shift => DragMode::Orbit,
                _ => DragMode::Pan,
            };
            self.drag = Some(Drag { mode, origin, camera: state.camera.clone() });
        }

        // Dragging.
        if let (Some(mut drag), Some(p)) = (self.drag.clone(), pointer)
            && resp.dragged()
        {
            let d = p - drag.origin;
            match &mut drag.mode {
                DragMode::Orbit => {
                    let (yaw, pitch) =
                        interact::orbit(&drag.camera, f64::from(d.x), f64::from(d.y));
                    self.drag_cmd = Some(Command::SetCamera {
                        camera: CameraPatch {
                            yaw_deg: Some(yaw),
                            pitch_deg: Some(pitch),
                            ..Default::default()
                        },
                    });
                    self.readout = Some(format!("yaw {yaw:.1}°, pitch {pitch:.1}°"));
                }
                DragMode::Pan => {
                    let k = f64::from(self.pixels_per_point);
                    let target = interact::pan(
                        &drag.camera,
                        f64::from(d.x) * k,
                        f64::from(d.y) * k,
                        self.view_px[1],
                    );
                    self.drag_cmd = Some(Command::SetCamera {
                        camera: CameraPatch { target_km: Some(target), ..Default::default() },
                    });
                }
                DragMode::Face { face, grab } => {
                    let ray = self.ray_at(&drag.camera, p);
                    let n = face.outward_normal();
                    if let Some(s) = interact::drag_along(&drag.camera, &ray, *grab, n) {
                        let axis = face.axis();
                        // WP-TOPO: the cut is an index-space position.
                        let km = interact::user_position_of(
                            axis,
                            interact::flat_point(self.session.scene(), *grab + n * s),
                        );
                        let (cut_axis, side) = face.cut();
                        self.drag_cmd = Some(Command::SetCut {
                            axis: cut_axis,
                            side,
                            to: SlicePosition::PositionKm(km),
                        });
                        self.readout = Some(format!(
                            "{}: {km:.2} km {}",
                            face.name(),
                            face.position_meaning()
                        ));
                    }
                }
                DragMode::Slice { id, grab, normal, axis, applied } => {
                    let ray = self.ray_at(&drag.camera, p);
                    if let Some(s) = interact::drag_along(&drag.camera, &ray, *grab, *normal) {
                        match axis {
                            Some(a) => {
                                let km = interact::user_position_of(
                                    *a,
                                    interact::flat_point(self.session.scene(), *grab + *normal * s),
                                );
                                self.drag_cmd = Some(Command::MoveSlice {
                                    id: *id,
                                    to: SlicePosition::PositionKm(km),
                                });
                                self.readout = Some(format!(
                                    "slice {id}: {km:.2} km {}",
                                    interact::axis_meaning(*a)
                                ));
                            }
                            None => {
                                // Oblique: relative moves (no absolute axis position).
                                let delta = s - *applied;
                                if delta.abs() > 1e-9 {
                                    self.drag_cmd = Some(Command::MoveSlice {
                                        id: *id,
                                        to: SlicePosition::DeltaKm(delta),
                                    });
                                    *applied = s;
                                }
                                self.readout =
                                    Some(format!("slice {id}: moved {s:.2} km along its normal"));
                            }
                        }
                    }
                }
            }
            self.drag = Some(drag);
        }
        if resp.drag_stopped() {
            self.drag = None;
        }

        // WP-CTX2: clicking a town or station marker shows its name in the status line.
        if resp.clicked_by(egui::PointerButton::Primary)
            && let Some(name) = hover_pos.and_then(|p| self.place_under(&scene, state, p))
        {
            self.message = Some(name.clone());
            self.place_note = Some(name);
        }
        // Clicks.
        if resp.double_clicked() {
            if let Some((id, t)) = self.last_click_pick.take()
                && id != u32::MAX
                && time - t < 1.0
            {
                self.push(Command::RemovePick { id });
            }
            if let Some(Hit { target: Target::Face(face), .. }) = self.hover {
                let (axis, side) = face.cut();
                let a = face.axis().index();
                let last = scene.grid.shape[a].saturating_sub(1) as u32;
                let index = if face.is_hi() { last } else { 0 };
                self.push(Command::SetCut { axis, side, to: SlicePosition::Index(index) });
            }
        } else if resp.clicked_by(egui::PointerButton::Primary)
            && let Some(hit) = self.hover
        {
            if shift {
                if let Target::Face(face) = hit.target {
                    let p = hit.point_km;
                    let spec = match face.axis() {
                        Axis::X => SliceSpec::EastWest { north_km: p.y },
                        Axis::Y => SliceSpec::NorthSouth { east_km: p.x },
                        Axis::Z => SliceSpec::Depth { depth_km: -p.z },
                    };
                    self.push(Command::AddSlice { spec, label: None });
                }
            } else {
                if let Target::Slice(id) = hit.target {
                    self.selection = Some(Selection::Slice(id));
                }
                self.push(Command::AddPick { hit: interact::pick_hit(&scene, state, &hit) });
                self.pending_pick_select = true;
                self.last_click_pick = Some((u32::MAX, time));
            }
        }
    }

    fn describe(&self, scene: &SceneInfo, state: &svs_session::ViewState, h: &Hit) -> String {
        match h.target {
            Target::Face(face) => format!(
                "{}: {:.2} km {}",
                face.name(),
                interact::face_position_km(&scene.grid, &state.block, face),
                face.position_meaning()
            ),
            Target::Slice(id) => {
                let label = state.slices.iter().find(|s| s.id == id).map(|s| {
                    s.label.clone().unwrap_or_else(|| {
                        svs_render::overlay::slice_label(scene, id, &s.orientation)
                    })
                });
                label.unwrap_or_else(|| format!("slice {id}"))
            }
        }
    }

    fn decorate(&self, painter: &egui::Painter, snap: &Snapshot) {
        let state = &snap.state;
        let cam = &state.camera;
        // Hover / drag highlight, following the relief (WP-TOPO2).
        if let Some(c) = self.highlight_outline_km(state) {
            let pts: Vec<Pos2> = c.iter().map(|p| self.screen_of(cam, *p)).collect();
            painter.add(egui::Shape::closed_line(
                pts,
                Stroke::new(2.5, Color32::from_rgb(255, 214, 10)),
            ));
        }
        // Pick labels (§26.2: a marker with a position label; the marker is the renderer's).
        if state.layers.pick_markers {
            for p in &state.picks {
                let (px, vis) = cam.project(self.view_px, p.node_km);
                if !vis {
                    continue;
                }
                let pos = self.view_rect.min
                    + Vec2::new(px[0] as f32, px[1] as f32) / self.pixels_per_point;
                let sel = self.selection == Some(Selection::Pick(p.id));
                let c = Color32::from_rgb(p.colour[0], p.colour[1], p.colour[2]);
                let text = format!("{}: {}", p.id, p.label);
                painter.text(
                    pos + Vec2::new(9.0, -9.0),
                    egui::Align2::LEFT_BOTTOM,
                    &text,
                    egui::FontId::proportional(12.0),
                    if sel { Color32::WHITE } else { c },
                );
            }
        }
        // Read-out next to the pointer.
        if let (Some(r), Some(pos)) =
            (&self.readout, painter.ctx().input(|i| i.pointer.hover_pos()))
            && self.view_rect.contains(pos)
        {
            painter.text(
                pos + Vec2::new(14.0, 14.0),
                egui::Align2::LEFT_TOP,
                r,
                egui::FontId::proportional(13.0),
                Color32::from_rgb(255, 230, 120),
            );
        }
    }
}

/// Camera presets (side panel, keys `m`, `1`–`3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPreset {
    /// The initial camera.
    Default,
    /// Straight down, map north up (§17.2; R6 fix).
    Map,
    /// Horizontal, looking along grid north (from the south).
    AlongNorth,
    /// Horizontal, looking along grid east (from the west).
    AlongEast,
    /// Straight down, grid north up.
    Down,
}

/// The time of the frame nearest to `t` (s).
pub fn nearest_frame(scene: &SceneInfo, t: f64) -> u32 {
    let ts = &scene.frame_times_s;
    (0..ts.len()).min_by(|&a, &b| (ts[a] - t).abs().total_cmp(&(ts[b] - t).abs())).unwrap_or(0)
        as u32
}

/// WP-TOPO2: the status-line note of a relief drawn with the linear layer-weight fallback
/// (a store without `/grid/layer_weight`); `None` otherwise.
pub fn relief_note(scene: &SceneInfo) -> Option<&'static str> {
    scene
        .topography
        .as_deref()
        .filter(|t| t.layer_weight_fallback)
        .map(|_| "relief: linear layer-weight fallback")
}

/// WP-L1: the loading state of the 3D view (before the first frame): the store's name, a
/// line of text and a turning arc.
pub fn paint_loading(painter: &egui::Painter, rect: Rect, title: &str, time_s: f64) {
    let c = rect.center();
    let colour = Color32::from_gray(200);
    painter.text(
        c + egui::vec2(0.0, 28.0),
        egui::Align2::CENTER_TOP,
        format!("Loading {title} — preparing the first frame…"),
        egui::FontId::proportional(16.0),
        colour,
    );
    let r = 16.0;
    let a0 = (time_s * 4.0) as f32;
    let points: Vec<Pos2> = (0..=24)
        .map(|n| {
            let a = a0 + n as f32 * (1.5 * std::f32::consts::PI / 24.0);
            c + egui::vec2(a.cos(), a.sin()) * r
        })
        .collect();
    painter.add(egui::Shape::line(points, egui::Stroke::new(3.0, colour)));
}
