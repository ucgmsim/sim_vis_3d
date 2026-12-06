//! The window's UI: side panel, 3D-view
//! interaction, the moment-rate plot and the time bar. Owns the [`Engine`], the
//! `ViewState` and the `Playback`; every user action is an edit of the state, applied at
//! the end of the frame and clamped; the last note goes to the status line.
//!
//! Each frame starts with one [`Engine::tick`] (plan, decode requests, upload, draw
//! offscreen; playback steps by the clock). Repaints: continuous while playing, while
//! decodes are pending or the frame shown is incomplete, briefly after an edit;
//! otherwise the window idles until input arrives.
//!
//! Testable without a window: [`Gui::ui`] runs inside any `egui::Context::run_ui`, so a
//! test feeds synthetic pointer and key events and checks the session (see
//! `tests/headless.rs`).
//!
//! Interaction:
//! - Mouse: left-drag on a face moves that cut, on a
//!   free slice moves the slice, elsewhere orbits; right- or middle-drag (or Shift + left
//!   on the background) pans; wheel zooms about the point under the pointer; click (no
//!   drag) selects a clicked slice and names a clicked town or station; double-click on a
//!   face resets its cut; Shift+click on a face adds a free
//!   slice on it (drag it off the face into the cut-away part).
//! - Drags set absolute positions (cuts and slices in km, cameras from the drag-start
//!   camera), so a dropped frame loses nothing; one update per frame.
//! - Keys: `1` looks along grid north (from the south), `2` along grid east (from the
//!   west), `3` straight down with grid north up; `m` is the map view (map north up).
//! - "Vs overlay" is the block faces' layer (`DisplayState::face_layer`).

pub mod interact;
pub mod panels;

use crate::camera::Camera;
use crate::engine::Engine;
use crate::engine::Stats;
use crate::faces::Face;
use crate::plan::Owner;
use crate::render::overlay::OverlayExtras;
use crate::state::{Playback, ViewPreset, ViewState};
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use glam::DVec3;
use interact::{Hit, Target};
use std::sync::Arc;
use std::time::Instant;
use svs_store::{Axis, Luts, SceneInfo};

/// One user action: an edit of the state and playback, returning a note for the status
/// line.
pub(crate) type Edit = Box<dyn FnOnce(&SceneInfo, &mut ViewState, &mut Playback) -> Option<String>>;

/// The engine's colour target as an egui texture, registered with the window's
/// egui-wgpu renderer (`svs view`). Without one (headless tests) the 3D view shows no
/// image.
struct ViewTexture {
    render: egui_wgpu::RenderState,
    texture: Option<(egui::TextureId, wgpu::Texture)>,
}

impl ViewTexture {
    /// The texture of the engine's last rendered frame, if any.
    fn id(&mut self, engine: &Engine) -> Option<egui::TextureId> {
        let (tex, _, _) = engine.frame_texture()?;
        let view = tex.create_view(&Default::default());
        let mut r = self.render.renderer.write();
        match &mut self.texture {
            Some((id, current)) => {
                if *current != tex {
                    r.update_egui_texture_from_wgpu_texture(
                        &self.render.device,
                        &view,
                        wgpu::FilterMode::Linear,
                        *id,
                    );
                    *current = tex;
                }
                Some(*id)
            }
            None => {
                let id =
                    r.register_native_texture(&self.render.device, &view, wgpu::FilterMode::Linear);
                self.texture = Some((id, tex));
                Some(id)
            }
        }
    }
}

/// What the GUI is told about the store besides the session.
#[derive(Debug, Clone)]
pub struct GuiOptions {
    /// Title (store file name).
    pub title: String,
    /// The store's LUTs (overlay colour bars).
    pub luts: Luts,
    /// Envelope badge etc.
    pub extras: OverlayExtras,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DragMode {
    Orbit,
    Pan,
    Face { face: Face, grab: DVec3 },
    Slice { n: usize, grab: DVec3, normal: DVec3, axis: Axis },
}

#[derive(Debug, Clone, PartialEq)]
struct Drag {
    mode: DragMode,
    origin: Pos2,
    camera: Camera,
}

/// The GUI state and drawing.
pub struct Gui {
    engine: Engine,
    scene: Arc<SceneInfo>,
    state: ViewState,
    playback: Playback,
    /// Milliseconds the last tick took (plan, upload, draw).
    tick_ms: f64,
    opts: GuiOptions,
    out: Vec<Edit>,
    /// The drag's edit this frame (each frame replaces it: drags set absolute values).
    drag_edit: Option<Edit>,
    /// Select the slice an edit this frame adds.
    select_added: bool,
    drag: Option<Drag>,
    hover: Option<Hit>,
    /// The name of a clicked town or station, for the status line.
    place_note: Option<String>,
    readout: Option<String>,
    /// The selected free slice (Delete removes it).
    selection: Option<usize>,
    message: Option<String>,
    view_rect: Rect,
    view_px: [u32; 2],
    pixels_per_point: f32,
    face_opacity: f32,
    fps: panels::FpsMeter,
    plot_cache: Option<panels::PlotCache>,
    plot_transform: Option<egui_plot::PlotTransform>,
    /// The 3D view's image (`None`: no window, as in the headless tests).
    view_texture: Option<ViewTexture>,
}

impl Gui {
    /// A GUI over an engine, starting from `state` (clamped; notes go to the status
    /// line).
    pub fn new(engine: Engine, mut state: ViewState, opts: GuiOptions) -> Self {
        let scene = engine.shared_scene();
        let message = state.clamp(&scene).pop();
        Gui {
            engine,
            scene,
            state,
            playback: Playback::default(),
            tick_ms: 0.0,
            opts,
            out: Vec::new(),
            drag_edit: None,
            select_added: false,
            drag: None,
            hover: None,
            place_note: None,
            readout: None,
            selection: None,
            message,
            view_rect: Rect::NOTHING,
            view_px: [0, 0],
            pixels_per_point: 1.0,
            face_opacity: 0.6,
            fps: panels::FpsMeter::default(),
            plot_cache: None,
            plot_transform: None,
            view_texture: None,
        }
    }

    /// Shows the engine's frames in the 3D view through the window's egui-wgpu renderer.
    pub(crate) fn with_render_state(mut self, render: egui_wgpu::RenderState) -> Self {
        self.view_texture = Some(ViewTexture { render, texture: None });
        self
    }

    /// The engine.
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The view state.
    pub fn state(&self) -> &ViewState {
        &self.state
    }

    /// The playback.
    pub fn playback(&self) -> &Playback {
        &self.playback
    }

    /// Edits the state and playback from outside the GUI (a test, a loaded view), then
    /// clamps them. Returns `f`'s result and the clamp notes.
    pub fn update<R>(
        &mut self,
        f: impl FnOnce(&SceneInfo, &mut ViewState, &mut Playback) -> R,
    ) -> (R, Vec<String>) {
        let r = f(&self.scene, &mut self.state, &mut self.playback);
        let mut notes = self.state.clamp(&self.scene);
        notes.extend(self.playback.clamp());
        (r, notes)
    }

    /// The 3D view's rectangle in the last frame (points).
    pub fn view_rect(&self) -> Rect {
        self.view_rect
    }

    /// The 3D view's size in the last frame (physical px).
    pub fn view_px(&self) -> [u32; 2] {
        self.view_px
    }

    /// The selected free slice.
    pub fn selection(&self) -> Option<usize> {
        self.selection
    }

    /// What the pointer is over (last frame).
    pub fn hover(&self) -> Option<Hit> {
        self.hover
    }

    /// The hover / drag highlight as drawn (world km, true scale): the face or
    /// slice outline displaced by the relief ([`interact::shown_outline`]).
    pub fn highlight_outline_km(&self, state: &ViewState) -> Option<Vec<DVec3>> {
        let owner = match self.drag.as_ref().map(|d| d.mode) {
            Some(DragMode::Face { face, .. }) => Some(Owner::Face(face)),
            Some(DragMode::Slice { n, .. }) => Some(Owner::Slice(n)),
            Some(_) => None,
            None => return self.hover.map(|h| interact::shown_outline(self.scene(), &h.outline)),
        };
        let outline = owner.and_then(|o| {
            interact::planes(self.scene(), state, self.view_px)
                .into_iter()
                .find(|p| p.owner == o)
                .map(|p| p.outline)
        });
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

    /// The screen position (points) of a world point in the last frame's view.
    pub fn screen_of(&self, camera: &Camera, p: DVec3) -> Pos2 {
        let (px, _) = camera.project(self.view_px, p.to_array());
        self.view_rect.min
            + Vec2::new(px[0] as f32 + 0.5, px[1] as f32 + 0.5) / self.pixels_per_point
    }

    fn scene(&self) -> &SceneInfo {
        &self.scene
    }

    /// Queues an edit of the state for this frame's update.
    pub(crate) fn push(
        &mut self,
        f: impl FnOnce(&SceneInfo, &mut ViewState) -> Option<String> + 'static,
    ) {
        self.out.push(Box::new(move |sc, s, _| f(sc, s)));
    }

    /// Queues an edit of the state and playback for this frame's update.
    pub(crate) fn push_play(
        &mut self,
        f: impl FnOnce(&SceneInfo, &mut ViewState, &mut Playback) -> Option<String> + 'static,
    ) {
        self.out.push(Box::new(f));
    }

    /// Draws one frame (egui 0.38: `App::ui(ui)`), turning input into edits of the state.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        // Tick at the 3D view's size of the last frame (unknown before the first).
        let ticked = self.view_px[0] > 0 && self.view_px[1] > 0;
        if ticked {
            let t0 = Instant::now();
            self.engine.tick(&mut self.state, &mut self.playback, self.view_px, t0);
            self.tick_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
        let state = self.state.clone();
        let playback = self.playback;
        let stats = self.engine.stats();
        self.fps.observe(stats.frame.presented);
        self.keyboard(ui.ctx(), &state);

        egui::Panel::top("svs_top").show(ui, |ui| self.top_bar(ui));
        egui::Panel::left("svs_side").resizable(true).default_size(280.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui, &state, &stats));
        });
        egui::Panel::bottom("svs_time").show(ui, |ui| self.time_bar(ui, &state, &playback));
        egui::Panel::bottom("svs_plot")
            .resizable(true)
            .default_size(120.0)
            .show(ui, |ui| self.plot(ui, &state));
        egui::CentralPanel::no_frame().show(ui, |ui| self.view(ui, &state, &stats));
        let edited = self.flush();
        if !ticked || edited || self.engine.wants_tick(&self.playback, Instant::now()) {
            ui.ctx().request_repaint();
        }
    }

    /// Applies this frame's edits and clamps; the last note goes to the status line.
    /// Returns whether there were any.
    fn flush(&mut self) -> bool {
        let mut edits = std::mem::take(&mut self.out);
        edits.extend(self.drag_edit.take());
        if edits.is_empty() {
            return false;
        }
        let ((mut notes, n_slices), clamp_notes) = self.update(|scene, s, p| {
            let notes: Vec<String> = edits.into_iter().filter_map(|e| e(scene, s, p)).collect();
            (notes, s.slices.len())
        });
        notes.extend(clamp_notes);
        self.message = notes.pop();
        if let Some(m) = self.place_note.take() {
            self.message = Some(m);
        }
        if std::mem::take(&mut self.select_added) {
            self.selection = n_slices.checked_sub(1);
        }
        true
    }

    // -----------------------------------------------------------------------------------
    // keyboard
    // -----------------------------------------------------------------------------------

    fn keyboard(&mut self, ctx: &egui::Context, state: &ViewState) {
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
                Key::Space => self.push_play(|sc, s, p| p.toggle(sc, s)),
                Key::ArrowLeft | Key::ArrowRight => {
                    let d = if shift { 10 } else { 1 };
                    let d = if k == Key::ArrowLeft { -d } else { d };
                    self.push_play(move |sc, s, p| p.step_frames(sc, s, d));
                }
                Key::Home => self.push(|sc, s| {
                    s.set_frame(sc, 0);
                    None
                }),
                Key::End => self.push(move |sc, s| {
                    s.set_frame(sc, nt - 1);
                    None
                }),
                Key::M => self.camera_preset(CameraPreset::Map),
                Key::R => self.push(|_, s| {
                    s.reset_cuts();
                    None
                }),
                Key::F => self.push(|sc, s| {
                    s.frame_all(sc);
                    None
                }),
                Key::Num1 => self.camera_preset(CameraPreset::AlongNorth),
                Key::Num2 => self.camera_preset(CameraPreset::AlongEast),
                Key::Num3 => self.camera_preset(CameraPreset::Down),
                Key::Delete => self.delete_selected(state),
                Key::Escape => self.selection = None,
                _ => {}
            }
        }
    }

    fn delete_selected(&mut self, state: &ViewState) {
        if let Some(n) = self.selection.take()
            && n < state.slices.len()
        {
            self.remove_slice(n);
        }
    }

    /// Removes slice `n`.
    pub(crate) fn remove_slice(&mut self, n: usize) {
        if self.selection == Some(n) {
            self.selection = None;
        }
        self.push(move |_, s| {
            if n < s.slices.len() {
                s.slices.remove(n);
            }
            None
        });
    }

    /// Queues a camera preset (and frames the domain from its direction): the same
    /// named views as the state's `"view"` key (map view: orthographic, map north up).
    pub(crate) fn camera_preset(&mut self, preset: CameraPreset) {
        let view = match preset {
            CameraPreset::Default => ViewPreset::Default,
            CameraPreset::Map => ViewPreset::Map,
            CameraPreset::AlongNorth => ViewPreset::Y,
            CameraPreset::AlongEast => ViewPreset::X,
            CameraPreset::Down => ViewPreset::Z,
        };
        self.push(move |sc, s| {
            s.set_view(sc, view);
            None
        });
    }

    // -----------------------------------------------------------------------------------
    // the 3D view
    // -----------------------------------------------------------------------------------

    fn view(&mut self, ui: &mut egui::Ui, state: &ViewState, stats: &Stats) {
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
        let painter = ui.painter_at(rect);
        // Until the first frame is presented the view says what it is doing instead
        // of staying blank.
        let presented = stats.frame.presented > 0;
        match self.view_texture.as_mut().and_then(|v| v.id(&self.engine)).filter(|_| presented) {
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
        // The time label is amber while the frame shown is not yet the state's.
        let loading = presented && stats.frame.frame != state.frame(self.scene());
        crate::render::overlay::paint_with(
            &painter,
            rect,
            self.scene(),
            &self.opts.luts,
            state,
            loading,
            &self.opts.extras,
        );
        self.interact(&ctx, &resp, state);
        self.decorate(&painter, state);
    }

    /// "name (town)" of the visible place marker within 8 points of `pos`.
    fn place_under(&self, scene: &SceneInfo, state: &ViewState, pos: Pos2) -> Option<String> {
        let px = (pos - self.view_rect.min) * self.pixels_per_point;
        let ppp = f64::from(self.pixels_per_point);
        let at = [f64::from(px.x) - 0.5, f64::from(px.y) - 0.5];
        crate::render::context::place_at_px(
            scene,
            state,
            &state.camera,
            self.view_px,
            at,
            8.0 * ppp,
        )
        .map(|p| format!("{} ({})", p.name, p.kind.name()))
    }

    fn ray_at(&self, camera: &Camera, pos: Pos2) -> crate::camera::Ray {
        let p = (pos - self.view_rect.min) * self.pixels_per_point;
        camera.ray_through_pixel(self.view_px, [f64::from(p.x) - 0.5, f64::from(p.y) - 0.5])
    }

    fn interact(&mut self, ctx: &egui::Context, resp: &egui::Response, state: &ViewState) {
        let scene_arc = self.scene.clone();
        let scene = &*scene_arc;
        let (hover_pos, press_origin, pointer, shift) = ctx.input(|i| {
            (
                i.pointer.hover_pos(),
                i.pointer.press_origin(),
                i.pointer.interact_pos(),
                i.modifiers.shift,
            )
        });

        // Hover (not while dragging).
        if self.drag.is_none() {
            self.hover = if resp.hovered() {
                hover_pos.and_then(|p| {
                    interact::hit_test(scene, state, self.view_px, &self.ray_at(&state.camera, p))
                })
            } else {
                None
            };
            self.readout = self.hover.map(|h| self.describe(scene, state, &h));
            // A town or station marker under the pointer names itself.
            if resp.hovered()
                && let Some(name) = hover_pos.and_then(|p| self.place_under(scene, state, p))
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
                self.push(move |_, s| {
                    s.camera.target_km = target_km;
                    s.camera.distance_km = distance_km;
                    s.camera.projection = projection;
                    None
                });
            }
        }

        // Drag start.
        if resp.drag_started()
            && let Some(origin) = press_origin
        {
            let primary = resp.drag_started_by(egui::PointerButton::Primary);
            let hit =
                interact::hit_test(scene, state, self.view_px, &self.ray_at(&state.camera, origin));
            let mode = match hit {
                Some(h) if primary && !shift => match h.target {
                    Target::Face(face) => DragMode::Face { face, grab: h.point_km },
                    Target::Slice(n) => {
                        let a = state.slices.get(n).and_then(|s| s.axis_km()).map(|(a, _)| a);
                        match a.map(interact::slice_normal) {
                            Some((normal, axis)) => {
                                self.selection = Some(n);
                                DragMode::Slice { n, grab: h.point_km, normal, axis }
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
                    self.drag_edit = Some(Box::new(move |_, s, _| {
                        s.camera.yaw_deg = yaw;
                        s.camera.pitch_deg = pitch;
                        None
                    }));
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
                    self.drag_edit = Some(Box::new(move |_, s, _| {
                        s.camera.target_km = target;
                        None
                    }));
                }
                DragMode::Face { face, grab } => {
                    let ray = self.ray_at(&drag.camera, p);
                    let n = face.outward_normal();
                    if let Some(s) = interact::drag_along(&drag.camera, &ray, *grab, n) {
                        let axis = face.axis();
                        // The cut is an index-space position.
                        let km = interact::user_position_of(
                            axis,
                            interact::flat_point(&self.scene, *grab + n * s),
                        );
                        let (cut_axis, side) = face.cut();
                        self.drag_edit =
                            Some(Box::new(move |sc, s, _| s.set_cut(sc, cut_axis, side, km)));
                        self.readout = Some(format!(
                            "{}: {km:.2} km {}",
                            face.label(),
                            interact::axis_meaning(face.axis())
                        ));
                    }
                }
                DragMode::Slice { n, grab, normal, axis } => {
                    let ray = self.ray_at(&drag.camera, p);
                    if let Some(s) = interact::drag_along(&drag.camera, &ray, *grab, *normal) {
                        let a = axis;
                        let km = interact::user_position_of(
                            *a,
                            interact::flat_point(&self.scene, *grab + *normal * s),
                        );
                        let n = *n;
                        self.drag_edit = Some(Box::new(move |sc, s, _| s.move_slice(sc, n, km)));
                        self.readout = Some(format!(
                            "slice {}: {km:.2} km {}",
                            n + 1,
                            interact::axis_meaning(*a)
                        ));
                    }
                }
            }
            self.drag = Some(drag);
        }
        if resp.drag_stopped() {
            self.drag = None;
        }

        // Clicking a town or station marker shows its name in the status line.
        if resp.clicked_by(egui::PointerButton::Primary)
            && let Some(name) = hover_pos.and_then(|p| self.place_under(scene, state, p))
        {
            self.message = Some(name.clone());
            self.place_note = Some(name);
        }
        // Clicks.
        if resp.double_clicked() {
            if let Some(Hit { target: Target::Face(face), .. }) = self.hover {
                let (axis, side) = face.cut();
                let a = face.axis().index();
                let last = scene.grid.shape[a].saturating_sub(1) as u32;
                let index = if face.is_hi() { last } else { 0 };
                self.push(move |sc, s| s.set_cut_index(sc, axis, side, index));
            }
        } else if resp.clicked_by(egui::PointerButton::Primary)
            && let Some(hit) = self.hover
        {
            if shift {
                if let Target::Face(face) = hit.target {
                    let p = hit.point_km;
                    let axis = face.axis();
                    let km = match axis {
                        Axis::X => p.y,
                        Axis::Y => p.x,
                        Axis::Z => -p.z,
                    };
                    self.select_added = true;
                    self.push(move |sc, s| s.add_slice(sc, axis, km));
                }
            } else if let Target::Slice(n) = hit.target {
                self.selection = Some(n);
            }
        }
    }

    fn describe(&self, scene: &SceneInfo, state: &ViewState, h: &Hit) -> String {
        match h.target {
            Target::Face(face) => format!(
                "{}: {:.2} km {}",
                face.label(),
                interact::face_position_km(scene, state, face),
                interact::axis_meaning(face.axis())
            ),
            Target::Slice(n) => {
                let label = state.slices.get(n).and_then(|s| {
                    let (axis, index) = s.axis_index(scene)?;
                    Some(s.label.clone().unwrap_or_else(|| {
                        crate::render::overlay::slice_label(scene, n + 1, axis, index)
                    }))
                });
                label.unwrap_or_else(|| format!("slice {}", n + 1))
            }
        }
    }

    fn decorate(&self, painter: &egui::Painter, state: &ViewState) {
        let cam = &state.camera;
        // Hover / drag highlight, following the relief.
        if let Some(c) = self.highlight_outline_km(state) {
            let pts: Vec<Pos2> = c.iter().map(|p| self.screen_of(cam, *p)).collect();
            painter.add(egui::Shape::closed_line(
                pts,
                Stroke::new(2.5, Color32::from_rgb(255, 214, 10)),
            ));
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
pub(crate) enum CameraPreset {
    /// The initial camera.
    Default,
    /// Straight down, map north up.
    Map,
    /// Horizontal, looking along grid north (from the south).
    AlongNorth,
    /// Horizontal, looking along grid east (from the west).
    AlongEast,
    /// Straight down, grid north up.
    Down,
}

/// The loading state of the 3D view (before the first frame): the store's name, a
/// line of text and a turning arc.
pub(crate) fn paint_loading(painter: &egui::Painter, rect: Rect, title: &str, time_s: f64) {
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
