//! The panels around the 3D view: top bar,
//! side panel (layers, display, cuts, slices, camera, status), the moment-rate plot
//! with its time cursor and the time bar.

use crate::engine::Stats;
use crate::faces::Face;
use crate::gui::interact;
use crate::gui::{CameraPreset, Gui};
use crate::state::{LAYER_TABLE, LayerGroup, Layers, Playback, SliceLayer, ViewState};
use egui::{Color32, RichText};
use std::time::Instant;

/// Presented frames per second, from `FrameStats::presented` over the last second.
#[derive(Debug, Default)]
pub(crate) struct FpsMeter {
    window: std::collections::VecDeque<(Instant, u64)>,
}

impl FpsMeter {
    pub(crate) fn observe(&mut self, presented: u64) {
        let now = Instant::now();
        if self.window.back().is_none_or(|b| b.1 != presented) {
            self.window.push_back((now, presented));
        }
        while self.window.len() > 2
            && self.window.front().is_some_and(|f| now.duration_since(f.0).as_secs_f64() > 1.0)
        {
            self.window.pop_front();
        }
    }

    pub(crate) fn fps(&self) -> f64 {
        match (self.window.front(), self.window.back()) {
            (Some(a), Some(b)) if b.0 > a.0 => {
                (b.1 - a.1) as f64 / b.0.duration_since(a.0).as_secs_f64().max(1e-3)
            }
            _ => 0.0,
        }
    }
}

/// The moment-rate curve as plot points.
pub(crate) struct PlotCache {
    points: Vec<[f64; 2]>,
    m0_nm: f64,
}

fn log_drag(value: &mut f64, lo: f64, hi: f64) -> egui::Slider<'_> {
    egui::Slider::new(value, lo..=hi).logarithmic(true)
}

impl Gui {
    pub(crate) fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong(&self.opts.title);
            if let Some(b) = self.opts.extras.envelope_badge() {
                ui.label(RichText::new(b).color(Color32::from_rgb(255, 191, 0)));
            }
            if let Some(m) = &self.message {
                ui.separator();
                ui.label(RichText::new(m).color(Color32::from_rgb(255, 200, 120)));
            }
        });
    }

    pub(crate) fn side_panel(&mut self, ui: &mut egui::Ui, state: &ViewState, stats: &Stats) {
        let scene_arc = self.scene.clone();
        let scene = &*scene_arc;

        egui::CollapsingHeader::new("Layers").default_open(true).show(ui, |ui| {
            let fl = state.display.face_layer;
            let relief = scene.topography.is_some();
            let mut wave = matches!(fl, SliceLayer::Wave | SliceLayer::WaveOverVs { .. });
            let mut vs = matches!(fl, SliceLayer::Vs | SliceLayer::WaveOverVs { .. });
            if let SliceLayer::WaveOverVs { wave_opacity } = fl {
                self.face_opacity = wave_opacity;
            }
            let (w0, v0) = (wave, vs);
            ui.checkbox(&mut wave, "wavefield");
            ui.horizontal(|ui| {
                ui.checkbox(&mut vs, "Vs overlay");
                if wave && vs {
                    let mut o = self.face_opacity;
                    if ui.add(egui::Slider::new(&mut o, 0.0..=1.0).text("wave opacity")).changed() {
                        self.face_opacity = o;
                        self.set_face_layer(true, true, o);
                    }
                }
            });
            if (wave, vs) != (w0, v0) {
                if !wave && !vs && relief {
                    // Nothing ticked on a curvilinear store shows the bare relief.
                    self.push(|_, s| {
                        s.display.face_layer = SliceLayer::Relief;
                        None
                    });
                } else {
                    // Unticking the only layer shown switches to the other.
                    let (wave, vs) = if !wave && !vs { (!w0, !v0) } else { (wave, vs) };
                    self.set_face_layer(wave, vs, self.face_opacity);
                }
            }
            if relief {
                // Hill-shading strength (display field `relief_shading`).
                let mut r = state.display.relief_shading;
                if ui.add(egui::Slider::new(&mut r, 0.0..=1.0).text("relief shading")).changed() {
                    self.push(move |_, s| {
                        s.display.relief_shading = r;
                        None
                    });
                }
            }
            ui.horizontal_wrapped(|ui| self.layer_toggles(ui, &state.layers, LayerGroup::Scene));
        });

        // Geographic context layers and the label density.
        if scene.context.is_some() {
            egui::CollapsingHeader::new("Context").default_open(true).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    self.layer_toggles(ui, &state.layers, LayerGroup::Context)
                });
                let mut d = state.display.label_density;
                if ui.add(egui::Slider::new(&mut d, 0.0..=2.0).text("label density")).changed() {
                    self.push(move |_, s| {
                        s.display.label_density = d;
                        None
                    });
                }
            });
        }

        egui::CollapsingHeader::new("Display").default_open(true).show(ui, |ui| {
            let d = &state.display;
            let (wave, _) = crate::render::wave_normalisers(scene, state);
            let mut vmax = wave.vmax;
            if ui.add(log_drag(&mut vmax, 1e-6, 100.0).text("vmax (m/s)")).changed() {
                self.push(move |_, s| {
                    s.display.vmax = Some(vmax);
                    None
                });
            }
            let mut decades = d.decades.unwrap_or(2.0);
            if ui.add(egui::Slider::new(&mut decades, 0.5..=6.0).text("decades")).changed() {
                self.push(move |_, s| {
                    s.display.decades = Some(decades);
                    None
                });
            }
            let mut own = d.surface_own_range;
            if ui.checkbox(&mut own, "surface own range").changed() {
                self.push(move |_, s| {
                    s.display.surface_own_range = own;
                    None
                });
            }
            if ui.button("reset display").clicked() {
                self.push(|_, s| {
                    s.reset_display();
                    None
                });
            }
        });

        egui::CollapsingHeader::new("Cuts").default_open(true).show(ui, |ui| {
            egui::Grid::new("cuts").num_columns(2).show(ui, |ui| {
                for face in Face::ALL {
                    let mut km = interact::face_position_km(scene, state, face);
                    ui.label(format!("{} ({})", face.label(), interact::axis_meaning(face.axis())));
                    let speed = scene.grid.h_m[face.axis().index()] / 1000.0 / 4.0;
                    if ui
                        .add(
                            egui::DragValue::new(&mut km)
                                .speed(speed)
                                .suffix(" km")
                                .max_decimals(2),
                        )
                        .changed()
                    {
                        let (axis, side) = face.cut();
                        self.push(move |sc, s| s.set_cut(sc, axis, side, km));
                    }
                    ui.end_row();
                }
            });
            if ui.button("reset cuts (r)").clicked() {
                self.push(|_, s| {
                    s.reset_cuts();
                    None
                });
            }
        });

        egui::CollapsingHeader::new(format!("Slices ({})", state.slices.len()))
            .default_open(true)
            .show(ui, |ui| {
                if state.slices.is_empty() {
                    ui.weak("Shift+click a face to add one");
                }
                for (n, s) in state.slices.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let mut vis = s.visible;
                        if ui.checkbox(&mut vis, "").changed() {
                            self.push(move |_, s| {
                                if let Some(x) = s.slices.get_mut(n) {
                                    x.visible = vis;
                                }
                                None
                            });
                        }
                        let name = s.label.clone().unwrap_or_else(|| format!("slice {}", n + 1));
                        if ui.selectable_label(self.selection == Some(n), name).clicked() {
                            self.selection = Some(n);
                        }
                        if let Some((axis, km0)) = s.axis_km() {
                            let mut km = km0;
                            let speed = scene.grid.h_m[axis.index()] / 1000.0 / 4.0;
                            if ui
                                .add(
                                    egui::DragValue::new(&mut km)
                                        .speed(speed)
                                        .suffix(" km")
                                        .max_decimals(2),
                                )
                                .on_hover_text(interact::axis_meaning(axis))
                                .changed()
                            {
                                self.push(move |sc, s| s.move_slice(sc, n, km));
                            }
                        }
                        if ui.small_button("✕").clicked() {
                            self.remove_slice(n);
                        }
                    });
                }
            });

        egui::CollapsingHeader::new("Camera").default_open(true).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (name, p) in [
                    ("default", CameraPreset::Default),
                    ("map (m)", CameraPreset::Map),
                    ("along N (1)", CameraPreset::AlongNorth),
                    ("along E (2)", CameraPreset::AlongEast),
                    ("down (3)", CameraPreset::Down),
                ] {
                    if ui.button(name).clicked() {
                        self.camera_preset(p);
                    }
                }
                if ui.button("frame all (f)").clicked() {
                    self.push(|sc, s| {
                        s.frame_all(sc);
                        None
                    });
                }
            });
            let mut ve = state.camera.vertical_exaggeration;
            if ui.add(log_drag(&mut ve, 0.5, 20.0).text("vertical exaggeration")).changed() {
                self.push(move |_, s| {
                    s.camera.vertical_exaggeration = ve;
                    None
                });
            }
        });

        egui::CollapsingHeader::new("View state").default_open(true).show(ui, |ui| {
            // The 3D view's size, so `svs render --size` can match its aspect.
            let [w, h] = self.view_px;
            ui.label(format!("3D view: {w} × {h} px"));
            if ui
                .button("Copy view state")
                .on_hover_text("the clamped state as JSON, for `svs render --state`")
                .clicked()
            {
                ui.ctx().copy_text(view_state_json(state));
                self.message = Some("view state copied".into());
            }
        });

        egui::CollapsingHeader::new("Status").default_open(true).show(ui, |ui| {
            let fs = &stats.frame;
            let levels: Vec<String> = fs
                .levels
                .iter()
                .map(|l| match l.shown {
                    Some(s) if s == l.level => format!("{} L{}", l.plane, l.level),
                    Some(s) => format!("{} L{s}→{}", l.plane, l.level),
                    None => format!("{} –→L{}", l.plane, l.level),
                })
                .collect();
            ui.label(self.scene().resolution_note());
            ui.label(format!("levels: {}", levels.join(", ")));
            ui.label(format!(
                "decode {:.1} ms · upload {:.1} ms · render {:.1} ms · tick {:.1} ms",
                fs.decode_ms, fs.upload_ms, fs.render_ms, self.tick_ms
            ));
            ui.label(format!(
                "{:.1} frames/s · shown frame {} {}",
                self.fps.fps(),
                fs.frame,
                if stats.data_limited { "· data-limited" } else { "" }
            ));
            ui.label(format!(
                "RAM {:.0} MB · VRAM {:.0} MB · {} decodes pending",
                stats.ram_bytes as f64 / 1e6,
                stats.vram_bytes as f64 / 1e6,
                stats.pending_decodes
            ));
            if let Some(g) = self.engine.gpu() {
                ui.weak(format!("{} ({})", g.info.adapter, g.info.backend));
            }
        });
    }

    /// A checkbox per layer of `group`.
    fn layer_toggles(&mut self, ui: &mut egui::Ui, layers: &Layers, group: LayerGroup) {
        for row in LAYER_TABLE.iter().filter(|r| r.group == group) {
            let mut on = (row.get)(layers);
            if ui.checkbox(&mut on, row.label).changed() {
                let set = row.set;
                self.push(move |_, s| {
                    set(&mut s.layers, on);
                    None
                });
            }
        }
    }

    pub(crate) fn time_bar(&mut self, ui: &mut egui::Ui, state: &ViewState, t: &Playback) {
        let scene_arc = self.scene.clone();
        let scene = &*scene_arc;
        let nt = scene.nt().max(1) as u32;
        let frame0 = state.frame(scene);
        ui.horizontal(|ui| {
            if ui.button("⏮").on_hover_text("first frame (Home)").clicked() {
                self.set_frame(0);
            }
            if ui.button("◀").on_hover_text("step −1 (←)").clicked() {
                self.push_play(|sc, s, p| p.step_frames(sc, s, -1));
            }
            let play = if t.playing { "⏸" } else { "▶" };
            if ui.button(play).on_hover_text("play/pause (space)").clicked() {
                self.push_play(|sc, s, p| p.toggle(sc, s));
            }
            if ui.button("▶|").on_hover_text("step +1 (→)").clicked() {
                self.push_play(|sc, s, p| p.step_frames(sc, s, 1));
            }
            if ui.button("⏭").on_hover_text("last frame (End)").clicked() {
                self.set_frame(nt - 1);
            }
            let dir = if t.direction >= 0 { "→ forward" } else { "← backward" };
            if ui.button(dir).clicked() {
                let direction = if t.direction >= 0 { -1 } else { 1 };
                self.push_play(move |_, _, p| {
                    p.direction = direction;
                    None
                });
            }
            let mut speed = t.speed;
            if ui
                .add(egui::Slider::new(&mut speed, 0.05..=8.0).logarithmic(true).prefix("×"))
                .changed()
            {
                self.push_play(move |_, _, p| {
                    p.speed = speed;
                    None
                });
            }
            let mut looping = t.looping;
            if ui.checkbox(&mut looping, "loop").changed() {
                self.push_play(move |_, _, p| {
                    p.looping = looping;
                    None
                });
            }
            if let Some(b) = self.opts.extras.envelope_badge() {
                ui.label(RichText::new(b).color(Color32::from_rgb(255, 191, 0)));
            }
            ui.label(format!("t = {:.2} s ({}/{})", state.time_s, frame0, nt - 1));
            let mut frame = frame0;
            let w = ui.available_width().max(100.0);
            ui.spacing_mut().slider_width = w - 20.0;
            if ui.add(egui::Slider::new(&mut frame, 0..=nt - 1).show_value(false)).changed() {
                self.set_frame(frame);
            }
        });
    }

    pub(crate) fn plot(&mut self, ui: &mut egui::Ui, state: &ViewState) {
        if self.plot_cache.is_none() {
            self.plot_cache = self.engine.store().rupture().map(|r| PlotCache {
                points: r.moment_time_s.iter().zip(&r.moment_rate).map(|(t, r)| [*t, *r]).collect(),
                m0_nm: r.m0_sw4_nm,
            });
        }
        let Some(cache) = &self.plot_cache else {
            ui.centered_and_justified(|ui| ui.weak("no rupture in this store: no moment rate"));
            return;
        };
        let points = cache.points.clone();
        let name = format!("moment rate, M0 {:.2e} N m", cache.m0_nm);
        let time_s = state.time_s;
        let resp = egui_plot::Plot::new("svs_moment_rate")
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .allow_double_click_reset(false)
            .x_axis_label("t (s)")
            .show(ui, |p| {
                p.line(egui_plot::Line::new(name, points));
                p.vline(egui_plot::VLine::new("t", time_s).color(Color32::from_rgb(255, 214, 10)));
            });
        self.plot_transform = Some(resp.transform);
        let r = &resp.response;
        if (r.clicked() || r.dragged())
            && let Some(pos) = r.interact_pointer_pos()
        {
            let t = resp.transform.value_from_position(pos).x;
            let scene = &*self.scene;
            let frame = crate::state::frame_of_time(scene, t).map_or(0, |s| s.index);
            if frame != state.frame(scene) {
                self.drag_edit = Some(Box::new(move |sc, s, _| {
                    s.set_frame(sc, frame);
                    None
                }));
            }
        }
    }
}

impl Gui {
    /// Sets the faces' layer from the two checkboxes.
    fn set_face_layer(&mut self, wave: bool, vs: bool, opacity: f32) {
        let layer = match (wave, vs) {
            (true, true) => SliceLayer::WaveOverVs { wave_opacity: opacity.clamp(0.0, 1.0) },
            (false, true) => SliceLayer::Vs,
            _ => SliceLayer::Wave,
        };
        self.push(move |_, s| {
            s.display.face_layer = layer;
            None
        });
    }

    fn set_frame(&mut self, frame: u32) {
        self.push(move |sc, s| {
            s.set_frame(sc, frame);
            None
        });
    }
}

/// What "Copy view state" copies: the (clamped, canonical) state as pretty JSON.
pub fn view_state_json(state: &ViewState) -> String {
    serde_json::to_string_pretty(state).expect("the view state serialises")
}
