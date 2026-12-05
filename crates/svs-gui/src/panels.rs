//! The panels around the 3D view (DESIGN.md §17.1 revised by §26, §27, §30): top bar,
//! side panel (layers, display, cuts, slices, picks, camera, status), the moment-rate plot
//! with its time cursor and the time bar.

use crate::interact::{self, Face};
use crate::{CameraPreset, Gui, Selection};
use egui::{Color32, RichText};
use std::sync::Arc;
use std::time::Instant;
use svs_session::{
    CameraPatch, Command, DisplayPatch, LayersPatch, MomentCurve, MomentRate, Origin, SliceLayer,
    SlicePosition, Snapshot, Status,
};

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
    curve: MomentCurve,
    rate: Arc<MomentRate>,
    points: Vec<[f64; 2]>,
}

fn log_drag(value: &mut f64, lo: f64, hi: f64) -> egui::Slider<'_> {
    egui::Slider::new(value, lo..=hi).logarithmic(true)
}

impl Gui {
    pub(crate) fn top_bar(&mut self, ui: &mut egui::Ui, snap: &Snapshot) {
        ui.horizontal(|ui| {
            ui.strong(&self.opts.title);
            if let Some(b) = self.opts.extras.envelope_badge() {
                ui.label(RichText::new(b).color(Color32::from_rgb(255, 191, 0)));
            }
            // WP-TOPO2: an older store without `/grid/layer_weight` draws its relief with
            // the linear fallback; say so.
            if let Some(t) = self.scene().topography.as_deref()
                && t.layer_weight_fallback
            {
                ui.label(
                    RichText::new(crate::relief_note(self.scene()).unwrap_or_default())
                        .color(Color32::from_rgb(255, 191, 0)),
                )
                .on_hover_text(
                    "the store has no /grid/layer_weight (older conversion): the relief's \
                         layer weights are linear in depth",
                );
            }
            ui.separator();
            ui.label(format!("revision {}", snap.revision));
            if let Origin::Api { client } = &snap.last_origin {
                ui.label(RichText::new(format!("● agent: {client}")).color(Color32::LIGHT_GREEN));
            }
            if let Some(m) = &self.message {
                ui.separator();
                ui.label(RichText::new(m).color(Color32::from_rgb(255, 200, 120)));
            }
        });
    }

    pub(crate) fn side_panel(&mut self, ui: &mut egui::Ui, snap: &Snapshot, status: &Status) {
        let state = &snap.state;
        let scene = self.session.scene().clone();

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
                        self.out.push(face_layer(true, true, o));
                    }
                }
            });
            if (wave, vs) != (w0, v0) {
                if !wave && !vs && relief {
                    // WP-TOPO: nothing ticked on a curvilinear store shows the bare relief.
                    self.out.push(Command::SetDisplay {
                        display: DisplayPatch {
                            face_layer: Some(SliceLayer::Relief),
                            ..Default::default()
                        },
                    });
                } else {
                    // Unticking the only layer shown switches to the other.
                    let (wave, vs) = if !wave && !vs { (!w0, !v0) } else { (wave, vs) };
                    self.out.push(face_layer(wave, vs, self.face_opacity));
                }
            }
            if relief {
                // WP-TOPO: hill-shading strength (display field `relief_shading`).
                let mut r = state.display.relief_shading;
                if ui.add(egui::Slider::new(&mut r, 0.0..=1.0).text("relief shading")).changed() {
                    self.out.push(Command::SetDisplay {
                        display: DisplayPatch { relief_shading: Some(r), ..Default::default() },
                    });
                }
            }
            let l = &state.layers;
            let mut patch = LayersPatch::default();
            let mut any = false;
            let mut toggle = |ui: &mut egui::Ui, v: bool, name: &str, set: &mut Option<bool>| {
                let mut x = v;
                if ui.checkbox(&mut x, name).changed() {
                    *set = Some(x);
                    any = true;
                }
            };
            ui.horizontal_wrapped(|ui| {
                toggle(ui, l.rupture, "rupture", &mut patch.rupture);
                toggle(ui, l.hypocentre, "hypocentre", &mut patch.hypocentre);
                toggle(ui, l.isochrones, "isochrones", &mut patch.isochrones);
                toggle(ui, l.surface, "surface", &mut patch.surface);
                toggle(ui, l.domain_box, "box", &mut patch.domain_box);
                toggle(ui, l.pick_markers, "picks", &mut patch.pick_markers);
                toggle(ui, l.compass, "compass", &mut patch.compass);
                toggle(ui, l.colour_bar, "colour bar", &mut patch.colour_bar);
                toggle(ui, l.labels, "labels", &mut patch.labels);
            });
            if any {
                self.out.push(Command::SetLayers { layers: patch });
            }
        });

        // WP-CTX2: geographic context layers and the label density.
        if scene.context.is_some() {
            egui::CollapsingHeader::new("Context").default_open(true).show(ui, |ui| {
                let l = &state.layers;
                let mut patch = LayersPatch::default();
                let mut any = false;
                let mut toggle =
                    |ui: &mut egui::Ui, v: bool, name: &str, set: &mut Option<bool>| {
                        let mut x = v;
                        if ui.checkbox(&mut x, name).changed() {
                            *set = Some(x);
                            any = true;
                        }
                    };
                ui.horizontal_wrapped(|ui| {
                    toggle(ui, l.towns, "towns", &mut patch.towns);
                    toggle(ui, l.stations, "stations", &mut patch.stations);
                    toggle(ui, l.lakes, "lakes", &mut patch.lakes);
                    toggle(ui, l.coast, "coast", &mut patch.coast);
                    toggle(ui, l.rivers, "rivers", &mut patch.rivers);
                    toggle(ui, l.roads, "roads", &mut patch.roads);
                    toggle(ui, l.basins, "basins", &mut patch.basins);
                    toggle(ui, l.grid_outlines, "grid outlines", &mut patch.grid_outlines);
                });
                if any {
                    self.out.push(Command::SetLayers { layers: patch });
                }
                let mut d = state.display.label_density;
                if ui.add(egui::Slider::new(&mut d, 0.0..=2.0).text("label density")).changed() {
                    self.out.push(Command::SetDisplay {
                        display: DisplayPatch { label_density: Some(d), ..Default::default() },
                    });
                }
            });
        }

        egui::CollapsingHeader::new("Display").default_open(true).show(ui, |ui| {
            let d = &state.display;
            let (wave, _) = svs_render::wave_normalisers(&scene, state);
            let mut vmax = wave.vmax;
            if ui.add(log_drag(&mut vmax, 1e-6, 100.0).text("vmax (m/s)")).changed() {
                self.out.push(Command::SetDisplay {
                    display: DisplayPatch { vmax: Some(Some(vmax)), ..Default::default() },
                });
            }
            let mut decades = d.decades.unwrap_or(2.0);
            if ui.add(egui::Slider::new(&mut decades, 0.5..=6.0).text("decades")).changed() {
                self.out.push(Command::SetDisplay {
                    display: DisplayPatch { decades: Some(Some(decades)), ..Default::default() },
                });
            }
            let mut own = d.surface_own_range;
            if ui.checkbox(&mut own, "surface own range").changed() {
                self.out.push(Command::SetDisplay {
                    display: DisplayPatch { surface_own_range: Some(own), ..Default::default() },
                });
            }
            if ui.button("reset display").clicked() {
                self.out.push(Command::ResetDisplay);
            }
        });

        egui::CollapsingHeader::new("Cuts").default_open(true).show(ui, |ui| {
            egui::Grid::new("cuts").num_columns(2).show(ui, |ui| {
                for face in Face::ALL {
                    let mut km = interact::face_position_km(&scene.grid, &state.block, face);
                    ui.label(format!("{} ({})", face.name(), face.position_meaning()));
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
                        self.out.push(Command::SetCut {
                            axis,
                            side,
                            to: SlicePosition::PositionKm(km),
                        });
                    }
                    ui.end_row();
                }
            });
            if ui.button("reset cuts (r)").clicked() {
                self.out.push(Command::ResetCuts);
            }
        });

        egui::CollapsingHeader::new(format!("Slices ({})", state.slices.len()))
            .default_open(true)
            .show(ui, |ui| {
                if state.slices.is_empty() {
                    ui.weak("Shift+click a face to add one");
                }
                for s in &state.slices {
                    ui.horizontal(|ui| {
                        let mut vis = s.visible;
                        if ui.checkbox(&mut vis, "").changed() {
                            self.out.push(Command::SetSliceVisible { id: s.id, visible: vis });
                        }
                        let name = s.label.clone().unwrap_or_else(|| format!("slice {}", s.id));
                        let sel = self.selection == Some(Selection::Slice(s.id));
                        if ui.selectable_label(sel, name).clicked() {
                            self.selection = Some(Selection::Slice(s.id));
                        }
                        if let Some((axis, index)) = svs_render::geom::axis_of(&s.orientation) {
                            let mut km = scene.grid.user_position_km(axis, index);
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
                                self.out.push(Command::MoveSlice {
                                    id: s.id,
                                    to: SlicePosition::PositionKm(km),
                                });
                            }
                        } else {
                            ui.weak("oblique");
                        }
                        if ui.small_button("✕").clicked() {
                            self.out.push(Command::RemoveSlice { id: s.id });
                        }
                    });
                }
            });

        egui::CollapsingHeader::new(format!("Picks ({})", state.picks.len()))
            .default_open(true)
            .show(ui, |ui| {
                if state.picks.is_empty() {
                    ui.weak("click a face or slice to drop one");
                }
                for p in &state.picks {
                    ui.horizontal(|ui| {
                        let c = Color32::from_rgb(p.colour[0], p.colour[1], p.colour[2]);
                        ui.label(RichText::new("■").color(c));
                        let sel = self.selection == Some(Selection::Pick(p.id));
                        if ui.selectable_label(sel, format!("{}: {}", p.id, p.label)).clicked() {
                            self.selection = Some(Selection::Pick(p.id));
                        }
                        if ui.small_button("✕").clicked() {
                            self.out.push(Command::RemovePick { id: p.id });
                        }
                    });
                }
                if !state.picks.is_empty() && ui.button("clear picks").clicked() {
                    self.out.push(Command::ClearPicks);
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
                    self.out.push(Command::FrameAll);
                }
            });
            let mut ve = state.camera.vertical_exaggeration;
            if ui.add(log_drag(&mut ve, 0.5, 20.0).text("vertical exaggeration")).changed() {
                self.out.push(Command::SetCamera {
                    camera: CameraPatch { vertical_exaggeration: Some(ve), ..Default::default() },
                });
            }
        });

        egui::CollapsingHeader::new("Status").default_open(true).show(ui, |ui| {
            let fs = &status.frame_stats;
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
                "decode {:.1} ms · upload {:.1} ms · render {:.1} ms",
                fs.decode_ms, fs.upload_ms, fs.render_ms
            ));
            ui.label(format!(
                "{:.1} frames/s · shown frame {} {}",
                self.fps.fps(),
                status.shown_frame,
                if status.playback.data_limited { "· data-limited" } else { "" }
            ));
            let m = &status.memory;
            ui.label(format!(
                "RAM {:.0}/{:.0} MB · VRAM {:.0}/{:.0} MB · {} decodes pending",
                m.ram_bytes as f64 / 1e6,
                m.ram_budget as f64 / 1e6,
                m.vram_bytes as f64 / 1e6,
                m.vram_budget as f64 / 1e6,
                status.pending.decode_jobs
            ));
            if !status.gpu.adapter.is_empty() {
                ui.weak(format!("{} ({})", status.gpu.adapter, status.gpu.backend));
            }
        });
    }

    pub(crate) fn time_bar(&mut self, ui: &mut egui::Ui, snap: &Snapshot) {
        let t = &snap.state.time;
        let nt = self.session.scene().nt().max(1) as u32;
        ui.horizontal(|ui| {
            if ui.button("⏮").on_hover_text("first frame (Home)").clicked() {
                self.out.push(Command::SetFrame { frame: 0 });
            }
            if ui.button("◀").on_hover_text("step −1 (←)").clicked() {
                self.out.push(Command::StepFrames { delta: -1 });
            }
            let play = if t.playing { "⏸" } else { "▶" };
            if ui.button(play).on_hover_text("play/pause (space)").clicked() {
                self.out.push(Command::TogglePlay);
            }
            if ui.button("▶|").on_hover_text("step +1 (→)").clicked() {
                self.out.push(Command::StepFrames { delta: 1 });
            }
            if ui.button("⏭").on_hover_text("last frame (End)").clicked() {
                self.out.push(Command::SetFrame { frame: nt - 1 });
            }
            let dir = if t.direction >= 0 { "→ forward" } else { "← backward" };
            if ui.button(dir).clicked() {
                self.out.push(Command::SetDirection {
                    direction: if t.direction >= 0 { -1 } else { 1 },
                });
            }
            let mut speed = t.speed;
            if ui
                .add(egui::Slider::new(&mut speed, 0.05..=8.0).logarithmic(true).prefix("×"))
                .changed()
            {
                self.out.push(Command::SetSpeed { speed });
            }
            let mut looping = t.looping;
            if ui.checkbox(&mut looping, "loop").changed() {
                self.out.push(Command::SetLooping { looping });
            }
            if let Some(b) = self.opts.extras.envelope_badge() {
                ui.label(RichText::new(b).color(Color32::from_rgb(255, 191, 0)));
            }
            ui.label(format!("t = {:.2} s ({}/{})", t.time_s, t.frame, nt - 1));
            let mut frame = t.frame;
            let w = ui.available_width().max(100.0);
            ui.spacing_mut().slider_width = w - 20.0;
            if ui.add(egui::Slider::new(&mut frame, 0..=nt - 1).show_value(false)).changed() {
                self.out.push(Command::SetFrame { frame });
            }
        });
    }

    pub(crate) fn plot(&mut self, ui: &mut egui::Ui, snap: &Snapshot) {
        let state = &snap.state;
        let curve = state.plot.moment_curve;
        if self.plot_cache.as_ref().is_none_or(|c| c.curve != curve) {
            self.plot_cache = self.session.moment_rate(curve).map(|rate| PlotCache {
                curve,
                points: rate.time_s.iter().zip(&rate.rate_nm_s).map(|(t, r)| [*t, *r]).collect(),
                rate,
            });
        }
        let Some(cache) = &self.plot_cache else {
            ui.centered_and_justified(|ui| ui.weak("no rupture in this store: no moment rate"));
            return;
        };
        let points = cache.points.clone();
        let name = format!("moment rate ({curve}), M0 {:.2e} N m", cache.rate.m0_nm);
        let time_s = state.time.time_s;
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
            let frame = crate::nearest_frame(self.session.scene(), t);
            if frame != state.time.frame {
                self.drag_cmd = Some(Command::SetFrame { frame });
            }
        }
    }
}

fn face_layer(wave: bool, vs: bool, opacity: f32) -> Command {
    let layer = match (wave, vs) {
        (true, true) => SliceLayer::WaveOverVs { wave_opacity: opacity.clamp(0.0, 1.0) },
        (false, true) => SliceLayer::Vs,
        _ => SliceLayer::Wave,
    };
    Command::SetDisplay { display: DisplayPatch { face_layer: Some(layer), ..Default::default() } }
}
