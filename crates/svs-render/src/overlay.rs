//! Screen-space overlays painted with egui (§15.6): colour bar, compass, time label, slice
//! labels. Shared by the GUI and the screenshot worker so both draw the same pixels.
//!
//! R4 layout (design silent): colour bar bottom-right (256 one-entry rects, 16 × 200 pt),
//! compass top-right, time top-left, slice labels at each slice's top-left corner.
//!
//! R6 changes (end-to-end review): the compass sits further in from the corner and puts
//! each label beyond its arrowhead ([`compass_layout`]); with "surface own range" on and
//! the surface shown, the colour bar carries two tick scales, "surface" on the left and
//! "volume" on the right; a Vs bar is added whenever a visible face or slice shows Vs
//! ([`colour_bars`]); an envelope store says so in the time label ([`OverlayExtras`]).

use crate::{geom, wave_normalisers};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use glam::DVec3;
use svs_core::colour::{display_spec, vs_normaliser};
use svs_core::{Luts, Normaliser, Scale, SceneInfo};
use svs_schema::LutName;
use svs_session::{Orientation, SliceLayer, Status, ViewState};

/// Which overlays to paint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayFlags {
    /// Colour bar (bottom-right).
    pub colour_bar: bool,
    /// Compass (top-right).
    pub compass: bool,
    /// Time label (top-left).
    pub time: bool,
    /// Slice labels.
    pub labels: bool,
}

/// What the overlays need to know beyond the scene and state (R6).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OverlayExtras {
    /// `Some(window_s)` for an envelope store (`time_aggregate = "max"`, §30.2): each
    /// frame is the per-node maximum over this window.
    pub envelope_window_s: Option<f64>,
}

impl OverlayExtras {
    /// The extras of a store: an envelope's window is its stored frame spacing.
    pub fn of(scene: &SceneInfo, time_aggregate: &str) -> Self {
        let t = &scene.frame_times_s;
        let dt = if t.len() >= 2 { (t[t.len() - 1] - t[0]) / (t.len() - 1) as f64 } else { 0.0 };
        OverlayExtras { envelope_window_s: (time_aggregate == "max").then_some(dt) }
    }

    /// The badge text of an envelope store ("envelope (max over 0.50 s)").
    pub fn envelope_badge(&self) -> Option<String> {
        self.envelope_window_s.map(|w| format!("envelope (max over {w:.2} s)"))
    }
}

/// Tick values of a colour bar (§15.6): log, each decade from vmin to vmax; asinh, 0, v0,
/// vmax and the decades between; linear, 5 ticks from 0. Returned with their s in [0, 1].
/// R9: unsigned only (§26.3).
pub fn colour_bar_ticks(n: &Normaliser) -> Vec<(f64, f32)> {
    let mut v: Vec<f64> = Vec::new();
    let v0 = n.vmin();
    match n.scale {
        Scale::Linear => {
            v.extend((0..5).map(|i| n.vmax * f64::from(i) / 4.0));
        }
        Scale::Log | Scale::Asinh => {
            let mut d = v0;
            while d < n.vmax * (1.0 - 1e-9) {
                v.push(d);
                d *= 10.0;
            }
            v.push(n.vmax);
            if n.scale == Scale::Asinh {
                v.push(0.0);
            }
        }
    }
    v.sort_by(f64::total_cmp);
    v.dedup();
    v.into_iter().map(|x| (x, n.apply(x))).collect()
}

/// Unit of the displayed `mag` (§26.1).
const MAG_UNIT: &str = "m/s";

/// The generated label of a slice ("E–W section 2, grid north 18.0 km").
pub fn slice_label(scene: &SceneInfo, id: u32, o: &Orientation) -> String {
    let g = &scene.grid;
    match geom::axis_of(o) {
        Some((axis, index)) => {
            let pos = g.user_position_km(axis, index);
            match axis {
                svs_core::Axis::Z => format!("depth slice {id}, depth {pos:.1} km"),
                svs_core::Axis::X => format!("E–W section {id}, grid north {pos:.1} km"),
                svs_core::Axis::Y => format!("N–S section {id}, grid east {pos:.1} km"),
            }
        }
        None => match *o {
            Orientation::Oblique { strike_deg, dip_deg, .. } => {
                format!("oblique slice {id}, strike {strike_deg:.0}°, dip {dip_deg:.0}°")
            }
            _ => unreachable!(),
        },
    }
}

/// One colour bar to draw.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourBar {
    /// LUT.
    pub lut: LutName,
    /// Title above the bar.
    pub title: String,
    /// Ticks on the right: (value, s) and the scale's name, e.g. "volume".
    pub right: (Vec<(f64, f32)>, Option<&'static str>),
    /// Ticks on the left, when a second range shares the LUT (the surface's own range).
    pub left: Option<(Vec<(f64, f32)>, &'static str)>,
}

/// Whether the free surface is drawn with its own dataset (and so its own range): the
/// surface layer is on, the top face is not cut down and the faces show the wavefield.
pub fn surface_shown(state: &ViewState) -> bool {
    state.layers.surface && state.block.cuts[2][0] == 0 && state.display.face_layer.is_wave()
}

/// Whether any visible face or slice shows Vs (alone or under the wave).
pub fn vs_shown(state: &ViewState) -> bool {
    let vs = |l: &SliceLayer| matches!(l, SliceLayer::Vs | SliceLayer::WaveOverVs { .. });
    vs(&state.display.face_layer) || state.slices.iter().any(|s| s.visible && vs(&s.layer))
}

/// The colour bars for a state (R6, §15.6): the wavefield bar (with the surface's own
/// range on its left when that differs and the surface is shown), then a Vs bar when Vs
/// is shown and the store has a Vs range.
pub fn colour_bars(scene: &SceneInfo, state: &ViewState) -> Vec<ColourBar> {
    let (wave, surface) = wave_normalisers(scene, state);
    let spec = display_spec(state.display.kind);
    let own = state.display.surface_own_range && surface_shown(state) && surface.vmax != wave.vmax;
    let mut bars = vec![ColourBar {
        lut: spec.lut,
        title: format!("{} ({MAG_UNIT})", spec.label),
        right: (colour_bar_ticks(&wave), own.then_some("volume")),
        left: own.then(|| (colour_bar_ticks(&surface), "surface")),
    }];
    // WP-TOPO: no wavefield bar when nothing shows the wavefield (bare relief faces and no
    // wave slices).
    let wave_slices = state
        .slices
        .iter()
        .any(|s| s.visible && matches!(s.layer, SliceLayer::Wave | SliceLayer::WaveOverVs { .. }));
    if matches!(state.display.face_layer, SliceLayer::Relief) && !wave_slices {
        bars.clear();
    }
    if vs_shown(state)
        && let Some([lo, hi]) = state.display.vs_range_m_s.or(scene.vs_range_m_s)
        && let Ok(n) = vs_normaliser(lo, hi)
    {
        // Ticks: the range ends and the round values between them.
        let mut ticks = vec![(lo, n.apply(lo)), (hi, n.apply(hi))];
        for step in [100.0, 200.0, 500.0, 1000.0, 2000.0] {
            let inner: Vec<f64> = (1..)
                .map(|i| f64::from(i) * step)
                .skip_while(|v| *v <= lo * 1.05)
                .take_while(|v| *v < hi * 0.95)
                .collect();
            if inner.len() <= 4 {
                ticks.extend(inner.into_iter().map(|v| (v, n.apply(v))));
                break;
            }
        }
        ticks.sort_by(|a, b| a.0.total_cmp(&b.0));
        bars.push(ColourBar {
            lut: LutName::Vs,
            title: "Vs (m/s)".into(),
            right: (ticks, None),
            left: None,
        });
    }
    bars
}

/// A compass arrow: start, vector and the centre of its label (screen points).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompassArrow {
    /// Arrow start (the compass centre).
    pub from: Pos2,
    /// Arrow vector.
    pub vec: Vec2,
    /// Label centre, beyond the arrowhead.
    pub label_centre: Pos2,
    /// Whether the arrow is drawn: false when it points almost along the view direction
    /// (shorter than a quarter of its length on screen), where it has no direction to show.
    pub visible: bool,
}

/// R6: compass centre inset from the top-right corner (points).
pub const COMPASS_INSET: Vec2 = Vec2::new(-100.0, 80.0);
/// R6: compass arrow length (points).
pub const COMPASS_ARROW: f32 = 34.0;

/// Where the compass's two arrows ("map N", "map E") and their labels go for `label_size`
/// (the larger label's size, points): each label sits beyond its arrowhead with a 6 pt gap
/// whichever way the arrow points, so labels never overlap arrowheads and stay inside
/// `rect` (§15.6; R6 fix of the end-to-end review).
pub fn compass_layout(
    rect: Rect,
    scene: &SceneInfo,
    camera: &svs_core::Camera,
    label_size: Vec2,
) -> [CompassArrow; 2] {
    let c = rect.right_top() + COMPASS_INSET;
    let (sa, ca) = scene.georef.sin_cos_az();
    let (r, u, _) = camera.basis();
    [DVec3::new(-sa, ca, 0.0), DVec3::new(ca, sa, 0.0)].map(|d| {
        // Foreshortened: the arrow is the screen projection of a horizontal unit vector.
        let p = Vec2::new(d.dot(r) as f32, -d.dot(u) as f32);
        let visible = p.length() >= 0.25;
        let n = if p.length() > 1e-6 { p.normalized() } else { Vec2::ZERO };
        let v = p * COMPASS_ARROW;
        // Distance from the label centre to its box edge along n, plus the gap.
        let half = label_size * 0.5;
        let reach = if n == Vec2::ZERO {
            0.0
        } else {
            (half.x / n.x.abs().max(1e-6)).min(half.y / n.y.abs().max(1e-6))
        };
        CompassArrow { from: c, vec: v, label_centre: c + v + n * (reach + 6.0), visible }
    })
}

/// Paints the overlays into `rect` of `painter` without extras ([`paint_with`]).
pub fn paint(
    painter: &egui::Painter,
    rect: Rect,
    scene: &SceneInfo,
    luts: &Luts,
    state: &ViewState,
    status: &Status,
    flags: OverlayFlags,
) {
    paint_with(painter, rect, scene, luts, state, status, flags, &OverlayExtras::default());
}

/// Paints the overlays into `rect` of `painter`. Deterministic: no hover, no animation.
/// `luts` are the store's tables (`StoreMeta::luts`; `SceneInfo` carries none).
#[allow(clippy::too_many_arguments)]
pub fn paint_with(
    painter: &egui::Painter,
    rect: Rect,
    scene: &SceneInfo,
    luts: &Luts,
    state: &ViewState,
    status: &Status,
    flags: OverlayFlags,
    extras: &OverlayExtras,
) {
    let text = Color32::from_gray(235);
    let font = FontId::proportional(13.0);
    let shadow = Color32::from_black_alpha(160);
    let label = |pos: Pos2, align: Align2, s: &str, c: Color32| {
        painter.text(pos + Vec2::splat(1.0), align, s, font.clone(), shadow);
        painter.text(pos, align, s, font.clone(), c);
    };

    if flags.time {
        let nt = scene.nt();
        let mut t = format!(
            "t = {:.2} s (frame {}/{})",
            state.time.time_s,
            state.time.frame,
            nt.saturating_sub(1)
        );
        if let Some(b) = extras.envelope_badge() {
            t.push_str(" · ");
            t.push_str(&b);
        }
        let amber = status.shown_frame != state.time.frame;
        let c = if amber { Color32::from_rgb(255, 191, 0) } else { text };
        let s = if amber { format!("{t} loading") } else { t };
        label(rect.left_top() + Vec2::new(10.0, 10.0), Align2::LEFT_TOP, &s, c);
    }

    if flags.colour_bar {
        let (w, h) = (16.0, 200.0);
        let mut right_edge = rect.right() - 74.0;
        for bar in colour_bars(scene, state) {
            let Some(lut) = luts.get(bar.lut).map(|l| &l.rgb) else { continue };
            let left_room = if bar.left.is_some() { 64.0 } else { 0.0 };
            let r = Rect::from_min_size(
                Pos2::new(right_edge - w, rect.bottom() - h - 40.0),
                Vec2::new(w, h),
            );
            for (i, c) in lut.iter().enumerate() {
                let y1 = r.bottom() - h * i as f32 / 256.0;
                let y0 = r.bottom() - h * (i + 1) as f32 / 256.0;
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(r.left(), y0), Pos2::new(r.right(), y1)),
                    0.0,
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
            }
            painter.rect_stroke(r, 0.0, Stroke::new(1.0, text), egui::StrokeKind::Outside);
            let fmt = |v: f64| {
                if bar.lut == LutName::Vs { format!("{v:.0}") } else { format!("{v:.2e}") }
            };
            for (v, s) in &bar.right.0 {
                let y = r.bottom() - h * s;
                painter.line_segment(
                    [Pos2::new(r.right(), y), Pos2::new(r.right() + 4.0, y)],
                    Stroke::new(1.0, text),
                );
                label(Pos2::new(r.right() + 6.0, y), Align2::LEFT_CENTER, &fmt(*v), text);
            }
            if let Some(name) = bar.right.1 {
                label(Pos2::new(r.right() + 6.0, r.bottom() + 6.0), Align2::LEFT_TOP, name, text);
            }
            if let Some((ticks, name)) = &bar.left {
                for (v, s) in ticks {
                    let y = r.bottom() - h * s;
                    painter.line_segment(
                        [Pos2::new(r.left() - 4.0, y), Pos2::new(r.left(), y)],
                        Stroke::new(1.0, text),
                    );
                    label(Pos2::new(r.left() - 6.0, y), Align2::RIGHT_CENTER, &fmt(*v), text);
                }
                label(Pos2::new(r.left() - 6.0, r.bottom() + 6.0), Align2::RIGHT_TOP, name, text);
            }
            label(
                Pos2::new(r.right() + 40.0, r.top() - 8.0),
                Align2::RIGHT_BOTTOM,
                &bar.title,
                text,
            );
            right_edge -= w + 80.0 + left_room + 40.0;
        }
    }

    if flags.compass {
        let names = [("map N", Color32::from_rgb(230, 80, 70)), ("map E", text)];
        let size = names
            .iter()
            .map(|(n, _)| painter.layout_no_wrap((*n).to_owned(), font.clone(), text).size())
            .fold(Vec2::ZERO, |a, b| a.max(b));
        let arrows = compass_layout(rect, scene, &state.camera, size);
        for (a, (name, col)) in arrows.iter().zip(names).filter(|(a, _)| a.visible) {
            painter.arrow(a.from, a.vec, Stroke::new(2.0, col));
            label(a.label_centre, Align2::CENTER_CENTER, name, col);
        }
        // Small grid-axes triad (world X, Y, Z), below-left of the compass.
        let (r, u, _) = state.camera.basis();
        let t = arrows[0].from + Vec2::new(-62.0, 58.0);
        for (d, col) in [
            (DVec3::X, Color32::from_rgb(220, 90, 90)),
            (DVec3::Y, Color32::from_rgb(90, 200, 90)),
            (DVec3::Z, Color32::from_rgb(90, 140, 230)),
        ] {
            let v = Vec2::new(d.dot(r) as f32, -d.dot(u) as f32) * 14.0;
            painter.line_segment([t, t + v], Stroke::new(1.5, col));
        }
    }

    if flags.labels {
        let size = [rect.width().max(1.0) as u32, rect.height().max(1.0) as u32];
        for s in state.slices.iter().filter(|s| s.visible) {
            let corner = if let Some((axis, index)) = geom::axis_of(&s.orientation) {
                let q = geom::axis_quad(&scene.grid, axis, index);
                q.corner + q.edge_y
            } else if let Some(p) = geom::oblique_of(&s.orientation)
                && let Some((_, q)) = geom::oblique_polygon(&scene.grid, &p)
            {
                q.corner + q.edge_y
            } else {
                continue;
            };
            let (px, visible) = state.camera.project(size, corner.to_array());
            if !visible {
                continue;
            }
            let text_s =
                s.label.clone().unwrap_or_else(|| slice_label(scene, s.id, &s.orientation));
            let pos = rect.left_top() + Vec2::new(px[0] as f32 + 4.0, px[1] as f32 + 2.0);
            label(pos, Align2::LEFT_TOP, &text_s, text);
        }
    }

    paint_context(painter, rect, scene, state);
}

/// WP-CTX2: text with a dark halo (eight offset copies), legible on any background.
fn halo_text(
    painter: &egui::Painter,
    pos: Pos2,
    align: Align2,
    s: &str,
    font: &FontId,
    c: Color32,
) {
    let halo = Color32::from_black_alpha(210);
    for (dx, dy) in [
        (-1.0, -1.0),
        (0.0, -1.0),
        (1.0, -1.0),
        (-1.0, 0.0),
        (1.0, 0.0),
        (-1.0, 1.0),
        (0.0, 1.0),
        (1.0, 1.0),
    ] {
        painter.text(pos + Vec2::new(dx, dy), align, s, font.clone(), halo);
    }
    painter.text(pos, align, s, font.clone(), c);
}

/// WP-CTX2: the context labels of a view of `size` px ([`crate::context::layout_labels`]
/// over [`crate::context::label_candidates`]), measured with `painter`'s fonts.
pub fn context_labels(
    painter: &egui::Painter,
    scene: &SceneInfo,
    state: &ViewState,
    size: [u32; 2],
) -> Vec<crate::context::PlacedLabel> {
    let key = LabelKey::of(painter, scene, state, size);
    let cached = LABEL_CACHE.with(|c| {
        let c = c.borrow();
        c.as_ref().filter(|(k, _)| *k == key).map(|(_, v)| v.clone())
    });
    if let Some(v) = cached {
        LABEL_CACHE_STATS.with(|s| s.set((s.get().0 + 1, s.get().1)));
        return v;
    }
    let v = place_context_labels(painter, scene, state, size);
    LABEL_CACHE_STATS.with(|s| s.set((s.get().0, s.get().1 + 1)));
    LABEL_CACHE.with(|c| *c.borrow_mut() = Some((key, v.clone())));
    v
}

/// WP-L1: what label placement depends on. Placement (projection, occlusion against the
/// relief, layout) cost 1–2 ms of CPU every painted frame although only the camera, the
/// layers, cuts and display settings, the viewport and the fonts change it — never the
/// time. The scene's context and relief are held (not just compared by address), so a new
/// scene can never be mistaken for a cached one.
#[derive(Clone)]
struct LabelKey {
    context: Option<std::sync::Arc<svs_core::Context>>,
    topography: Option<std::sync::Arc<svs_core::Topography>>,
    grid: svs_core::NodeGrid,
    /// The state with its time reset.
    state: ViewState,
    size: [u32; 2],
    pixels_per_point: f32,
}

impl LabelKey {
    fn of(painter: &egui::Painter, scene: &SceneInfo, state: &ViewState, size: [u32; 2]) -> Self {
        let mut state = state.clone();
        state.time = Default::default();
        LabelKey {
            context: scene.context.clone(),
            topography: scene.topography.clone(),
            grid: scene.grid,
            state,
            size,
            pixels_per_point: painter.pixels_per_point(),
        }
    }
}

impl PartialEq for LabelKey {
    fn eq(&self, o: &Self) -> bool {
        fn same<T>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        same(&self.context, &o.context)
            && same(&self.topography, &o.topography)
            && self.grid == o.grid
            && self.size == o.size
            && self.pixels_per_point == o.pixels_per_point
            && self.state == o.state
    }
}

thread_local! {
    static LABEL_CACHE: std::cell::RefCell<Option<(LabelKey, Vec<crate::context::PlacedLabel>)>> =
        const { std::cell::RefCell::new(None) };
    static LABEL_CACHE_STATS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// WP-L1: (hits, misses) of this thread's label-placement cache ([`context_labels`]).
pub fn label_cache_stats() -> (u64, u64) {
    LABEL_CACHE_STATS.with(|s| s.get())
}

fn place_context_labels(
    painter: &egui::Painter,
    scene: &SceneInfo,
    state: &ViewState,
    size: [u32; 2],
) -> Vec<crate::context::PlacedLabel> {
    use crate::context as cx;
    let (cands, markers) = cx::label_candidates(scene, state, &state.camera, size);
    if cands.is_empty() {
        return Vec::new();
    }
    let measure = |s: &str, f: f32| {
        let g = painter.layout_no_wrap(s.to_owned(), FontId::proportional(f), Color32::WHITE);
        [g.size().x + 2.0, g.size().y]
    };
    cx::layout_labels(
        &cands,
        &markers,
        [size[0] as f32, size[1] as f32],
        cx::label_cap(state.display.label_density),
        3.0,
        &measure,
    )
}

/// WP-CTX2: context labels (with a leader line when displaced) and the attribution line
/// (bottom-left), whenever a context layer is on.
pub fn paint_context(painter: &egui::Painter, rect: Rect, scene: &SceneInfo, state: &ViewState) {
    use crate::context as cx;
    if scene.context.is_none() || !state.layers.any_context() {
        return;
    }
    let size = [rect.width().max(1.0) as u32, rect.height().max(1.0) as u32];
    let o = rect.left_top().to_vec2();
    for l in context_labels(painter, scene, state, size) {
        let colour = match l.kind {
            cx::LabelKind::Town => Color32::from_rgb(245, 245, 240),
            cx::LabelKind::Station => Color32::from_rgb(210, 170, 255),
            cx::LabelKind::Basin => {
                let [r, g, b] = cx::BASIN_RGB;
                Color32::from_rgb(r, g, b)
            }
        };
        if let Some([a, b]) = l.leader {
            let (a, b) = (Pos2::new(a[0], a[1]) + o, Pos2::new(b[0], b[1]) + o);
            painter.line_segment([a, b], Stroke::new(2.5, Color32::from_black_alpha(170)));
            painter.line_segment([a, b], Stroke::new(1.0, colour));
        }
        let font = FontId::proportional(cx::font_px(l.kind));
        let pos = Pos2::new(l.rect[0] + 1.0, l.rect[1]) + o;
        halo_text(painter, pos, Align2::LEFT_TOP, &l.text, &font, colour);
    }
    if cx::attribution_shown(scene, state)
        && let Some(c) = scene.context.as_deref()
    {
        let font = FontId::proportional(cx::ATTRIBUTION_FONT_PX);
        let pos = rect.left_bottom() + Vec2::new(8.0, -6.0);
        halo_text(
            painter,
            pos,
            Align2::LEFT_BOTTOM,
            &c.attribution,
            &font,
            Color32::from_gray(205),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks() {
        let log = Normaliser::new(Scale::Log, 0.01, 2.0).unwrap();
        let t: Vec<f64> = colour_bar_ticks(&log).iter().map(|t| t.0).collect();
        assert_eq!(t.len(), 3);
        assert!((t[0] - 1e-4).abs() < 1e-12 && (t[2] - 0.01).abs() < 1e-12);
        let asinh = Normaliser::new(Scale::Asinh, 0.01, 2.0).unwrap();
        let t = colour_bar_ticks(&asinh);
        assert_eq!(t.len(), 4); // 0, v0, v0·10, vmax
        assert_eq!(t[0], (0.0, 0.0));
        let lin = Normaliser::new(Scale::Linear, 2.0, 2.0).unwrap();
        assert_eq!(colour_bar_ticks(&lin).len(), 5);
    }
}
