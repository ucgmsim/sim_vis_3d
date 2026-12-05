//! Geographic context on the block (towns, stations, coast, lakes, rivers, roads,
//! basin outlines). CPU only and wasm-safe: draping polylines on the relief, clipping
//! them to the block's horizontal cut extents, the place markers' positions, terrain
//! occlusion of a point, and greedy label placement. The renderer draws the lines and
//! markers ([`crate::Renderer`]); [`crate::overlay`] paints the labels and attribution.
//!
//! CTX2: lines are drawn with screen-space width, depth-tested against the block but not
//! writing depth; each vertex is lifted [`LIFT_KM`] and pulled towards the eye by a few
//! pixels' worth of distance in the shader, so they neither z-fight nor sink into the
//! coarser meshes of distant views. On a coarse relief mesh the vertices also follow the
//! mesh's own lattice ([`Ground`]), never dipping under a mesh triangle.

use crate::geom;
use glam::{DVec3, DVec4};
use svs_core::context::{Context, LineKind, Place, PlaceKind};
use svs_core::{Axis, Camera, Projection, SceneInfo, Topography};
use svs_session::{CONTEXT_LABEL_CAP, Layers, ViewState};

/// Lift of draped lines and markers above the ground (km, true scale).
pub const LIFT_KM: f64 = 0.004;
/// Town dot size (px).
pub(crate) const TOWN_PX: f32 = 7.0;
/// Station triangle size (px).
pub(crate) const STATION_PX: f32 = 10.0;
/// Town marker colour.
pub const TOWN_RGB: [u8; 3] = [250, 250, 250];
/// Station marker colour (violet: distinct from every LUT end and the basin orange).
pub(crate) const STATION_RGB: [u8; 3] = [178, 102, 255];
/// Basin outline and label colour.
pub(crate) const BASIN_RGB: [u8; 3] = [255, 136, 20];
/// Town label font size (px).
pub(crate) const TOWN_FONT_PX: f32 = 14.0;
/// Station label font size (px).
pub(crate) const STATION_FONT_PX: f32 = 11.0;
/// Basin label font size (px).
pub(crate) const BASIN_FONT_PX: f32 = 15.0;
/// Attribution font size (px).
pub(crate) const ATTRIBUTION_FONT_PX: f32 = 11.0;

/// How one line kind is drawn: an optional dark casing under a coloured core.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LineStyle {
    /// Core colour (RGBA).
    pub rgba: [u8; 4],
    /// Core width (px).
    pub width_px: f32,
    /// Casing (RGBA, total width px) drawn first, if any.
    pub casing: Option<([u8; 4], f32)>,
}

/// The style of each line kind.
pub(crate) fn line_style(kind: LineKind) -> LineStyle {
    match kind {
        LineKind::Coast => LineStyle {
            rgba: [235, 235, 225, 255],
            width_px: 1.8,
            casing: Some(([20, 20, 24, 255], 3.4)),
        },
        LineKind::Lake => LineStyle {
            rgba: [70, 170, 255, 255],
            width_px: 2.0,
            casing: Some(([10, 20, 40, 255], 3.6)),
        },
        LineKind::River => LineStyle { rgba: [110, 185, 255, 255], width_px: 1.3, casing: None },
        LineKind::Road => LineStyle { rgba: [200, 180, 150, 255], width_px: 1.3, casing: None },
        LineKind::Basin => LineStyle {
            rgba: [BASIN_RGB[0], BASIN_RGB[1], BASIN_RGB[2], 255],
            width_px: 2.5,
            casing: Some(([30, 12, 0, 255], 4.5)),
        },
    }
}

/// Whether a line kind's layer is on.
pub(crate) fn line_on(layers: &Layers, kind: LineKind) -> bool {
    match kind {
        LineKind::Coast => layers.coast,
        LineKind::Lake => layers.lakes,
        LineKind::River => layers.rivers,
        LineKind::Road => layers.roads,
        LineKind::Basin => layers.basins,
    }
}

/// Whether a place kind's layer is on.
pub(crate) fn place_on(layers: &Layers, kind: PlaceKind) -> bool {
    match kind {
        PlaceKind::Town => layers.towns,
        PlaceKind::Station => layers.stations,
    }
}

/// Whether the attribution must be shown: the store has context and a layer is on.
pub fn attribution_shown(scene: &SceneInfo, state: &ViewState) -> bool {
    scene.context.as_ref().is_some_and(|c| !c.attribution.is_empty()) && state.layers.any_context()
}

/// The block's horizontal cut extents `[[x0, y0], [x1, y1]]` (world km; node positions
/// of the clamped cuts, as the block faces). `None` when the top of the block is cut away
/// (no ground to drape on).
pub fn clip_rect(scene: &SceneInfo, state: &ViewState) -> Option<[[f64; 2]; 2]> {
    let g = &scene.grid;
    let c = state.block.clamped(g.shape);
    if c[2][0] > 0 {
        return None;
    }
    let a = g.node_world_km([c[0][0] as usize, c[1][0] as usize, 0]);
    let b = g.node_world_km([c[0][1] as usize, c[1][1] as usize, 0]);
    let (lo, hi) = (a.min(b), a.max(b));
    Some([[lo.x, lo.y], [hi.x, hi.y]])
}

fn inside(r: &[[f64; 2]; 2], p: [f64; 2]) -> bool {
    (r[0][0]..=r[1][0]).contains(&p[0]) && (r[0][1]..=r[1][1]).contains(&p[1])
}

/// The mesh lattice of the top face for a frame (see [`crate::topo`]): vertices at
/// `a + (b − a)·i/n` along world X and Y.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lattice {
    /// X range (km) and cells.
    pub x: (f64, f64, u32),
    /// Y range (km) and cells.
    pub y: (f64, f64, u32),
}

/// The ground lines and markers sit on: the flat top face, or the relief (exactly, or
/// following a coarse mesh lattice so a line never dips under a mesh triangle).
#[derive(Debug, Clone, Copy)]
pub struct Ground<'a> {
    /// The relief; `None` for a flat store.
    pub topo: Option<&'a Topography>,
    /// Elevation pyramid level.
    pub level: usize,
    /// The coarse mesh lattice, if the frame's mesh is coarser than the elevation level.
    pub lattice: Option<Lattice>,
    /// World z of the flat top face (km).
    pub top_z: f64,
    /// Highest ground z (km), for occlusion marching.
    pub max_z: f64,
}

impl<'a> Ground<'a> {
    /// The exact ground of a scene (level-0 elevations), as markers and labels use.
    pub fn of(scene: &'a SceneInfo) -> Ground<'a> {
        let topo = scene.topography.as_deref();
        let top_z = geom::axis_quad(&scene.grid, Axis::Z, 0).corner.z;
        let max_z = topo.map_or(top_z, |t| t.shown_z_range_km(top_z, top_z)[1]);
        Ground { topo, level: 0, lattice: None, top_z, max_z }
    }

    fn exact(&self, x: f64, y: f64) -> f64 {
        match self.topo {
            Some(t) => t.displace_km_at(self.level, DVec3::new(x, y, self.top_z)).z,
            None => self.top_z,
        }
    }

    /// Ground z (true km) at world (x, y).
    pub(crate) fn z_at(&self, x: f64, y: f64) -> f64 {
        let Some(l) = self.lattice.filter(|_| self.topo.is_some()) else {
            return self.exact(x, y);
        };
        let cell = |(a, b, n): (f64, f64, u32), v: f64| {
            let n = n.max(1);
            let u = if b > a {
                ((v - a) / (b - a) * f64::from(n)).clamp(0.0, f64::from(n))
            } else {
                0.0
            };
            let i = (u.floor() as u32).min(n - 1);
            (i, u - f64::from(i), move |k: u32| a + (b - a) * f64::from(k) / f64::from(n))
        };
        let (i, fu, xs) = cell(l.x, x);
        let (j, fv, ys) = cell(l.y, y);
        let z = |di: u32, dj: u32| self.exact(xs(i + di), ys(j + dj));
        let (z00, z10, z01, z11) = (z(0, 0), z(1, 0), z(0, 1), z(1, 1));
        let bilinear =
            z00 + (z10 - z00) * fu + (z01 - z00) * fv + (z00 - z10 - z01 + z11) * fu * fv;
        let tri_a = if fu >= fv {
            z00 + fu * (z10 - z00) + fv * (z11 - z10)
        } else {
            z00 + fv * (z01 - z00) + fu * (z11 - z01)
        };
        let tri_b = if fu + fv <= 1.0 {
            z00 + fu * (z10 - z00) + fv * (z01 - z00)
        } else {
            z11 + (1.0 - fu) * (z01 - z11) + (1.0 - fv) * (z10 - z11)
        };
        bilinear.max(tri_a).max(tri_b)
    }

    /// A world (x, y) on the ground, lifted by [`LIFT_KM`].
    pub fn point(&self, x: f64, y: f64) -> DVec3 {
        DVec3::new(x, y, self.z_at(x, y) + LIFT_KM)
    }
}

/// Liang–Barsky: the part `[t0, t1]` of segment a→b inside `r`, if any.
fn clip_segment(r: &[[f64; 2]; 2], a: [f64; 2], b: [f64; 2]) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let d = [b[0] - a[0], b[1] - a[1]];
    for c in 0..2 {
        for (p, q) in [(-d[c], a[c] - r[0][c]), (d[c], r[1][c] - a[c])] {
            if p == 0.0 {
                if q < 0.0 {
                    return None;
                }
            } else {
                let t = q / p;
                if p < 0.0 {
                    t0 = t0.max(t);
                } else {
                    t1 = t1.min(t);
                }
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// A polyline (world x, y; closed rings closed) clipped to `clip` and split into the
/// pieces inside, each resampled so no segment is longer than `max_seg_km` (≤ 0: no
/// resampling) and draped on `ground`.
pub(crate) fn drape(
    ground: &Ground,
    pts: &[[f64; 2]],
    closed: bool,
    max_seg_km: f64,
    clip: Option<&[[f64; 2]; 2]>,
) -> Vec<Vec<DVec3>> {
    let mut out: Vec<Vec<[f64; 2]>> = Vec::new();
    if pts.len() < 2 {
        return Vec::new();
    }
    let n = pts.len();
    let segs = if closed && pts[0] != pts[n - 1] { n } else { n - 1 };
    let mut cur: Vec<[f64; 2]> = Vec::new();
    let lerp =
        |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    for s in 0..segs {
        let (a, b) = (pts[s], pts[(s + 1) % n]);
        let (t0, t1) = match clip {
            Some(r) => match clip_segment(r, a, b) {
                Some(t) => t,
                None => {
                    if cur.len() >= 2 {
                        out.push(std::mem::take(&mut cur));
                    }
                    cur.clear();
                    continue;
                }
            },
            None => (0.0, 1.0),
        };
        let (p, q) = (lerp(a, b, t0), lerp(a, b, t1));
        if cur.last() != Some(&p) {
            if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            }
            cur.clear();
            cur.push(p);
        }
        let len = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
        let k = if max_seg_km > 0.0 { (len / max_seg_km).ceil().max(1.0) as usize } else { 1 };
        for i in 1..=k {
            cur.push(if i == k { q } else { lerp(p, q, i as f64 / k as f64) });
        }
        if t1 < 1.0 {
            out.push(std::mem::take(&mut cur));
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
    }
    out.into_iter()
        .filter(|p| p.len() >= 2)
        .map(|p| p.into_iter().map(|[x, y]| ground.point(x, y)).collect())
        .collect()
}

/// The draped, clipped polylines of every visible line kind, in draw order (rivers and
/// roads under lakes and coast, basins on top).
pub(crate) fn draped_lines(
    ctx: &Context,
    layers: &Layers,
    ground: &Ground,
    max_seg_km: f64,
    clip: &[[f64; 2]; 2],
) -> Vec<(LineKind, Vec<Vec<DVec3>>)> {
    [LineKind::Road, LineKind::River, LineKind::Lake, LineKind::Coast, LineKind::Basin]
        .into_iter()
        .filter(|k| line_on(layers, *k))
        .map(|k| {
            let pieces = ctx
                .lines_of(k)
                .iter()
                .flat_map(|l| drape(ground, &l.vertices_km, l.closed, max_seg_km, Some(clip)))
                .collect();
            (k, pieces)
        })
        .collect()
}

/// The visible places (layer on, inside the cut extents) with their marker positions.
pub(crate) fn visible_places<'c>(
    ctx: &'c Context,
    layers: &Layers,
    ground: &Ground,
    clip: &[[f64; 2]; 2],
) -> Vec<(&'c Place, DVec3)> {
    ctx.places
        .iter()
        .filter(|p| place_on(layers, p.kind) && inside(clip, p.xy_km))
        .map(|p| (p, ground.point(p.xy_km[0], p.xy_km[1])))
        .collect()
}

/// Projects true-km world points to pixels (the [`Camera::project`] convention), with
/// the camera's matrices computed once.
pub struct Projector {
    view_proj: glam::DMat4,
    ve: f64,
    size: [f64; 2],
    eye_km: DVec3,
    /// Unit direction towards the eye in the true frame (orthographic cameras).
    to_eye_true: Option<DVec3>,
}

impl Projector {
    /// For `camera` at `size` px.
    pub fn new(camera: &Camera, size: [u32; 2]) -> Projector {
        let m = camera.matrices(size);
        let ve = camera.exaggeration();
        let (_, _, f) = camera.basis();
        let to_eye_true = match camera.projection {
            Projection::Orthographic { .. } => Some(DVec3::new(-f.x, -f.y, -f.z / ve).normalize()),
            Projection::Perspective { .. } => None,
        };
        Projector {
            view_proj: m.view_proj,
            ve,
            size: [f64::from(size[0].max(1)), f64::from(size[1].max(1))],
            eye_km: camera.eye_km(),
            to_eye_true,
        }
    }

    /// Pixel of a world point and whether it is in front of the camera.
    pub fn px(&self, p: DVec3) -> ([f64; 2], bool) {
        let c = self.view_proj * DVec4::new(p.x, p.y, p.z * self.ve, 1.0);
        let ndc = c.truncate() / c.w;
        let [w, h] = self.size;
        (
            [(ndc.x + 1.0) * 0.5 * w - 0.5, (1.0 - ndc.y) * 0.5 * h - 0.5],
            c.w > 0.0 && (0.0..=1.0).contains(&ndc.z),
        )
    }

    /// Whether `p` (on the ground) is hidden from the eye by the ground inside `clip`:
    /// the ray towards the eye is marched in steps of one grid cell until it leaves
    /// the clip rectangle or rises above the highest ground.
    pub fn occluded(
        &self,
        ground: &Ground,
        scene: &SceneInfo,
        clip: &[[f64; 2]; 2],
        p: DVec3,
    ) -> bool {
        let dir = match self.to_eye_true {
            Some(d) => d,
            None => {
                let d = self.eye_km - p;
                if d.length() < 1e-9 {
                    return false;
                }
                d.normalize()
            }
        };
        let max_z = ground.max_z + 0.01;
        if ground.topo.is_none() {
            // Flat: only the top face itself can hide a point on it (camera below).
            return dir.z < 0.0;
        }
        let h = scene.grid.h_m[0].min(scene.grid.h_m[1]) / 1000.0;
        let horiz = (dir.x * dir.x + dir.y * dir.y).sqrt();
        // Step so the horizontal advance is one cell (or straight up: never hidden).
        if horiz < 1e-9 {
            return dir.z < 0.0;
        }
        let step = h / horiz;
        let max_t = self.to_eye_true.map_or((self.eye_km - p).length(), |_| f64::MAX);
        let mut t = 2.0 * step;
        while t < max_t {
            let q = p + dir * t;
            if q.z > max_z || !inside(clip, [q.x, q.y]) {
                return false;
            }
            if ground.z_at(q.x, q.y) > q.z + 2.0 * LIFT_KM {
                return true;
            }
            t += step;
        }
        false
    }
}

/// What a label marks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelKind {
    /// A town.
    Town,
    /// A station.
    Station,
    /// A basin name.
    Basin,
}

/// A label to place: its text, what it marks and where (marker pixel).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LabelCandidate {
    /// Text.
    pub text: String,
    /// Kind.
    pub kind: LabelKind,
    /// Rank within the kind (0 = most prominent).
    pub rank: u32,
    /// Marker (or anchor) pixel.
    pub anchor_px: [f32; 2],
}

/// A placed label.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedLabel {
    /// Text.
    pub text: String,
    /// Kind.
    pub kind: LabelKind,
    /// Rank.
    pub rank: u32,
    /// Marker pixel.
    pub anchor_px: [f32; 2],
    /// Text rectangle `[min x, min y, max x, max y]` (px).
    pub rect: [f32; 4],
    /// Leader line from the marker to the label, when the label is displaced.
    pub leader: Option<[[f32; 2]; 2]>,
}

/// Font size (px) of a label kind.
pub(crate) fn font_px(kind: LabelKind) -> f32 {
    match kind {
        LabelKind::Town => TOWN_FONT_PX,
        LabelKind::Station => STATION_FONT_PX,
        LabelKind::Basin => BASIN_FONT_PX,
    }
}

fn overlaps(a: &[f32; 4], b: &[f32; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// Greedy label placement: candidates in priority order (basins, then towns, then
/// stations, each by rank), each tried at four positions around its marker (right, left,
/// above, below), then the same four further out with a leader line; the first whose box
/// (grown by `pad` px) is inside the view and clear of every placed label and every
/// other marker wins, else the label is dropped (its marker stays). At most `cap` labels.
/// `measure(text, font_px)` gives the text size (px).
pub(crate) fn layout_labels(
    candidates: &[LabelCandidate],
    markers_px: &[[f32; 2]],
    size: [f32; 2],
    cap: usize,
    pad: f32,
    measure: &dyn Fn(&str, f32) -> [f32; 2],
) -> Vec<PlacedLabel> {
    let prio = |k: LabelKind| match k {
        LabelKind::Basin => 0,
        LabelKind::Town => 1,
        LabelKind::Station => 2,
    };
    let mut order: Vec<&LabelCandidate> = candidates.iter().collect();
    order.sort_by_key(|c| (prio(c.kind), c.rank));
    let marker_box = |m: &[f32; 2]| [m[0] - 4.0, m[1] - 4.0, m[0] + 4.0, m[1] + 4.0];
    let mut placed: Vec<PlacedLabel> = Vec::new();
    let mut taken: Vec<[f32; 4]> = Vec::new();
    for c in order {
        if placed.len() >= cap {
            break;
        }
        let [w, h] = measure(&c.text, font_px(c.kind));
        let [ax, ay] = c.anchor_px;
        let tries: Vec<([f32; 4], bool)> = [(6.0f32, false), (18.0, true)]
            .into_iter()
            .flat_map(|(gap, leader)| {
                let r = if c.kind == LabelKind::Basin { gap - 2.0 } else { gap };
                [
                    [ax + r, ay - h / 2.0],
                    [ax - r - w, ay - h / 2.0],
                    [ax - w / 2.0, ay - r - h],
                    [ax - w / 2.0, ay + r],
                ]
                .map(move |[x, y]| ([x, y, x + w, y + h], leader))
            })
            .collect();
        let fits = |rect: &[f32; 4], avoid_markers: bool| {
            let grown = [rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad];
            let in_view =
                rect[0] >= 0.0 && rect[1] >= 0.0 && rect[2] <= size[0] && rect[3] <= size[1];
            in_view
                && !taken.iter().any(|t| overlaps(t, &grown))
                && !(avoid_markers
                    && markers_px
                        .iter()
                        .filter(|m| (m[0] - ax).abs() > 0.5 || (m[1] - ay).abs() > 0.5)
                        .any(|m| overlaps(&marker_box(m), rect)))
        };
        // Clear of other markers if possible; towns and basins may then cover markers
        // rather than lose their label to them.
        let passes: &[bool] = if c.kind == LabelKind::Station { &[true] } else { &[true, false] };
        let found = passes
            .iter()
            .find_map(|&avoid| tries.iter().find(|(rect, _)| fits(rect, avoid)).copied());
        if let Some((rect, leader)) = found {
            let leader = leader.then(|| {
                let nx = ax.clamp(rect[0], rect[2]);
                let ny = ay.clamp(rect[1], rect[3]);
                [[ax, ay], [nx, ny]]
            });
            taken.push(rect);
            placed.push(PlacedLabel {
                text: c.text.clone(),
                kind: c.kind,
                rank: c.rank,
                anchor_px: c.anchor_px,
                rect,
                leader,
            });
        }
    }
    placed
}

/// The label cap at a label density (0..=2; 1 = [`CONTEXT_LABEL_CAP`]).
pub(crate) fn label_cap(density: f32) -> usize {
    (CONTEXT_LABEL_CAP as f32 * density.clamp(0.0, 2.0)).round() as usize
}

/// The label candidates of a view and the visible markers' pixels: visible places that
/// are in front, inside the view and not hidden by the ground; one name per basin, at the
/// unhidden sample nearest the middle of its longest on-screen outline piece.
pub(crate) fn label_candidates(
    scene: &SceneInfo,
    state: &ViewState,
    camera: &Camera,
    size: [u32; 2],
) -> (Vec<LabelCandidate>, Vec<[f32; 2]>) {
    let (Some(ctx), Some(clip)) = (scene.context.as_deref(), clip_rect(scene, state)) else {
        return (Vec::new(), Vec::new());
    };
    let ground = Ground::of(scene);
    let proj = Projector::new(camera, size);
    let (w, h) = (f64::from(size[0]), f64::from(size[1]));
    let on_screen = |px: [f64; 2]| (0.0..w).contains(&px[0]) && (0.0..h).contains(&px[1]);
    let mut cands = Vec::new();
    let mut markers = Vec::new();
    for (p, pos) in visible_places(ctx, &state.layers, &ground, &clip) {
        let (px, front) = proj.px(pos);
        if !front || !on_screen(px) || proj.occluded(&ground, scene, &clip, pos) {
            continue;
        }
        let a = [px[0] as f32, px[1] as f32];
        markers.push(a);
        if p.name.is_empty() {
            continue;
        }
        cands.push(LabelCandidate {
            text: p.name.clone(),
            kind: match p.kind {
                PlaceKind::Town => LabelKind::Town,
                PlaceKind::Station => LabelKind::Station,
            },
            rank: p.rank,
            anchor_px: a,
        });
    }
    if state.layers.basins {
        let mut names: Vec<&str> = Vec::new();
        for l in ctx.lines_of(LineKind::Basin) {
            if !l.name.is_empty() && !names.contains(&l.name.as_str()) {
                names.push(&l.name);
            }
        }
        let cell = scene.grid.h_m[0].min(scene.grid.h_m[1]) / 1000.0;
        let dist =
            |a: [f64; 2], b: [f64; 2]| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        for (rank, name) in names.into_iter().enumerate() {
            // The longest on-screen run (screen length) of samples that are in front, in
            // view and not hidden, over every piece of the name; the label goes at its
            // middle.
            let mut best: Option<(f64, Vec<[f64; 2]>)> = None;
            let mut consider = |run: &mut Vec<[f64; 2]>| {
                let len: f64 = run.windows(2).map(|s| dist(s[0], s[1])).sum();
                if run.len() >= 2 && best.as_ref().is_none_or(|b| len > b.0) {
                    best = Some((len, std::mem::take(run)));
                }
                run.clear();
            };
            for l in ctx.lines_of(LineKind::Basin).iter().filter(|l| l.name == name) {
                for piece in drape(&ground, &l.vertices_km, l.closed, 12.0 * cell, Some(&clip)) {
                    let mut run = Vec::new();
                    for q in piece {
                        let (px, front) = proj.px(q);
                        if front && on_screen(px) && !proj.occluded(&ground, scene, &clip, q) {
                            run.push(px);
                        } else {
                            consider(&mut run);
                        }
                    }
                    consider(&mut run);
                }
            }
            let Some((len, run)) = best else { continue };
            if len < 40.0 {
                continue;
            }
            let mut acc = 0.0;
            let mut at = run[0];
            for s in run.windows(2) {
                acc += dist(s[0], s[1]);
                at = s[1];
                if acc >= 0.5 * len {
                    break;
                }
            }
            cands.push(LabelCandidate {
                text: name.to_owned(),
                kind: LabelKind::Basin,
                rank: rank as u32,
                anchor_px: [at[0] as f32, at[1] as f32],
            });
        }
    }
    (cands, markers)
}

/// The place whose visible marker is within `radius_px` of `px` (nearest), for picking.
pub fn place_at_px<'s>(
    scene: &'s SceneInfo,
    state: &ViewState,
    camera: &Camera,
    size: [u32; 2],
    px: [f64; 2],
    radius_px: f64,
) -> Option<&'s Place> {
    let ctx = scene.context.as_deref()?;
    let clip = clip_rect(scene, state)?;
    let ground = Ground::of(scene);
    let proj = Projector::new(camera, size);
    visible_places(ctx, &state.layers, &ground, &clip)
        .into_iter()
        .filter_map(|(p, pos)| {
            let (q, front) = proj.px(pos);
            let d = ((q[0] - px[0]).powi(2) + (q[1] - px[1]).powi(2)).sqrt();
            (front && d <= radius_px && !proj.occluded(&ground, scene, &clip, pos))
                .then_some((p, d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(p, _)| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_splits_and_resamples() {
        let g = Ground { topo: None, level: 0, lattice: None, top_z: 0.0, max_z: 0.0 };
        let r = [[0.0, 0.0], [10.0, 10.0]];
        // In, out, back in: two pieces.
        let p = drape(
            &g,
            &[[1.0, 1.0], [5.0, 1.0], [15.0, 1.0], [15.0, 5.0], [5.0, 5.0]],
            false,
            1.0,
            Some(&r),
        );
        assert_eq!(p.len(), 2, "{p:?}");
        assert!(p.iter().flatten().all(|q| q.x <= 10.0 + 1e-9 && (q.z - LIFT_KM).abs() < 1e-12));
        assert!(
            p.iter().all(|piece| piece.windows(2).all(|s| (s[1] - s[0]).length() <= 1.0 + 1e-9))
        );
        // A closed ring is closed.
        let ring = drape(&g, &[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]], true, 0.0, Some(&r));
        assert_eq!(ring.len(), 1);
        assert_eq!(ring[0].len(), 4);
        assert_eq!(ring[0][0], ring[0][3]);
        // Wholly outside: nothing.
        assert!(drape(&g, &[[11.0, 1.0], [12.0, 1.0]], false, 1.0, Some(&r)).is_empty());
    }

    #[test]
    fn crowded_labels_drop_the_lower_ranks() {
        let m = |_: &str, f: f32| [60.0, f];
        let c = |rank, x| LabelCandidate {
            text: format!("t{rank}"),
            kind: LabelKind::Town,
            rank,
            anchor_px: [x, 50.0],
        };
        // Five towns 2 px apart: only a few fit around them.
        let cands: Vec<_> = (0..5).rev().map(|r| c(r, 100.0 + 2.0 * r as f32)).collect();
        let placed = layout_labels(&cands, &[], [400.0, 200.0], 40, 2.0, &m);
        assert!(placed.len() < 5 && !placed.is_empty());
        let ranks: Vec<u32> = placed.iter().map(|p| p.rank).collect();
        assert!(ranks.iter().enumerate().all(|(i, r)| *r == i as u32), "{ranks:?}");
        for (i, a) in placed.iter().enumerate() {
            for b in &placed[i + 1..] {
                assert!(!overlaps(&a.rect, &b.rect));
            }
        }
        // The cap.
        assert_eq!(layout_labels(&cands, &[], [400.0, 200.0], 1, 2.0, &m).len(), 1);
    }
}
