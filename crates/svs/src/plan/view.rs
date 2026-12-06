//! What a plane's view needs: level selection, frustum culling and the visible box (one
//! clip per plane), pure functions of the camera, the viewport, the plane and the pyramid;
//! and cropped reads: each visible plane piece asks the store
//! only for the chunk-aligned lateral rectangle that intersects the view frustum, plus one
//! chunk of margin, at the piece's level. A crop is kept while the view still needs no more
//! than it (hysteresis), so camera moves smaller than the margin request nothing. Pure: no
//! store calls after [`Chunks::of`], no clock, no GPU.

use crate::camera::Camera;
use crate::plan::Source;
use glam::{DMat4, DVec3, DVec4};
use std::collections::HashMap;
use svs_store::{Axis, Crop, Hdf5Store, LevelInfo, SceneInfo};

/// Clips a polygon given in true world km to the view frustum (Sutherland–Hodgman in clip
/// space, wgpu depth 0..1). Returns the clipped polygon's clip-space vertices.
pub(crate) fn clip_to_frustum(
    camera: &Camera,
    viewport: [u32; 2],
    world_km: &[DVec3],
) -> Vec<DVec4> {
    let m: DMat4 = camera.matrices(viewport).view_proj;
    let e = camera.exaggeration();
    let mut poly: Vec<DVec4> =
        world_km.iter().map(|p| m * DVec4::new(p.x, p.y, p.z * e, 1.0)).collect();
    // Inside when d(v) ≥ 0.
    let planes: [fn(DVec4) -> f64; 6] =
        [|v| v.w + v.x, |v| v.w - v.x, |v| v.w + v.y, |v| v.w - v.y, |v| v.z, |v| v.w - v.z];
    for d in planes {
        if poly.is_empty() {
            break;
        }
        let mut out = Vec::with_capacity(poly.len() + 2);
        for n in 0..poly.len() {
            let (a, b) = (poly[n], poly[(n + 1) % poly.len()]);
            let (da, db) = (d(a), d(b));
            if da >= 0.0 {
                out.push(a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                out.push(a + (b - a) * (da / (da - db)));
            }
        }
        poly = out;
    }
    poly
}

/// What a plane's view needs, from one frustum clip: the size of one screen pixel (km,
/// exaggerated frame) at its nearest visible point, and the world (x, y) box (km, flat)
/// of its visible part, never more than the plane itself. `None` when no part of it is in
/// the view (culled).
///
/// Perspective: the nearest visible point is the clipped polygon's vertex of least view
/// depth (w), where a pixel spans 2·w·tan(fov/2)/H. Orthographic: height/H everywhere.
/// With relief, the plane is replaced by its displaced bounding box (the flat polygon's
/// box with z widened by [`svs_store::Topography::shown_z_range_km`]), so a face lifted
/// into the view by the relief × exaggeration is neither culled nor chosen coarser than
/// its nearest displaced point needs; this errs towards finer levels and larger crops.
pub(crate) fn view_of(
    camera: &Camera,
    viewport: [u32; 2],
    corners: &[DVec3],
    topo: Option<&svs_store::Topography>,
) -> Option<(f64, Option<Xy>)> {
    let polys: Vec<Vec<DVec3>> = match topo {
        None => vec![corners.to_vec()],
        Some(t) => shown_box_faces(corners, t).iter().map(|f| f.to_vec()).collect(),
    };
    let inv: DMat4 = camera.matrices(viewport).view_proj.inverse();
    let (mut px, mut xy): (Option<f64>, Option<Xy>) = (None, None);
    for poly in &polys {
        let clipped = clip_to_frustum(camera, viewport, poly);
        if clipped.len() < 3 {
            continue;
        }
        let w = clipped.iter().map(|v| v.w).fold(f64::INFINITY, f64::min).max(0.0);
        let p = camera.pixel_km_at_depth(w, viewport[1]);
        px = Some(px.map_or(p, |a| a.min(p)));
        let unprojected = clipped.iter().filter_map(|&v| {
            let w: DVec4 = inv * v;
            (w.w.abs() >= 1e-300).then(|| DVec3::new(w.x / w.w, w.y / w.w, 0.0))
        });
        if let Some(b) = xy_of(unprojected) {
            xy = Some(xy.map_or(b, |a| hull(a, b)));
        }
    }
    // Never more than the plane itself.
    let plane = xy_of(corners.iter().copied())?;
    Some((px?, xy.map(|v| clamp_xy(v, plane))))
}

/// The level choice for a pixel footprint (km): the coarsest level with at least one
/// texel per screen pixel — every in-plane spacing of the level (vertical spacing times
/// the exaggeration) is at most one pixel — or level 0 if none is that fine. `axis` is the
/// plane's normal. Foreshortening is ignored (the footprint is taken as isotropic), which
/// errs towards the finer level.
pub(crate) fn level_for_pixel(
    px_km: f64,
    exaggeration: f64,
    axis: Axis,
    levels: &[LevelInfo],
) -> u8 {
    let fits = |l: &LevelInfo| {
        (0..3).filter(|&b| b != axis.index()).all(|b| {
            let s = if b == 2 { exaggeration } else { 1.0 };
            l.h_m[b] / 1000.0 * s <= px_km * (1.0 + 1e-9)
        })
    };
    levels.iter().rev().find(|l| fits(l)).map_or(0, |l| l.level)
}

/// The six faces of the bounding box of `corners` with z widened by the relief's shown
/// range (degenerate faces of a flat box included; they clip to nothing or to a line,
/// which `pixel_km_at_nearest` rejects).
pub(crate) fn shown_box_faces(corners: &[DVec3], t: &svs_store::Topography) -> [[DVec3; 4]; 6] {
    let lo = corners.iter().fold(DVec3::splat(f64::MAX), |a, p| a.min(*p));
    let hi = corners.iter().fold(DVec3::splat(f64::MIN), |a, p| a.max(*p));
    let [zlo, zhi] = t.shown_z_range_km(lo.z, hi.z);
    let (lo, hi) = (DVec3::new(lo.x, lo.y, zlo.min(lo.z)), DVec3::new(hi.x, hi.y, zhi.max(hi.z)));
    let c = |x: bool, y: bool, z: bool| {
        DVec3::new(
            if x { hi.x } else { lo.x },
            if y { hi.y } else { lo.y },
            if z { hi.z } else { lo.z },
        )
    };
    let (f, t) = (false, true);
    [
        [c(f, f, f), c(t, f, f), c(t, t, f), c(f, t, f)],
        [c(f, f, t), c(t, f, t), c(t, t, t), c(f, t, t)],
        [c(f, f, f), c(t, f, f), c(t, f, t), c(f, f, t)],
        [c(f, t, f), c(t, t, f), c(t, t, t), c(f, t, t)],
        [c(f, f, f), c(f, t, f), c(f, t, t), c(f, f, t)],
        [c(t, f, f), c(t, t, f), c(t, t, t), c(t, f, t)],
    ]
}

/// Lateral chunk extents per (grid, level, surface), from the store at engine start.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Chunks(HashMap<(u8, u8, bool), [usize; 2]>);

impl Chunks {
    /// Chunk extents given directly, per `(grid, level, surface)` (synthetic crops in tests).
    pub fn from_map(m: HashMap<(u8, u8, bool), [usize; 2]>) -> Chunks {
        Chunks(m)
    }

    /// Every grid's volume levels and grid 0's surface levels the store offers crops for.
    pub(crate) fn of(store: &Hdf5Store, scene: &SceneInfo) -> Chunks {
        let mut m = HashMap::new();
        for (n, g) in scene.grids.iter().enumerate() {
            for l in 0..g.levels.len() as u8 {
                if let Some(c) = store.lateral_chunk(n as u8, l, false) {
                    m.insert((n as u8, l, false), c);
                }
                if n == 0
                    && let Some(c) = store.lateral_chunk(0, l, true)
                {
                    m.insert((0, l, true), c);
                }
            }
        }
        Chunks(m)
    }

    fn get(&self, grid: u8, level: u8, surface: bool) -> Option<[usize; 2]> {
        self.0.get(&(grid, level, surface)).copied().filter(|c| c[0] > 0 && c[1] > 0)
    }
}

/// A box in world (x, y) km, `[[x0, x1], [y0, y1]]`.
pub(crate) type Xy = [[f64; 2]; 2];

/// The (x, y) box of `points` (`None` without any).
pub(crate) fn xy_of(points: impl IntoIterator<Item = DVec3>) -> Option<Xy> {
    points.into_iter().fold(None, |b, p| {
        let q = [[p.x, p.x], [p.y, p.y]];
        Some(b.map_or(q, |b| hull(b, q)))
    })
}

/// The smallest box holding `a` and `b`.
pub(crate) fn hull(a: Xy, b: Xy) -> Xy {
    std::array::from_fn(|n| [a[n][0].min(b[n][0]), a[n][1].max(b[n][1])])
}

/// `a` clamped to `b` (empty boxes may come out inverted).
pub(crate) fn clamp_xy(a: Xy, b: Xy) -> Xy {
    std::array::from_fn(|n| [a[n][0].max(b[n][0]), a[n][1].min(b[n][1])])
}

/// The union of two visible boxes (`None` = the whole plane).
pub(crate) fn union_xy(a: Option<Xy>, b: Option<Xy>) -> Option<Xy> {
    Some(hull(a?, b?))
}

/// The intersection of two crop boxes (`None` = uncropped); never inverted.
pub(crate) fn intersect_xy(a: Option<Xy>, b: Option<Xy>) -> Option<Xy> {
    match (a, b) {
        (Some(a), Some(b)) => Some(std::array::from_fn(|n| {
            [a[n][0].max(b[n][0]), a[n][1].min(b[n][1]).max(a[n][0].max(b[n][0]))]
        })),
        (x, None) | (None, x) => x,
    }
}

/// A request's chunk-aligned crop: the chunks its visible box `view_xy` touches (`margin`
/// chunks more on each side), at its level. `None` when it is not a plane or surface, the
/// store offers no crops, nothing is known of the view, or the crop is the whole plane.
pub(crate) fn crop_for(
    scene: &SceneInfo,
    chunks: &Chunks,
    source: Source,
    grid: u8,
    level: u8,
    view_xy: Option<[[f64; 2]; 2]>,
    margin: usize,
) -> Option<Crop> {
    let (surface, axis) = match source {
        Source::Surface { .. } => (true, Axis::Z),
        Source::Plane { axis, .. } => (false, axis),
        Source::Volume | Source::Static(_) => return None,
    };
    let grid = if surface { 0 } else { grid };
    let c = chunks.get(grid, level, surface)?;
    let [[x0, x1], [y0, y1]] = view_xy?;
    let g = &scene.grids[usize::from(grid)];
    let info = g.levels.get(usize::from(level))?;
    let lg = g.flat_level(&scene.grid, level);
    // World Y ↔ i, world X ↔ j (`upload::tex_from_world`).
    let span = [[y0, y1], [x0, x1]];
    let mut crop: Crop = [[0, 0]; 2];
    let mut whole = true;
    for a in 0..2 {
        let n = info.shape[a];
        if n == 0 {
            return None;
        }
        if a == axis.index() {
            // A vertical plane's normal: the plane itself (ignored by the reader).
            crop[a] = [0, n as u32];
            continue;
        }
        let f = |km: f64| (km * 1000.0 - lg.origin_m[a]) / lg.h_m[a];
        let (lo, hi) = (f(span[a][0]).floor(), f(span[a][1]).ceil());
        let lo = lo.clamp(0.0, (n - 1) as f64) as usize;
        let hi = hi.clamp(0.0, (n - 1) as f64) as usize;
        let ca = c[a];
        let lo = (lo / ca).saturating_sub(margin) * ca;
        let hi = ((hi / ca + 1 + margin) * ca).min(n);
        whole &= lo == 0 && hi == n;
        crop[a] = [lo as u32, hi as u32];
    }
    (!whole).then_some(crop)
}

pub(crate) fn contains(outer: Option<Crop>, inner: Option<Crop>) -> bool {
    match (outer, inner) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(o), Some(i)) => (0..2).all(|a| o[a][0] <= i[a][0] && i[a][1] <= o[a][1]),
    }
}
