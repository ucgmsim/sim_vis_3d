//! Cropped reads (DESIGN.md §35 Revision 14): each visible plane piece asks the store
//! only for the chunk-aligned lateral rectangle that intersects the view frustum, plus one
//! chunk of margin, at the piece's level. A crop is kept while the view still needs no more
//! than it (hysteresis), so camera moves smaller than the margin request nothing. Pure: no
//! store calls after [`Chunks::of`], no clock, no GPU.

use crate::lod;
use crate::plan::{Plan, PlannedPlane, Source};
use glam::{DMat4, DVec3, DVec4};
use std::collections::HashMap;
use svs_core::{Axis, Camera, SceneInfo};
use svs_store::{Crop, SceneStore};

/// Lateral chunk extents per (grid, level, surface), from the store at engine start.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Chunks(HashMap<(u8, u8, bool), [usize; 2]>);

impl Chunks {
    /// Every grid's volume levels and grid 0's surface levels the store offers crops for.
    pub(crate) fn of(store: &dyn SceneStore, scene: &SceneInfo) -> Chunks {
        let mut m = HashMap::new();
        for (n, g) in scene.grid_list().iter().enumerate() {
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

/// The identity of a piece's crop across ticks: its draw id, grid, level and source
/// without the crop.
pub(crate) type CropId = (u32, u8, u8, Source);

/// The world (x, y) box (km, flat) of the part of the plane `corners` (flat world km)
/// inside the view; `None` if none of it is. With relief, the plane's displaced bounding
/// box is clipped instead (as `lod::select_level_shown`), which errs towards larger crops.
pub(crate) fn visible_xy(
    camera: &Camera,
    viewport: [u32; 2],
    corners: &[DVec3],
    topo: Option<&svs_core::Topography>,
) -> Option<[[f64; 2]; 2]> {
    let polys: Vec<Vec<DVec3>> = match topo {
        None => vec![corners.to_vec()],
        Some(t) => {
            let lo = corners.iter().fold(DVec3::splat(f64::MAX), |a, p| a.min(*p));
            let hi = corners.iter().fold(DVec3::splat(f64::MIN), |a, p| a.max(*p));
            let [zlo, zhi] = t.shown_z_range_km(lo.z, hi.z);
            let (lo, hi) =
                (DVec3::new(lo.x, lo.y, zlo.min(lo.z)), DVec3::new(hi.x, hi.y, zhi.max(hi.z)));
            box_faces(lo, hi).iter().map(|f| f.to_vec()).collect()
        }
    };
    let inv: DMat4 = camera.matrices(viewport).view_proj.inverse();
    let mut out: Option<[[f64; 2]; 2]> = None;
    for poly in &polys {
        let clipped = lod::clip_to_frustum(camera, viewport, poly);
        if clipped.len() < 3 {
            continue;
        }
        for v in clipped {
            let w: DVec4 = inv * v;
            if w.w.abs() < 1e-300 {
                continue;
            }
            let (x, y) = (w.x / w.w, w.y / w.w);
            out = Some(match out {
                None => [[x, x], [y, y]],
                Some([[x0, x1], [y0, y1]]) => [[x0.min(x), x1.max(x)], [y0.min(y), y1.max(y)]],
            });
        }
    }
    // Never more than the plane itself.
    let b = xy_box(corners);
    out.map(|[[x0, x1], [y0, y1]]| {
        [[x0.max(b[0][0]), x1.min(b[0][1])], [y0.max(b[1][0]), y1.min(b[1][1])]]
    })
}

fn xy_box(corners: &[DVec3]) -> [[f64; 2]; 2] {
    corners.iter().fold([[f64::MAX, f64::MIN], [f64::MAX, f64::MIN]], |[[x0, x1], [y0, y1]], p| {
        [[x0.min(p.x), x1.max(p.x)], [y0.min(p.y), y1.max(p.y)]]
    })
}

/// The union of two visible boxes (`None` = the whole plane).
pub(crate) fn union_xy(
    a: Option<[[f64; 2]; 2]>,
    b: Option<[[f64; 2]; 2]>,
) -> Option<[[f64; 2]; 2]> {
    let ([[a0, a1], [a2, a3]], [[b0, b1], [b2, b3]]) = (a?, b?);
    Some([[a0.min(b0), a1.max(b1)], [a2.min(b2), a3.max(b3)]])
}

/// The six faces of a box.
fn box_faces(lo: DVec3, hi: DVec3) -> [[DVec3; 4]; 6] {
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

/// A piece's chunk-aligned crop: the chunks its visible box touches (`margin` chunks more
/// on each side), at its level. `None` when the piece has no plane source, the store
/// offers no crops, nothing is known of the view, or the crop is the whole plane.
pub(crate) fn crop_of(
    scene: &SceneInfo,
    chunks: &Chunks,
    pl: &PlannedPlane,
    margin: usize,
) -> Option<Crop> {
    let (surface, axis) = match pl.source? {
        Source::Surface { .. } => (true, Axis::Z),
        Source::Plane { axis, .. } => (false, axis),
        Source::Volume | Source::Static(_) => return None,
    };
    let grid = if surface { 0 } else { pl.grid };
    let c = chunks.get(grid, pl.level, surface)?;
    let [[x0, x1], [y0, y1]] = pl.view_xy?;
    let g = &scene.grid_list()[usize::from(grid)];
    let info = g.levels.get(usize::from(pl.level))?;
    let lg = g.flat_level(&scene.grid, pl.level);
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

fn contains(outer: Option<Crop>, inner: Option<Crop>) -> bool {
    match (outer, inner) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(o), Some(i)) => (0..2).all(|a| o[a][0] <= i[a][0] && i[a][1] <= o[a][1]),
    }
}

fn set_crop(source: &mut Option<Source>, crop: Option<Crop>) {
    match source {
        Some(Source::Plane { crop: c, .. }) | Some(Source::Surface { crop: c }) => *c = crop,
        _ => {}
    }
}

fn uncropped(s: Source) -> Source {
    match s {
        Source::Plane { axis, index, .. } => Source::Plane { axis, index, crop: None },
        Source::Surface { .. } => Source::Surface { crop: None },
        other => other,
    }
}

/// Sets every piece's crop. A piece keeps its previous crop (`prev`, by [`CropId`]) while
/// the chunks its view needs (no margin) lie inside it; otherwise it takes the needed
/// chunks plus one chunk of margin. `prev` is replaced by the crops of this plan.
pub(crate) fn apply(
    plan: &mut Plan,
    scene: &SceneInfo,
    chunks: &Chunks,
    prev: &mut HashMap<CropId, Option<Crop>>,
) {
    let mut next = HashMap::new();
    for pl in &mut plan.planes {
        let Some(source) = pl.source else { continue };
        if !matches!(source, Source::Plane { .. } | Source::Surface { .. }) {
            continue;
        }
        let id: CropId = (pl.render_id, pl.grid, pl.level, uncropped(source));
        let need = crop_of(scene, chunks, pl, 0);
        let crop = match prev.get(&id) {
            // A whole plane gives way to a crop (playback then decodes less); a crop is
            // kept while it holds what the view needs.
            Some(&Some(old)) if contains(Some(old), need) => Some(old),
            _ => crop_of(scene, chunks, pl, 1),
        };
        set_crop(&mut pl.source, crop);
        next.insert(id, crop);
    }
    *prev = next;
}
