//! Level selection per plane (DESIGN.md §27.4) and frustum culling (§27.6): pure
//! functions of the camera, the viewport, the plane and the pyramid.

use glam::{DMat4, DVec3, DVec4};
use svs_core::{Axis, Camera, LevelInfo, Projection};

/// Clips a polygon given in true world km to the view frustum (Sutherland–Hodgman in clip
/// space, wgpu depth 0..1). Returns the clipped polygon's clip-space vertices.
pub fn clip_to_frustum(camera: &Camera, viewport: [u32; 2], world_km: &[DVec3]) -> Vec<DVec4> {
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

/// The size of one screen pixel (km, exaggerated frame) at the plane's nearest visible
/// point; `None` if no part of the plane is in the view (culled, §27.6).
///
/// Perspective: the nearest visible point is the clipped polygon's vertex of least view
/// depth (w), where a pixel spans 2·w·tan(fov/2)/H. Orthographic: height/H everywhere.
pub fn pixel_km_at_nearest(camera: &Camera, viewport: [u32; 2], world_km: &[DVec3]) -> Option<f64> {
    let poly = clip_to_frustum(camera, viewport, world_km);
    if poly.len() < 3 {
        return None;
    }
    let h = f64::from(viewport[1].max(1));
    Some(match camera.projection {
        Projection::Perspective { fov_y_deg } => {
            let w = poly.iter().map(|v| v.w).fold(f64::INFINITY, f64::min).max(0.0);
            2.0 * w * (0.5 * fov_y_deg.to_radians()).tan() / h
        }
        Projection::Orthographic { height_km } => height_km / h,
    })
}

/// §27.4: the coarsest level with at least one texel per screen pixel at the plane's
/// nearest visible point — every in-plane spacing of the level (vertical spacing times the
/// exaggeration) is at most one pixel — or level 0 if none is that fine. `None` when the
/// plane is outside the view. `axis` is the plane's normal (`None` for an oblique plane,
/// which uses all three spacings).
///
/// R5: foreshortening is ignored (the pixel footprint is taken as isotropic), which errs
/// towards the finer level.
pub fn select_level(
    camera: &Camera,
    viewport: [u32; 2],
    world_km: &[DVec3],
    axis: Option<Axis>,
    levels: &[LevelInfo],
) -> Option<u8> {
    let px_km = pixel_km_at_nearest(camera, viewport, world_km)?;
    Some(level_for_pixel(px_km, camera.exaggeration(), axis, levels))
}

/// The level choice of [`select_level`] for a known pixel footprint (km).
pub fn level_for_pixel(
    px_km: f64,
    exaggeration: f64,
    axis: Option<Axis>,
    levels: &[LevelInfo],
) -> u8 {
    let fits = |l: &LevelInfo| {
        (0..3).filter(|&b| Some(b) != axis.map(Axis::index)).all(|b| {
            let s = if b == 2 { exaggeration } else { 1.0 };
            l.h_m[b] / 1000.0 * s <= px_km * (1.0 + 1e-9)
        })
    };
    levels.iter().rev().find(|l| fits(l)).map_or(0, |l| l.level)
}

/// One level coarser, bounded by the coarsest level (§27.4, while playing or dragging over
/// the decode budget).
pub fn coarser(level: u8, n_levels: usize) -> u8 {
    (level + 1).min(n_levels.saturating_sub(1) as u8)
}

/// WP-TOPO2: [`select_level`] on the geometry as drawn. Without relief, exactly
/// [`select_level`]. With relief, the plane is replaced by its displaced bounding box (the
/// flat polygon's box with z widened by [`svs_core::Topography::shown_z_range_km`]), so a
/// face lifted into the view by the relief × exaggeration is neither culled nor chosen
/// coarser than its nearest displaced point needs: the pixel footprint is taken at the
/// nearest visible point of any of the box's faces.
pub fn select_level_shown(
    camera: &Camera,
    viewport: [u32; 2],
    world_km: &[DVec3],
    axis: Option<Axis>,
    levels: &[LevelInfo],
    topo: Option<&svs_core::Topography>,
) -> Option<u8> {
    let Some(t) = topo else { return select_level(camera, viewport, world_km, axis, levels) };
    let lo = world_km.iter().fold(DVec3::splat(f64::MAX), |a, p| a.min(*p));
    let hi = world_km.iter().fold(DVec3::splat(f64::MIN), |a, p| a.max(*p));
    let [zlo, zhi] = t.shown_z_range_km(lo.z, hi.z);
    let (lo, hi) = (DVec3::new(lo.x, lo.y, zlo.min(lo.z)), DVec3::new(hi.x, hi.y, zhi.max(hi.z)));
    let px_km = box_faces(lo, hi)
        .iter()
        .filter_map(|f| pixel_km_at_nearest(camera, viewport, f))
        .fold(None, |a: Option<f64>, p| Some(a.map_or(p, |a| a.min(p))))?;
    Some(level_for_pixel(px_km, camera.exaggeration(), axis, levels))
}

/// The six faces of a box (degenerate faces of a flat box included; they clip to nothing
/// or to a line, which `pixel_km_at_nearest` rejects).
fn box_faces(lo: DVec3, hi: DVec3) -> [[DVec3; 4]; 6] {
    let c = |x: bool, y: bool, z: bool| {
        DVec3::new(
            if x { hi.x } else { lo.x },
            if y { hi.y } else { lo.y },
            if z { hi.z } else { lo.z },
        )
    };
    [
        [
            c(false, false, false),
            c(true, false, false),
            c(true, true, false),
            c(false, true, false),
        ],
        [c(false, false, true), c(true, false, true), c(true, true, true), c(false, true, true)],
        [
            c(false, false, false),
            c(true, false, false),
            c(true, false, true),
            c(false, false, true),
        ],
        [c(false, true, false), c(true, true, false), c(true, true, true), c(false, true, true)],
        [
            c(false, false, false),
            c(false, true, false),
            c(false, true, true),
            c(false, false, true),
        ],
        [c(true, false, false), c(true, true, false), c(true, true, true), c(true, false, true)],
    ]
}
