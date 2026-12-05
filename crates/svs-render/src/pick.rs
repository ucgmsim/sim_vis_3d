//! CPU picking in f64 (§15.7): slices, surface, rupture triangles (Möller–Trumbore);
//! nearest positive t wins; within 1e-6 km rupture > slice > surface.
//!
//! R4 decision (design silent): pick markers and the hypocentre star are not pick targets
//! (`PickTarget` has no variant for them).
//!
//! R9: receivers are gone (§26.2), and with them the only target picked within a screen
//! radius, so `pick` needs no viewport height (WP-R4's open item is moot): every
//! remaining target is hit exactly by the ray.

use crate::{StaticScene, geom};
use glam::DVec3;
use svs_core::{Axis, NodeGrid, Ray, SceneInfo, Topography};
use svs_session::{PickHit, PickRupture, PickTarget, ViewState};

/// Ties within this distance (km) go by priority.
pub const TIE_KM: f64 = 1e-6;

/// Ray parameter where the ray meets a parallelogram, if it does with t > 0.
fn hit_quad(ray: &Ray, q: &geom::Quad) -> Option<f64> {
    let n = q.edge_x.cross(q.edge_y);
    let denom = n.dot(ray.dir);
    if denom.abs() < 1e-300 {
        return None;
    }
    let t = n.dot(q.corner - ray.origin_km) / denom;
    if t <= 0.0 {
        return None;
    }
    let d = ray.origin_km + ray.dir * t - q.corner;
    let a = d.dot(q.edge_x) / q.edge_x.length_squared();
    let b = d.dot(q.edge_y) / q.edge_y.length_squared();
    ((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b)).then_some(t)
}

/// TOPO: ray samples over the displaced bounding box for [`march`].
pub const MARCH_STEPS: usize = 4096;

/// TOPO: the first hit of `ray` (world km, true scale) on a surface drawn displaced by
/// `topo`. The surface is given in flat index space as a signed function `f` (zero on the
/// surface, `None` where the point is outside its extent): the ray is sampled
/// [`MARCH_STEPS`] times across the displaced bounding box, each sample mapped back with
/// [`Topography::undisplace_km`], and the first sign change of `f` refined by bisection.
/// Returns the ray parameter.
pub fn march(
    topo: &Topography,
    grid: &NodeGrid,
    ray: &Ray,
    f: &dyn Fn(DVec3) -> Option<f64>,
) -> Option<f64> {
    let (lo, hi) = crate::topo::displaced_bounds(topo, grid);
    // Slab test for the ray's span inside the box.
    let (mut t0, mut t1) = (0.0f64, f64::INFINITY);
    for c in 0..3 {
        let (o, d) = (ray.origin_km[c], ray.dir[c]);
        if d.abs() < 1e-300 {
            if o < lo[c] || o > hi[c] {
                return None;
            }
            continue;
        }
        let (a, b) = ((lo[c] - o) / d, (hi[c] - o) / d);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    if t1.partial_cmp(&t0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let eval = |t: f64| f(topo.undisplace_km(ray.origin_km + ray.dir * t));
    let mut prev: Option<(f64, f64)> = None;
    for s in 0..=MARCH_STEPS {
        let t = t0 + (t1 - t0) * s as f64 / MARCH_STEPS as f64;
        let v = eval(t);
        if let (Some((ta, va)), Some(vb)) = (prev, v)
            && (va == 0.0 || va.signum() != vb.signum())
        {
            let (mut a, mut b, mut fa) = (ta, t, va);
            for _ in 0..60 {
                let m = 0.5 * (a + b);
                match eval(m) {
                    Some(fm) if fm.signum() == fa.signum() && fm != 0.0 => {
                        a = m;
                        fa = fm;
                    }
                    _ => b = m,
                }
            }
            return Some(0.5 * (a + b));
        }
        prev = v.map(|v| (t, v));
    }
    None
}

/// TOPO: the signed flat-space function of an axis quad (or face rectangle) for
/// [`march`]: distance along its normal component, `None` outside its extent.
pub fn quad_function(corners: [DVec3; 4]) -> impl Fn(DVec3) -> Option<f64> {
    let lo = corners.iter().fold(DVec3::splat(f64::MAX), |a, c| a.min(*c));
    let hi = corners.iter().fold(DVec3::splat(f64::MIN), |a, c| a.max(*c));
    let n = (0..3).min_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap_or(2);
    let eps = 1e-9;
    move |p: DVec3| {
        let inside = (0..3).filter(|&c| c != n).all(|c| p[c] >= lo[c] - eps && p[c] <= hi[c] + eps);
        inside.then(|| p[n] - lo[n])
    }
}

/// Möller–Trumbore; t > 0 only.
fn hit_triangle(ray: &Ray, a: DVec3, b: DVec3, c: DVec3) -> Option<f64> {
    let (e1, e2) = (b - a, c - a);
    let p = ray.dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-300 {
        return None;
    }
    let inv = 1.0 / det;
    let s = ray.origin_km - a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = ray.dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 0.0).then_some(t)
}

/// The nearest hit of `ray` (world km, exaggeration undone) in the drawn scene, with the
/// snapped level-0 node. A pick is a marker with a position label (§26.2).
pub fn pick(
    scene: &SceneInfo,
    statics: &StaticScene,
    state: &ViewState,
    ray: &Ray,
) -> Option<PickHit> {
    let grid = &scene.grid;
    let len = ray.dir.length();
    if len.is_nan() || len <= 0.0 || !ray.origin_km.is_finite() {
        return None;
    }
    let topo = scene.topography.as_deref();
    // TOPO: a hit on the displaced scene snaps to the node of its flat position.
    let snap = |p: DVec3| -> [u32; 3] {
        let p = topo.map_or(p, |t| t.undisplace_km(p));
        [Axis::X, Axis::Y, Axis::Z].map(|a| grid.plane_index(a, p.to_array()).unwrap_or(0) as u32)
    };
    let hit_quad = |ray: &Ray, q: &geom::Quad| match topo {
        Some(t) => march(t, grid, ray, &quad_function(q.corners())),
        None => hit_quad(ray, q),
    };
    let make = |target: PickTarget, p: DVec3, rupture: Option<PickRupture>| {
        let node = snap(p);
        PickHit {
            target,
            hit_km: p.to_array(),
            node,
            node_km: grid.node_world_km(node.map(|n| n as usize)).to_array(),
            rupture,
            grid: svs_session::PickGrid::locate(scene, node, p.to_array()),
        }
    };

    // (t, priority, hit): priority 2 rupture, 1 slice, 0 surface.
    let mut cands: Vec<(f64, u8, PickHit)> = Vec::new();
    let mut depth_at_top = false;
    for s in state.slices.iter().filter(|s| s.visible) {
        let target = PickTarget::Slice { id: s.id };
        if let Some((axis, index)) = geom::axis_of(&s.orientation) {
            let index = index.min(grid.shape[axis.index()].saturating_sub(1));
            depth_at_top |= axis == Axis::Z && index == 0;
            if let Some(t) = hit_quad(ray, &geom::axis_quad(grid, axis, index)) {
                cands.push((t, 1, make(target, ray.origin_km + ray.dir * t, None)));
            }
        } else if let Some(plane) = geom::oblique_of(&s.orientation)
            && let Some((_, quad)) = geom::oblique_polygon(grid, &plane)
            && let Some(t) = match topo {
                Some(tp) => {
                    let [_, _, n] = plane.axes();
                    let p0 = DVec3::from_array(plane.point_km);
                    let (lo, hi) = geom::cell_box_km(grid);
                    let f = move |p: DVec3| {
                        let e = DVec3::splat(1e-9);
                        (p.cmpge(lo - e).all() && p.cmple(hi + e).all()).then(|| n.dot(p - p0))
                    };
                    march(tp, grid, ray, &f)
                }
                None => hit_quad(ray, &quad),
            }
        {
            let p = ray.origin_km + ray.dir * t;
            let (lo, hi) = geom::cell_box_km(grid);
            let eps = DVec3::splat(1e-9);
            let pf = topo.map_or(p, |tp| tp.undisplace_km(p));
            if pf.cmpge(lo - eps).all() && pf.cmple(hi + eps).all() {
                cands.push((t, 1, make(target, p, None)));
            }
        }
    }
    if state.layers.surface
        && !depth_at_top
        && let Some(t) = hit_quad(ray, &geom::axis_quad(grid, Axis::Z, 0))
    {
        cands.push((t, 0, make(PickTarget::Surface, ray.origin_km + ray.dir * t, None)));
    }
    if state.layers.rupture
        && let Some(r) = &statics.rupture
    {
        // TOPO: the rupture is drawn lifted to the local free surface.
        let v = |p: [f32; 3]| {
            let q = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
            topo.map_or(q, |t| q + DVec3::Z * t.source_lift_km(q))
        };
        for seg in &r.segments {
            let mut best: Option<(f64, usize)> = None;
            for tri in &seg.triangles {
                let [a, b, c] = tri.map(|i| seg.quad_vertices_km.get(i as usize).copied());
                let (Some(a), Some(b), Some(c)) = (a, b, c) else { continue };
                if let Some(t) = hit_triangle(ray, v(a), v(b), v(c))
                    && best.is_none_or(|(bt, _)| t < bt)
                {
                    best = Some((t, tri[0] as usize / 4));
                }
            }
            if let Some((t, cell)) = best
                && cell < seg.n_cells()
            {
                let info = PickRupture {
                    onset_s: f64::from(seg.onset_s[cell]),
                    slip_so_far_m: f64::from(seg.slip_so_far(
                        &r.slip_time_s,
                        cell,
                        state.time.time_s,
                    )),
                    final_slip_m: f64::from(seg.final_slip_m[cell]),
                };
                let target =
                    PickTarget::Rupture { segment: seg.name.clone(), cell: seg.cell_ij[cell] };
                cands.push((t, 2, make(target, ray.origin_km + ray.dir * t, Some(info))));
            }
        }
    }
    let tmin = cands.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    cands.into_iter().filter(|c| (c.0 - tmin) * len <= TIE_KM).max_by_key(|c| c.1).map(|c| c.2)
}
