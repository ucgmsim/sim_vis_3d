//! CPU ray-marching of displaced surfaces in f64, for hit-testing faces and slices
//! drawn on a curvilinear store's relief.

use crate::camera::Ray;
use glam::DVec3;
use svs_store::{NodeGrid, Topography};

/// Ray samples over the displaced bounding box for [`march`].
pub(crate) const MARCH_STEPS: usize = 4096;

/// The first hit of `ray` (world km, true scale) on a surface drawn displaced by
/// `topo`. The surface is given in flat index space as a signed function `f` (zero on the
/// surface, `None` where the point is outside its extent): the ray is sampled
/// [`MARCH_STEPS`] times across the displaced bounding box, each sample mapped back with
/// [`Topography::undisplace_km`], and the first sign change of `f` refined by bisection.
/// Returns the ray parameter.
pub(crate) fn march(
    topo: &Topography,
    grid: &NodeGrid,
    ray: &Ray,
    f: &dyn Fn(DVec3) -> Option<f64>,
) -> Option<f64> {
    let (lo, hi) = crate::render::topo::displaced_bounds(topo, grid);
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

/// The signed flat-space function of an axis quad (or face rectangle) for
/// [`march`]: distance along its normal component, `None` outside its extent.
pub(crate) fn quad_function(corners: [DVec3; 4]) -> impl Fn(DVec3) -> Option<f64> {
    let lo = corners.iter().fold(DVec3::splat(f64::MAX), |a, c| a.min(*c));
    let hi = corners.iter().fold(DVec3::splat(f64::MIN), |a, c| a.max(*c));
    let n = (0..3).min_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap_or(2);
    let eps = 1e-9;
    move |p: DVec3| {
        let inside = (0..3).filter(|&c| c != n).all(|c| p[c] >= lo[c] - eps && p[c] <= hi[c] + eps);
        inside.then(|| p[n] - lo[n])
    }
}
