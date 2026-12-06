//! 3D-view geometry for the mouse: ray hits on the block's visible faces and free slices,
//! the closest point of the pointer ray to a drag axis, and the camera moves (orbit, pan,
//! zoom towards the cursor). Pure f64 code in world km, testable without a window.

use crate::camera::{Camera, Projection, Ray};
use crate::plan::Face;
use crate::plan::{self, Owner};
use crate::state::{ViewState, user_position_km, world_component};
use glam::DVec3;
use svs_store::{Axis, SceneInfo};

/// The user position (km) of a face of the block.
pub fn face_position_km(scene: &SceneInfo, state: &ViewState, face: Face) -> f64 {
    let cuts = state.cut_indices(scene);
    let a = face.axis();
    user_position_km(scene, a, cuts[a.index()][usize::from(face.is_hi())])
}

/// What the pointer is over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    /// A block face.
    Face(Face),
    /// A free slice (its index in the state).
    Slice(usize),
}

/// A ray hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// What was hit.
    pub target: Target,
    /// Where (world km).
    pub point_km: DVec3,
    /// Its outline (world km), for the hover highlight.
    pub outline: [DVec3; 4],
}

fn hit_rect(ray: &Ray, c: &[DVec3; 4]) -> Option<f64> {
    let (ex, ey) = (c[1] - c[0], c[3] - c[0]);
    let n = ex.cross(ey);
    let denom = n.dot(ray.dir);
    if denom.abs() < 1e-300 {
        return None;
    }
    let t = n.dot(c[0] - ray.origin_km) / denom;
    if t <= 0.0 {
        return None;
    }
    let d = ray.origin_km + ray.dir * t - c[0];
    let a = d.dot(ex) / ex.length_squared();
    let b = d.dot(ey) / ey.length_squared();
    let eps = 1e-9;
    ((-eps..=1.0 + eps).contains(&a) && (-eps..=1.0 + eps).contains(&b)).then_some(t)
}

/// The nearest plane (visible face or free slice, hidden slices included) under `ray`.
/// Within a hair of each other (a slice lying on a face) the slice wins, so it can be
/// dragged off the face.
pub(crate) fn hit_test(scene: &SceneInfo, state: &ViewState, ray: &Ray) -> Option<Hit> {
    let grid = &scene.grid;
    // On a curvilinear store faces and slices are drawn displaced by the relief;
    // hits are found by ray-marching the displaced surfaces (`crate::render::pick::march`)
    // and `point_km` is the displayed point (see [`flat_point`]).
    let hit_rect = |ray: &Ray, c: &[DVec3; 4]| match scene.topography.as_deref() {
        Some(t) => {
            crate::render::pick::march(t, grid, ray, &crate::render::pick::quad_function(*c))
        }
        None => hit_rect(ray, c),
    };
    let mut best: Option<(f64, u8, Hit)> = None;
    let mut consider = |t: f64, prio: u8, hit: Hit| {
        let better = match &best {
            None => true,
            Some((bt, bp, _)) => {
                let tol = 1e-6 * bt.abs().max(1.0);
                t < bt - tol || ((t - bt).abs() <= tol && prio > *bp)
            }
        };
        if better {
            best = Some((t, prio, hit));
        }
    };
    for p in plan::planes(scene, state) {
        let (target, prio) = match p.owner {
            Owner::Face(face) => (Target::Face(face), 0),
            Owner::Slice(n) => (Target::Slice(n), 1),
        };
        if let Some(t) = hit_rect(ray, &p.outline) {
            let hit = Hit { target, point_km: ray.origin_km + ray.dir * t, outline: p.outline };
            consider(t, prio, hit);
        }
    }
    best.map(|b| b.2)
}

/// The flat index-space point of a displayed world point (km, true scale): the
/// inverse of the relief displacement on a curvilinear store, the point itself otherwise.
/// Cut and slice positions are index-space quantities.
pub fn flat_point(scene: &SceneInfo, p: DVec3) -> DVec3 {
    scene.topography.as_deref().map_or(p, |t| t.undisplace_km(p))
}

/// A world point in the exaggerated frame (Z scaled by the camera's exaggeration).
pub fn exaggerate(camera: &Camera, p: DVec3) -> DVec3 {
    DVec3::new(p.x, p.y, p.z * camera.exaggeration())
}

/// Inverse of [`exaggerate`].
pub fn unexaggerate(camera: &Camera, p: DVec3) -> DVec3 {
    DVec3::new(p.x, p.y, p.z / camera.exaggeration())
}

/// The world displacement `s` (km, along the unit world direction `n`) of the point on the
/// line `grab + s·n` closest to `ray`, computed in the exaggerated frame (where the screen
/// is), so the grabbed point follows the pointer. `None` when the ray runs along the line.
pub(crate) fn drag_along(camera: &Camera, ray: &Ray, grab: DVec3, n: DVec3) -> Option<f64> {
    let e = camera.exaggeration();
    let g = exaggerate(camera, grab);
    let ne = exaggerate(camera, n);
    let len = ne.length();
    let u = ne / len;
    let o = exaggerate(camera, ray.origin_km);
    let d = exaggerate(camera, ray.dir).normalize();
    let w0 = g - o;
    let b = u.dot(d);
    let denom = 1.0 - b * b;
    if denom < 1e-6 {
        return None;
    }
    let (dd, ee) = (u.dot(w0), d.dot(w0));
    let s_ex = (b * ee - dd) / denom;
    // Back to world units along n: the exaggerated length of n is `len`.
    let _ = e;
    Some(s_ex / len)
}

/// Orbit sensitivity (degrees per logical point).
pub const ORBIT_DEG_PER_POINT: f64 = 0.3;

/// Orbit from `start` by a pointer move of `(dx, dy)` points: dragging right decreases yaw
/// (the scene turns with the pointer), dragging down raises the eye (pitch up), pitch
/// clamped to ±90°.
pub(crate) fn orbit(start: &Camera, dx: f64, dy: f64) -> (f64, f64) {
    let yaw = (start.yaw_deg - dx * ORBIT_DEG_PER_POINT).rem_euclid(360.0);
    let pitch = (start.pitch_deg + dy * ORBIT_DEG_PER_POINT).clamp(-90.0, 90.0);
    (yaw, pitch)
}

/// Pan from `start` by `(dx, dy)` physical pixels in a view `height_px` high: the target
/// moves opposite to the pointer in the view plane, so the scene follows the pointer.
pub(crate) fn pan(start: &Camera, dx_px: f64, dy_px: f64, height_px: u32) -> [f64; 3] {
    let k = start.pixel_km_at_depth(start.distance_km, height_px);
    let (r, u, _) = start.basis();
    let t = exaggerate(start, DVec3::from_array(start.target_km));
    let moved = t - r * (dx_px * k) + u * (dy_px * k);
    unexaggerate(start, moved).to_array()
}

/// Zoom by `factor` (< 1 closer) about the point under the pointer on the plane through
/// the target facing the camera: a homothety about that point, so it stays under the
/// pointer. Returns the new target, distance and projection.
pub(crate) fn zoom_towards(camera: &Camera, ray: &Ray, factor: f64) -> ([f64; 3], f64, Projection) {
    let (_, _, f) = camera.basis();
    let t = exaggerate(camera, DVec3::from_array(camera.target_km));
    let o = exaggerate(camera, ray.origin_km);
    let d = exaggerate(camera, ray.dir);
    let denom = d.dot(f);
    let p = if denom.abs() > 1e-12 { o + d * ((t - o).dot(f) / denom) } else { t };
    let t2 = p + (t - p) * factor;
    let projection = match camera.projection {
        Projection::Orthographic { height_km } => {
            Projection::Orthographic { height_km: height_km * factor }
        }
        p => p,
    };
    (unexaggerate(camera, t2).to_array(), camera.distance_km * factor, projection)
}

/// The normal (unit world direction) a slice moves along, and its axis.
pub(crate) fn slice_normal(axis: Axis) -> (DVec3, Axis) {
    let mut n = DVec3::ZERO;
    n[world_component(axis)] = 1.0;
    (n, axis)
}

/// Segments per edge of a highlight outline drawn on the relief.
pub const OUTLINE_SEGMENTS: usize = 96;

/// A flat outline (world km, index space) as drawn: on a curvilinear store each
/// edge is cut into [`OUTLINE_SEGMENTS`] pieces and displaced by the relief, so the hover
/// highlight follows the displaced face edges; otherwise the corners as they are. The
/// polyline is closed by the caller (first point not repeated).
pub(crate) fn shown_outline(scene: &SceneInfo, corners: &[DVec3]) -> Vec<DVec3> {
    let Some(t) = scene.topography.as_deref() else { return corners.to_vec() };
    let n = corners.len();
    let mut out = Vec::with_capacity(n * OUTLINE_SEGMENTS);
    for e in 0..n {
        let (a, b) = (corners[e], corners[(e + 1) % n]);
        for s in 0..OUTLINE_SEGMENTS {
            out.push(t.displace_km(a + (b - a) * (s as f64 / OUTLINE_SEGMENTS as f64)));
        }
    }
    out
}
