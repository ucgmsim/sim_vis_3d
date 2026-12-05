//! 3D-view geometry for the mouse (DESIGN.md §17.2, §27.8): the visible faces of the cut
//! block, ray hits on faces and free slices, the closest point of the pointer ray to a
//! drag axis, and the camera moves (orbit, pan, zoom towards the cursor). Pure f64 code
//! in world km, testable without a window.
//!
//! The faces repeat `svs_engine::visible_faces`' rule (the engine is not a dependency of
//! this wasm-safe crate): a face is visible when its outward normal points at the eye
//! (orthographic: against the view direction) by more than [`FRONT_EPS`]. The block box runs
//! between node positions, as the engine clips its faces.

use glam::DVec3;
use svs_core::{Axis, Camera, NodeGrid, Projection, Ray, SceneInfo};
use svs_render::geom;
use svs_session::{BlockState, CutAxis, CutSide, Orientation, PickHit, PickTarget, ViewState};

/// As `svs_engine::FRONT_EPS`.
pub const FRONT_EPS: f64 = 1e-9;

/// One of the six block faces (as `svs_engine::Face`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Face {
    /// i = lo (outward −Y, grid south).
    ILo,
    /// i = hi (outward +Y, grid north).
    IHi,
    /// j = lo (outward −X, grid west).
    JLo,
    /// j = hi (outward +X, grid east).
    JHi,
    /// k = lo, the top (outward +Z).
    Top,
    /// k = hi, the bottom (outward −Z).
    Bottom,
}

impl Face {
    /// All faces.
    pub const ALL: [Face; 6] =
        [Face::ILo, Face::IHi, Face::JLo, Face::JHi, Face::Top, Face::Bottom];

    /// The face's normal axis.
    pub fn axis(self) -> Axis {
        match self {
            Face::ILo | Face::IHi => Axis::X,
            Face::JLo | Face::JHi => Axis::Y,
            Face::Top | Face::Bottom => Axis::Z,
        }
    }

    /// Whether the face sits at the high index end.
    pub fn is_hi(self) -> bool {
        matches!(self, Face::IHi | Face::JHi | Face::Bottom)
    }

    /// The `set_cut` axis and side that move this face.
    pub fn cut(self) -> (CutAxis, CutSide) {
        let axis = match self.axis() {
            Axis::X => CutAxis::EastWest,
            Axis::Y => CutAxis::NorthSouth,
            Axis::Z => CutAxis::Depth,
        };
        (axis, if self.is_hi() { CutSide::Hi } else { CutSide::Lo })
    }

    /// The face of a cut axis and side.
    pub fn of_cut(axis: CutAxis, side: CutSide) -> Face {
        match (axis, side) {
            (CutAxis::EastWest, CutSide::Lo) => Face::ILo,
            (CutAxis::EastWest, CutSide::Hi) => Face::IHi,
            (CutAxis::NorthSouth, CutSide::Lo) => Face::JLo,
            (CutAxis::NorthSouth, CutSide::Hi) => Face::JHi,
            (CutAxis::Depth, CutSide::Lo) => Face::Top,
            (CutAxis::Depth, CutSide::Hi) => Face::Bottom,
        }
    }

    /// Outward unit normal (world).
    pub fn outward_normal(self) -> DVec3 {
        match self {
            Face::ILo => DVec3::NEG_Y,
            Face::IHi => DVec3::Y,
            Face::JLo => DVec3::NEG_X,
            Face::JHi => DVec3::X,
            Face::Top => DVec3::Z,
            Face::Bottom => DVec3::NEG_Z,
        }
    }

    /// Name in the GUI ("north face", ...; grid directions).
    pub fn name(self) -> &'static str {
        match self {
            Face::ILo => "south face",
            Face::IHi => "north face",
            Face::JLo => "west face",
            Face::JHi => "east face",
            Face::Top => "top face",
            Face::Bottom => "bottom face",
        }
    }

    /// What the face's position means ("grid north", "grid east", "depth").
    pub fn position_meaning(self) -> &'static str {
        axis_meaning(self.axis())
    }
}

/// What an axis plane's user position means (§3).
pub fn axis_meaning(axis: Axis) -> &'static str {
    match axis {
        Axis::X => "grid north",
        Axis::Y => "grid east",
        Axis::Z => "depth",
    }
}

/// World component along an axis plane's normal: X (fixed i) is world Y, Y (fixed j) is
/// world X, Z is world Z.
pub fn world_component(axis: Axis) -> usize {
    match axis {
        Axis::X => 1,
        Axis::Y => 0,
        Axis::Z => 2,
    }
}

/// The user position (km: grid north, grid east, or depth positive down) of a world point
/// along an axis.
pub fn user_position_of(axis: Axis, p: DVec3) -> f64 {
    let v = p[world_component(axis)];
    if axis == Axis::Z { -v } else { v }
}

/// The block box between node positions: `(lo, hi)` world km and the clamped cuts.
pub fn block_box(grid: &NodeGrid, block: &BlockState) -> (DVec3, DVec3, [[u32; 2]; 3]) {
    let cuts = block.clamped(grid.shape);
    let a = grid.node_world_km(cuts.map(|c| c[0] as usize));
    let b = grid.node_world_km(cuts.map(|c| c[1] as usize));
    (a.min(b), a.max(b), cuts)
}

/// The user position (km) of a face of the block.
pub fn face_position_km(grid: &NodeGrid, block: &BlockState, face: Face) -> f64 {
    let cuts = block.clamped(grid.shape);
    let a = face.axis();
    grid.user_position_km(a, cuts[a.index()][usize::from(face.is_hi())] as usize)
}

/// A visible face: which, and its rectangle (world km, corner order around the edge).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleFace {
    /// Which face.
    pub face: Face,
    /// Corners.
    pub corners: [DVec3; 4],
}

/// The faces of the cut block that point at the camera (at most three).
pub fn visible_faces(grid: &NodeGrid, block: &BlockState, camera: &Camera) -> Vec<VisibleFace> {
    let (lo, hi, _) = block_box(grid, block);
    let eye = camera.eye_km();
    let (_, _, forward) = camera.basis();
    let ortho = matches!(camera.projection, Projection::Orthographic { .. });
    Face::ALL
        .into_iter()
        .filter_map(|face| {
            let n = face.outward_normal();
            let p = if n.x + n.y + n.z > 0.0 { hi } else { lo };
            let facing = if ortho { -forward.dot(n) } else { (eye - p).dot(n) };
            (facing > FRONT_EPS).then(|| VisibleFace { face, corners: face_corners(face, lo, hi) })
        })
        .collect()
}

fn face_corners(face: Face, lo: DVec3, hi: DVec3) -> [DVec3; 4] {
    let n = face.outward_normal();
    let a = face.axis();
    let c = world_component(a);
    let fixed = if n[c] > 0.0 { hi[c] } else { lo[c] };
    let free: Vec<usize> = (0..3).filter(|&k| k != c).collect();
    let corner = |s: bool, t: bool| {
        let mut p = lo;
        p[c] = fixed;
        p[free[0]] = if s { hi[free[0]] } else { lo[free[0]] };
        p[free[1]] = if t { hi[free[1]] } else { lo[free[1]] };
        p
    };
    [corner(false, false), corner(true, false), corner(true, true), corner(false, true)]
}

/// What the pointer is over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    /// A block face.
    Face(Face),
    /// A free slice (by id).
    Slice(u32),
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

/// The quad of a free slice (world km): an axis slice's plane spans the cell box; an
/// oblique slice's bounding quad clipped to the box.
pub fn slice_outline(grid: &NodeGrid, o: &Orientation) -> Option<[DVec3; 4]> {
    match geom::axis_of(o) {
        Some((axis, index)) => Some(geom::axis_quad(grid, axis, index).corners()),
        None => {
            let plane = geom::oblique_of(o)?;
            let (_, q) = geom::oblique_polygon(grid, &plane)?;
            Some(q.corners())
        }
    }
}

/// The nearest visible face or free slice under `ray`. Within a hair of each other (a
/// slice lying on a face) the slice wins, so it can be dragged off the face.
pub fn hit_test(scene: &SceneInfo, state: &ViewState, ray: &Ray) -> Option<Hit> {
    let grid = &scene.grid;
    // WP-TOPO: on a curvilinear store faces and slices are drawn displaced by the relief;
    // hits are found by ray-marching the displaced surfaces (`svs_render::pick::march`)
    // and `point_km` is the displayed point (see [`flat_point`]).
    let hit_rect = |ray: &Ray, c: &[DVec3; 4]| match scene.topography.as_deref() {
        Some(t) => svs_render::pick::march(t, grid, ray, &svs_render::pick::quad_function(*c)),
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
    for f in visible_faces(grid, &state.block, &state.camera) {
        if let Some(t) = hit_rect(ray, &f.corners) {
            let hit = Hit {
                target: Target::Face(f.face),
                point_km: ray.origin_km + ray.dir * t,
                outline: f.corners,
            };
            consider(t, 0, hit);
        }
    }
    for s in state.slices.iter().filter(|s| s.visible) {
        let Some(outline) = slice_outline(grid, &s.orientation) else { continue };
        if let Some(t) = hit_rect(ray, &outline) {
            let p = ray.origin_km + ray.dir * t;
            // Oblique quads overhang the box: only hits inside it count.
            if geom::axis_of(&s.orientation).is_none() {
                let (lo, hi) = geom::cell_box_km(grid);
                let eps = DVec3::splat(1e-9);
                let p = flat_point(scene, p);
                if !(p.cmpge(lo - eps).all() && p.cmple(hi + eps).all()) {
                    continue;
                }
            }
            consider(t, 1, Hit { target: Target::Slice(s.id), point_km: p, outline });
        }
    }
    best.map(|b| b.2)
}

/// WP-TOPO: the flat index-space point of a displayed world point (km, true scale): the
/// inverse of the relief displacement on a curvilinear store, the point itself otherwise.
/// Cut and slice positions, and pick nodes, are index-space quantities.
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
pub fn drag_along(camera: &Camera, ray: &Ray, grab: DVec3, n: DVec3) -> Option<f64> {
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

/// km per physical pixel at the target's depth.
pub fn km_per_pixel(camera: &Camera, height_px: u32) -> f64 {
    let h = f64::from(height_px.max(1));
    match camera.projection {
        Projection::Perspective { fov_y_deg } => {
            2.0 * camera.distance_km * (0.5 * fov_y_deg.to_radians()).tan() / h
        }
        Projection::Orthographic { height_km } => height_km / h,
    }
}

/// R6: orbit sensitivity (degrees per logical point).
pub const ORBIT_DEG_PER_POINT: f64 = 0.3;

/// Orbit from `start` by a pointer move of `(dx, dy)` points: dragging right decreases yaw
/// (the scene turns with the pointer), dragging down raises the eye (pitch up), pitch
/// clamped to ±90°.
pub fn orbit(start: &Camera, dx: f64, dy: f64) -> (f64, f64) {
    let yaw = (start.yaw_deg - dx * ORBIT_DEG_PER_POINT).rem_euclid(360.0);
    let pitch = (start.pitch_deg + dy * ORBIT_DEG_PER_POINT).clamp(-90.0, 90.0);
    (yaw, pitch)
}

/// Pan from `start` by `(dx, dy)` physical pixels in a view `height_px` high: the target
/// moves opposite to the pointer in the view plane, so the scene follows the pointer.
pub fn pan(start: &Camera, dx_px: f64, dy_px: f64, height_px: u32) -> [f64; 3] {
    let k = km_per_pixel(start, height_px);
    let (r, u, _) = start.basis();
    let t = exaggerate(start, DVec3::from_array(start.target_km));
    let moved = t - r * (dx_px * k) + u * (dy_px * k);
    unexaggerate(start, moved).to_array()
}

/// Zoom by `factor` (< 1 closer) about the point under the pointer on the plane through
/// the target facing the camera: a homothety about that point, so it stays under the
/// pointer. Returns the new target, distance and projection.
pub fn zoom_towards(camera: &Camera, ray: &Ray, factor: f64) -> ([f64; 3], f64, Projection) {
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

/// The map-view yaw: map north up on screen (§17.2 `m`; R6 fix of the end-to-end review).
/// At pitch 90° the screen's up is (−sin yaw, −cos yaw, 0) and map north is
/// (−sin az, cos az, 0), so yaw = 180° − azimuth.
pub fn map_view_yaw(scene: &SceneInfo) -> f64 {
    (180.0 - scene.georef.azimuth_deg).rem_euclid(360.0)
}

/// A pick at a hit (§26.2: a marker with a position label): the snapped level-0 node.
pub fn pick_hit(scene: &SceneInfo, state: &ViewState, hit: &Hit) -> PickHit {
    let grid = &scene.grid;
    let p = hit.point_km;
    let flat = flat_point(scene, p);
    let node = [Axis::X, Axis::Y, Axis::Z]
        .map(|a| grid.plane_index(a, flat.to_array()).unwrap_or(0) as u32);
    let target = match hit.target {
        Target::Slice(id) => PickTarget::Slice { id },
        Target::Face(Face::Top)
            if state.layers.surface
                && state.block.clamped(grid.shape)[2][0] == 0
                && state.display.face_layer.is_wave() =>
        {
            PickTarget::Surface
        }
        Target::Face(_) => PickTarget::World,
    };
    PickHit {
        target,
        hit_km: p.to_array(),
        node,
        node_km: grid.node_world_km(node.map(|n| n as usize)).to_array(),
        rupture: None,
        grid: svs_session::PickGrid::locate(scene, node, p.to_array()),
    }
}

/// The normal (unit world direction) a slice moves along, and its axis if axis-aligned.
pub fn slice_normal(o: &Orientation) -> Option<(DVec3, Option<Axis>)> {
    match geom::axis_of(o) {
        Some((axis, _)) => {
            let mut n = DVec3::ZERO;
            n[world_component(axis)] = 1.0;
            Some((n, Some(axis)))
        }
        None => geom::oblique_of(o).map(|p| (p.axes()[2], None)),
    }
}

/// WP-TOPO2: segments per edge of a highlight outline drawn on the relief.
pub const OUTLINE_SEGMENTS: usize = 96;

/// WP-TOPO2: a flat outline (world km, index space) as drawn: on a curvilinear store each
/// edge is cut into [`OUTLINE_SEGMENTS`] pieces and displaced by the relief, so the hover
/// highlight follows the displaced face edges; otherwise the corners as they are. The
/// polyline is closed by the caller (first point not repeated).
pub fn shown_outline(scene: &SceneInfo, corners: &[DVec3]) -> Vec<DVec3> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn cam(yaw: f64, pitch: f64, ve: f64) -> Camera {
        Camera {
            target_km: [10.0, 20.0, -5.0],
            yaw_deg: yaw,
            pitch_deg: pitch,
            distance_km: 100.0,
            projection: Projection::Perspective { fov_y_deg: 40.0 },
            vertical_exaggeration: ve,
        }
    }

    #[test]
    fn drag_along_recovers_a_point_on_the_line_at_any_exaggeration() {
        for ve in [1.0, 2.0, 5.0] {
            let c = cam(30.0, 25.0, ve);
            let size = [800, 600];
            let grab = DVec3::new(12.0, 18.0, -3.0);
            for n in [DVec3::X, DVec3::NEG_Y, DVec3::Z] {
                let want = -2.5;
                let p = grab + n * want;
                let (px, _) = c.project(size, p.to_array());
                let ray = c.ray_through_pixel(size, px);
                let got = drag_along(&c, &ray, grab, n).unwrap();
                assert!((got - want).abs() < 1e-6, "ve {ve} n {n}: {got}");
            }
        }
    }

    #[test]
    fn zoom_keeps_the_point_under_the_pointer() {
        for projection in [
            Projection::Perspective { fov_y_deg: 40.0 },
            Projection::Orthographic { height_km: 80.0 },
        ] {
            let mut c = cam(200.0, 40.0, 2.0);
            c.projection = projection;
            let size = [800, 600];
            let px = [600.0, 150.0];
            let ray = c.ray_through_pixel(size, px);
            let (target_km, distance_km, projection) = zoom_towards(&c, &ray, 0.5);
            let c2 = Camera { target_km, distance_km, projection, ..c };
            // The point under the pointer on the target plane projects to the same pixel.
            let (_, _, f) = c.basis();
            let t = exaggerate(&c, DVec3::from_array(c.target_km));
            let (o, d) = (exaggerate(&c, ray.origin_km), exaggerate(&c, ray.dir));
            let p = unexaggerate(&c, o + d * ((t - o).dot(f) / d.dot(f)));
            let (q, _) = c2.project(size, p.to_array());
            assert!((q[0] - px[0]).abs() < 1e-6 && (q[1] - px[1]).abs() < 1e-6, "{q:?}");
            assert!((distance_km - 50.0).abs() < 1e-12);
        }
    }

    #[test]
    fn pan_moves_the_scene_with_the_pointer() {
        let c = cam(225.0, 35.0, 3.0);
        let size = [800, 600];
        let p = DVec3::from_array(c.target_km);
        let (a, _) = c.project(size, p.to_array());
        let target_km = pan(&c, 40.0, -25.0, size[1]);
        let c2 = Camera { target_km, ..c };
        let (b, _) = c2.project(size, p.to_array());
        assert!((b[0] - a[0] - 40.0).abs() < 1e-6 && (b[1] - a[1] + 25.0).abs() < 1e-6);
    }
}
