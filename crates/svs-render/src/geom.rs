//! Scene geometry shared by drawing and picking (f64, world km): the domain box, axis
//! slice quads (§3 plane poses) and oblique planes clipped to the box.

use glam::DVec3;
use svs_core::{Axis, NodeGrid, ObliquePlane};
use svs_session::Orientation;

/// A parallelogram: `corner + a·edge_x + b·edge_y` for a, b in [0, 1].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quad {
    /// Corner, world km.
    pub corner: DVec3,
    /// First edge (km vector).
    pub edge_x: DVec3,
    /// Second edge (km vector).
    pub edge_y: DVec3,
}

impl Quad {
    /// The four corners in order (corner, +x, +x+y, +y).
    pub fn corners(&self) -> [DVec3; 4] {
        let c = self.corner;
        [c, c + self.edge_x, c + self.edge_x + self.edge_y, c + self.edge_y]
    }
}

/// R4: the box drawn and clipped to is the level-0 **cell** box, the node box grown by
/// h/2 on every side, so axis-slice quads (which span whole cells, §3) end exactly on it.
pub fn cell_box_km(grid: &NodeGrid) -> (DVec3, DVec3) {
    let last = grid.shape.map(|n| n.saturating_sub(1));
    let a = grid.node_world_km([0, 0, 0]);
    let b = grid.node_world_km(last);
    // World (X, Y, Z) ↔ grid (j, i, k).
    let half = DVec3::new(grid.h_m[1], grid.h_m[0], grid.h_m[2]) / 2000.0;
    (a.min(b) - half, a.max(b) + half)
}

/// The 12 edges of an axis-aligned box.
pub fn box_edges(lo: DVec3, hi: DVec3) -> [[DVec3; 2]; 12] {
    let p = |i: u8| {
        DVec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        )
    };
    let pairs = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7), // along X
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7), // along Y
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7), // along Z
    ];
    pairs.map(|(a, b)| [p(a), p(b)])
}

/// Axis and level-0 index of an axis orientation; `None` for oblique.
pub fn axis_of(o: &Orientation) -> Option<(Axis, usize)> {
    match *o {
        Orientation::Depth { k } => Some((Axis::Z, k as usize)),
        Orientation::EastWest { i } => Some((Axis::X, i as usize)),
        Orientation::NorthSouth { j } => Some((Axis::Y, j as usize)),
        Orientation::Oblique { .. } => None,
    }
}

/// The oblique plane of an orientation; `None` for axis slices.
pub fn oblique_of(o: &Orientation) -> Option<ObliquePlane> {
    match *o {
        Orientation::Oblique { point_km, strike_deg, dip_deg } => {
            Some(ObliquePlane { point_km, strike_deg, dip_deg })
        }
        _ => None,
    }
}

/// The quad of the level-0 axis plane (§3: from `corner_km` over width × height cells).
/// The index is clamped to the grid.
pub fn axis_quad(grid: &NodeGrid, axis: Axis, index: usize) -> Quad {
    let index = index.min(grid.shape[axis.index()].saturating_sub(1));
    let pose = grid.plane_pose(axis, index);
    let [w, h] = pose.size;
    Quad {
        corner: pose.corner_km,
        edge_x: pose.axis_x * (w as f64 * pose.cell_km[0]),
        edge_y: pose.axis_y * (h as f64 * pose.cell_km[1]),
    }
}

/// An oblique plane clipped to the cell box: the polygon (ordered around the plane's
/// normal, counter-clockwise seen from +n) and its bounding quad along the plane's
/// (strike, up-dip) axes. `None` if the plane misses the box or the plane is invalid.
pub fn oblique_polygon(grid: &NodeGrid, plane: &ObliquePlane) -> Option<(Vec<DVec3>, Quad)> {
    plane.validate().ok()?;
    let [s, u, n] = plane.axes();
    let p0 = DVec3::from_array(plane.point_km);
    let (lo, hi) = cell_box_km(grid);
    let mut pts: Vec<DVec3> = Vec::new();
    for [a, b] in box_edges(lo, hi) {
        let (da, db) = (n.dot(a - p0), n.dot(b - p0));
        if (da > 0.0 && db > 0.0) || (da < 0.0 && db < 0.0) || da == db {
            continue;
        }
        let p = a + (b - a) * (da / (da - db));
        if !pts.iter().any(|q| (*q - p).length() < 1e-9) {
            pts.push(p);
        }
    }
    if pts.len() < 3 {
        return None;
    }
    let centre = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
    let angle = |p: &DVec3| {
        let d = *p - centre;
        d.dot(u).atan2(d.dot(s))
    };
    pts.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    let (mut smin, mut smax, mut umin, mut umax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in &pts {
        let d = *p - p0;
        smin = smin.min(d.dot(s));
        smax = smax.max(d.dot(s));
        umin = umin.min(d.dot(u));
        umax = umax.max(d.dot(u));
    }
    let quad = Quad {
        corner: p0 + s * smin + u * umin,
        edge_x: s * (smax - smin),
        edge_y: u * (umax - umin),
    };
    Some((pts, quad))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> NodeGrid {
        NodeGrid::isotropic(200.0, [6000.0, 6000.0, 0.0], [40, 36, 20])
    }

    #[test]
    fn cell_box_and_axis_quads_agree() {
        let g = grid();
        let (lo, hi) = cell_box_km(&g);
        assert!((lo - DVec3::new(5.9, 5.9, -3.9)).length() < 1e-12, "{lo}");
        assert!((hi - DVec3::new(13.1, 13.9, 0.1)).length() < 1e-12, "{hi}");
        let q = axis_quad(&g, Axis::Z, 0);
        assert!((q.corner - DVec3::new(5.9, 5.9, 0.0)).length() < 1e-12);
        assert!((q.corners()[2] - DVec3::new(13.1, 13.9, 0.0)).length() < 1e-12);
        // E–W section (constant i: world Y), spanning X and Z.
        let q = axis_quad(&g, Axis::X, 10);
        for c in q.corners() {
            assert!((c.y - 8.0).abs() < 1e-12);
        }
        assert!((q.edge_x - DVec3::new(7.2, 0.0, 0.0)).length() < 1e-12);
        assert!((q.edge_y - DVec3::new(0.0, 0.0, 4.0)).length() < 1e-12);
    }

    #[test]
    fn oblique_vertical_plane_is_a_rectangle() {
        let g = grid();
        // N–S vertical plane through world X = 9.5.
        let p = ObliquePlane { point_km: [9.5, 10.0, -2.0], strike_deg: 0.0, dip_deg: 90.0 };
        let (poly, quad) = oblique_polygon(&g, &p).unwrap();
        assert_eq!(poly.len(), 4);
        for v in &poly {
            assert!((v.x - 9.5).abs() < 1e-9);
        }
        assert!((quad.edge_x.length() - 8.0).abs() < 1e-9);
        assert!((quad.edge_y.length() - 4.0).abs() < 1e-9);
        // A plane missing the box.
        let miss = ObliquePlane { point_km: [50.0, 10.0, -2.0], ..p };
        assert!(oblique_polygon(&g, &miss).is_none());
        // A corner cut gives a triangle.
        let cut = ObliquePlane { point_km: [13.0, 13.8, -0.1], strike_deg: 315.0, dip_deg: 45.0 };
        let (poly, _) = oblique_polygon(&g, &cut).unwrap();
        assert_eq!(poly.len(), 3);
    }
}
