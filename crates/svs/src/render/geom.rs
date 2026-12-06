//! Scene geometry shared by drawing and picking (f64, world km): the domain box, axis
//! slice quads (§3 plane poses).

use glam::DVec3;
use svs_store::{Axis, NodeGrid};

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

    /// The quad shrunk to an axis-aligned box `[lo, hi]` (componentwise clamp of its ends;
    /// for axis-aligned quads).
    pub(crate) fn clipped(&self, b: [[f64; 3]; 2]) -> Quad {
        let (lo, hi) = (DVec3::from_array(b[0]), DVec3::from_array(b[1]));
        let c = |p: DVec3| p.clamp(lo, hi);
        let corner = c(self.corner);
        Quad {
            corner,
            edge_x: c(self.corner + self.edge_x) - corner,
            edge_y: c(self.corner + self.edge_y) - corner,
        }
    }
}

/// The box drawn and clipped to is the level-0 **cell** box, the node box grown by
/// h/2 on every side, so axis-slice quads (which span whole cells, §3) end exactly on it.
pub(crate) fn cell_box_km(grid: &NodeGrid) -> (DVec3, DVec3) {
    let last = grid.shape.map(|n| n.saturating_sub(1) as u32);
    let (lo, hi) = node_box_km(grid, [0, 1, 2].map(|a| [0, last[a]]));
    // World (X, Y, Z) ↔ grid (j, i, k).
    let half = DVec3::new(grid.h_m[1], grid.h_m[0], grid.h_m[2]) / 2000.0;
    (lo - half, hi + half)
}

/// The world box (min, max km) of the level-0 nodes between index ranges `[lo, hi]` along
/// `[i, j, k]`.
pub(crate) fn node_box_km(grid: &NodeGrid, ranges: [[u32; 2]; 3]) -> (DVec3, DVec3) {
    let a = grid.node_world_km(ranges.map(|r| r[0] as usize));
    let b = grid.node_world_km(ranges.map(|r| r[1] as usize));
    (a.min(b), a.max(b))
}

/// The 12 edges of an axis-aligned box.
pub(crate) fn box_edges(lo: DVec3, hi: DVec3) -> [[DVec3; 2]; 12] {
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
}
