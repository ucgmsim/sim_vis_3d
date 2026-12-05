//! Grid facts the reducer needs (DESIGN.md §3), on [`SceneInfo`].
//!
//! The §3 formulas (rounding, clamping, node positions) come from svs-core
//! (`NodeGrid::{index_from_user, plane_index, fractional_index, try_user_position_km,
//! node_world_km}`), golden-tested against
//! Python. What stays here is what svs-core does not offer:
//! - whether a rounded index was clamped (svs-core clamps silently; the reducer must
//!   report clamps as notes, §12.2);
//! - the domain box, its centre and radius;
//! - snapping a time to a frame (`SceneInfo` has frame times, svs-core no snapping).

use crate::state::Orientation;
use svs_core::{Axis, SceneInfo, SliceKind};

/// An axis slice kind, in user terms (§13.1); a thin wrapper over svs-core's [`SliceKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AxisKind {
    /// Depth slice: index k, position = depth (km, positive down).
    Depth,
    /// East–west section: index i, position = world Y (km).
    EastWest,
    /// North–south section: index j, position = world X (km).
    NorthSouth,
}

impl AxisKind {
    fn slice_kind(self) -> SliceKind {
        match self {
            AxisKind::Depth => SliceKind::Depth,
            AxisKind::EastWest => SliceKind::Ew,
            AxisKind::NorthSouth => SliceKind::Ns,
        }
    }

    fn axis(self) -> Axis {
        self.slice_kind().axis()
    }

    /// Index of this axis in `[i, j, k]`.
    pub(crate) fn ijk(self) -> usize {
        self.axis().index()
    }

    /// Words for notes and labels.
    pub(crate) fn words(self) -> &'static str {
        match self {
            AxisKind::Depth => "depth",
            AxisKind::EastWest => "E–W",
            AxisKind::NorthSouth => "N–S",
        }
    }

    /// Kind and index of an orientation.
    pub(crate) fn of(o: &Orientation) -> (AxisKind, u32) {
        match *o {
            Orientation::Depth { k } => (AxisKind::Depth, k),
            Orientation::EastWest { i } => (AxisKind::EastWest, i),
            Orientation::NorthSouth { j } => (AxisKind::NorthSouth, j),
        }
    }

    /// The orientation at `index`.
    pub(crate) fn orientation(self, index: u32) -> Orientation {
        match self {
            AxisKind::Depth => Orientation::Depth { k: index },
            AxisKind::EastWest => Orientation::EastWest { i: index },
            AxisKind::NorthSouth => Orientation::NorthSouth { j: index },
        }
    }

    /// A world point whose coordinate along this kind's normal is the user position
    /// (depth positive down is world −Z; E–W is world Y; N–S is world X).
    fn world_at(self, position_km: f64) -> [f64; 3] {
        match self {
            AxisKind::Depth => [0.0, 0.0, -position_km],
            AxisKind::EastWest => [0.0, position_km, 0.0],
            AxisKind::NorthSouth => [position_km, 0.0, 0.0],
        }
    }
}

/// Result of snapping a coordinate to a node index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Snapped {
    /// The clamped index.
    pub index: u32,
    /// Whether the rounded index was outside `[0, n − 1]`.
    pub clamped: bool,
}

/// Number of level-0 nodes along `[i, j, k]` axis `a`.
pub(crate) fn n_nodes(scene: &SceneInfo, a: usize) -> usize {
    scene.grid.shape[a]
}

/// Whether svs-core's clamped index differs from the unclamped `floor(u + 0.5)`.
fn was_clamped(u: f64, index: usize) -> bool {
    (u + 0.5).floor() != index as f64
}

/// User position (km) of an axis plane (svs-core `user_position_km` at level 0).
///
/// Uses the checked `try_user_position_km`. The reducer only ever holds clamped
/// indices, so the unchecked fallback (svs-core's linear extrapolation) is unreachable
/// from reduced states; it exists so this function stays total.
pub(crate) fn user_position_km(scene: &SceneInfo, kind: AxisKind, index: u32) -> f64 {
    let (axis, i) = (kind.axis(), index as usize);
    // A multi-grid scene's k is the stacked scene layer; its depth is the owning
    // grid's (mean) layer depth.
    if scene.multi_grid() && kind == AxisKind::Depth {
        let k = i.min(scene.grid.shape[2].saturating_sub(1));
        return svs_core::stack::depth_of_scene_k(&scene.grids, k) / 1000.0;
    }
    scene
        .grid
        .try_user_position_km(axis, i)
        .unwrap_or_else(|_| scene.grid.user_position_km(axis, i))
}

/// Index of the plane nearest a user position (svs-core `index_from_user` at level 0),
/// with the clamp flag; `None` for non-finite input.
pub(crate) fn index_from_user(
    scene: &SceneInfo,
    kind: AxisKind,
    position_km: f64,
) -> Option<Snapped> {
    // A depth snaps to the nearest layer of the grid that owns it (§32.4).
    if scene.multi_grid() && kind == AxisKind::Depth {
        if !position_km.is_finite() {
            return None;
        }
        let z = position_km * 1000.0;
        let grids = &scene.grids;
        let k = svs_core::stack::scene_k_of_depth(grids, z);
        let last = grids.last().expect("grids");
        let bottom = last.layer_depth_m.last().copied().unwrap_or(0.0);
        let half = |g: &svs_core::GridInfo| 0.5 * g.h_m();
        let clamped = z < grids[0].layer_depth_m[0] - half(&grids[0]) || z > bottom + half(last);
        return Some(Snapped { index: k as u32, clamped });
    }
    let index = scene.grid.index_from_user(kind.slice_kind(), position_km).ok()?;
    let u = scene.grid.fractional_index(kind.axis(), kind.world_at(position_km));
    Some(Snapped { index: index as u32, clamped: was_clamped(u, index) })
}

/// World position (km) of level-0 node (i, j, k) (svs-core `node_world_km`).
pub(crate) fn node_world_km(scene: &SceneInfo, node: [u32; 3]) -> [f64; 3] {
    scene.grid.node_world_km(node.map(|n| n as usize)).to_array()
}

/// World bounding box of the level-0 nodes, (min, max) km.
pub(crate) fn domain_box_km(scene: &SceneInfo) -> ([f64; 3], [f64; 3]) {
    let last = scene.grid.shape.map(|n| n.saturating_sub(1) as u32);
    let a = node_world_km(scene, [0, 0, 0]);
    let b = node_world_km(scene, last);
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for d in 0..3 {
        lo[d] = a[d].min(b[d]);
        hi[d] = a[d].max(b[d]);
    }
    (lo, hi)
}

/// Centre of the domain box (km).
pub(crate) fn domain_centre_km(scene: &SceneInfo) -> [f64; 3] {
    let (lo, hi) = domain_box_km(scene);
    [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]
}

/// Half the diagonal of the domain box (km); at least 1 m so framing never divides by 0.
pub(crate) fn domain_radius_km(scene: &SceneInfo) -> f64 {
    let (lo, hi) = domain_box_km(scene);
    let d2: f64 = (0..3).map(|d| (hi[d] - lo[d]).powi(2)).sum();
    (0.5 * d2.sqrt()).max(1e-3)
}

/// `floor(u + 0.5)` clamped to `[0, n − 1]`, with the clamp flag.
fn snap_u(u: f64, n: usize) -> Option<Snapped> {
    if !u.is_finite() {
        return None;
    }
    let r = (u + 0.5).floor();
    let c = r.clamp(0.0, n.saturating_sub(1) as f64);
    Some(Snapped { index: c as u32, clamped: c != r })
}

/// Frame of a time (§12.2: floor(u + 0.5) on the frame index), clamped. `None` for a
/// non-finite time or a scene without frames.
///
/// Frames are uniform (§5.2: t_n = t_first + n·dt), so u = (t − t_0)/dt with
/// dt = (t_last − t_0)/(nt − 1). With one frame every time maps to it.
pub(crate) fn frame_of_time(scene: &SceneInfo, time_s: f64) -> Option<Snapped> {
    let ft = &scene.frame_times_s;
    if !time_s.is_finite() || ft.is_empty() {
        return None;
    }
    if ft.len() == 1 {
        return Some(Snapped { index: 0, clamped: time_s != ft[0] });
    }
    let dt = (ft[ft.len() - 1] - ft[0]) / (ft.len() - 1) as f64;
    snap_u((time_s - ft[0]) / dt, ft.len())
}

/// Time of a frame (s); 0 for a scene without frames.
pub(crate) fn frame_time(scene: &SceneInfo, frame: u32) -> f64 {
    scene.frame_times_s.get(frame as usize).copied().unwrap_or(0.0)
}
