//! The snapping helpers `clamp` uses (DESIGN.md §3), on [`SceneInfo`].
//!
//! The §3 formulas (rounding, clamping, node positions) come from svs-store
//! (`NodeGrid::{index_from_user, plane_index, fractional_index, try_user_position_km,
//! node_world_km}`), golden-tested against
//! Python. What stays here is what svs-store does not offer:
//! - whether a rounded index was clamped (svs-store clamps silently; `clamp` and the edits
//!   report clamps as notes);
//! - the domain box, its centre and radius;
//! - snapping a time to a frame (`SceneInfo` has frame times, svs-store no snapping).

use svs_store::{Axis, SceneInfo};

/// Words for notes and labels.
pub(crate) fn words(axis: Axis) -> &'static str {
    match axis {
        Axis::Z => "depth",
        Axis::X => "E–W",
        Axis::Y => "N–S",
    }
}

/// A world point whose coordinate along `axis` is the user position (depth positive down
/// is world −Z; E–W is world Y; N–S is world X).
fn world_at(axis: Axis, position_km: f64) -> [f64; 3] {
    match axis {
        Axis::Z => [0.0, 0.0, -position_km],
        Axis::X => [0.0, position_km, 0.0],
        Axis::Y => [position_km, 0.0, 0.0],
    }
}

/// Result of snapping a coordinate to a node index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snapped {
    /// The clamped index.
    pub index: u32,
    /// Whether the rounded index was outside `[0, n − 1]`.
    pub(crate) clamped: bool,
}

/// Number of level-0 nodes along `[i, j, k]` axis `a`.
pub(crate) fn n_nodes(scene: &SceneInfo, a: usize) -> usize {
    scene.grid.shape[a]
}

/// Whether svs-store's clamped index differs from the unclamped `floor(u + 0.5)`.
fn was_clamped(u: f64, index: usize) -> bool {
    (u + 0.5).floor() != index as f64
}

/// User position (km) of an axis plane (svs-store `user_position_km` at level 0).
///
/// Uses the checked `try_user_position_km`. Clamped states only ever hold clamped
/// indices, so the unchecked fallback (svs-store's linear extrapolation) is unreachable
/// from them; it exists so this function stays total.
pub(crate) fn user_position_km(scene: &SceneInfo, axis: Axis, index: u32) -> f64 {
    let i = index as usize;
    // A multi-grid scene's k is the stacked scene layer; its depth is the owning
    // grid's (mean) layer depth.
    if scene.multi_grid() && axis == Axis::Z {
        let k = i.min(scene.grid.shape[2].saturating_sub(1));
        return svs_store::stack::depth_of_scene_k(&scene.grids, k) / 1000.0;
    }
    scene
        .grid
        .try_user_position_km(axis, i)
        .unwrap_or_else(|_| scene.grid.user_position_km(axis, i))
}

/// Index of the plane nearest a user position (svs-store `index_from_user` at level 0),
/// with the clamp flag; `None` for non-finite input.
pub(crate) fn index_from_user(scene: &SceneInfo, axis: Axis, position_km: f64) -> Option<Snapped> {
    // A depth snaps to the nearest layer of the grid that owns it.
    if scene.multi_grid() && axis == Axis::Z {
        if !position_km.is_finite() {
            return None;
        }
        let z = position_km * 1000.0;
        let grids = &scene.grids;
        let k = svs_store::stack::scene_k_of_depth(grids, z);
        let last = grids.last().expect("grids");
        let bottom = last.layer_depth_m.last().copied().unwrap_or(0.0);
        let half = |g: &svs_store::GridInfo| 0.5 * g.h_m();
        let clamped = z < grids[0].layer_depth_m[0] - half(&grids[0]) || z > bottom + half(last);
        return Some(Snapped { index: k as u32, clamped });
    }
    let index = scene.grid.index_from_user(axis, position_km).ok()?;
    let u = scene.grid.fractional_index(axis, world_at(axis, position_km));
    Some(Snapped { index: index as u32, clamped: was_clamped(u, index) })
}

/// World position (km) of level-0 node (i, j, k) (svs-store `node_world_km`).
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

/// Frame of a time ( floor(u + 0.5) on the frame index), clamped. `None` for a
/// non-finite time or a scene without frames.
///
/// Frames are uniform (t_n = t_first + n·dt), so u = (t − t_0)/dt with
/// dt = (t_last − t_0)/(nt − 1). With one frame every time maps to it.
pub fn frame_of_time(scene: &SceneInfo, time_s: f64) -> Option<Snapped> {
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
