//! WP-MG2: the scene as a stack of grids and parts (DESIGN.md §32).
//!
//! A store holds one grid (format 2) or several mesh-refinement grids stacked in depth
//! (format 3, grid 0 on top). Within a grid whose volume starts above level 0
//! (`volume_finest_level` N > 0) the leading `level0_nk` layers also have level 0 (the
//! slab). The viewer draws the stack in one *scene index space*:
//!
//! - laterally the top grid's level-0 lattice (world X, Y are true km);
//! - vertically the *scene k*: grid n's level-0 layer k is scene layer `k_offset(n) + k`,
//!   the grids' layers concatenated top down. Each scene layer is drawn at the nominal
//!   flat depth `z0 + k·h0` of the top grid and moved to its true depth by the relief
//!   model ([`Topography`]), whose layer profile d(k), w(k) is the concatenation of every
//!   grid's (a Cartesian grid has w = 0). A flat multi-grid store therefore carries a
//!   relief with zero elevation that only remaps depth.
//!
//! Each grid has a *flat* node grid ([`GridInfo::flat`]): its own lateral origin and
//! spacing, and along k the scene's flat spacing from its scene offset, so the texture of
//! any of its levels is an affine function of the flat world position (the renderer's
//! `level_affine` and `plane_affine` apply unchanged).
//!
//! A *part* is a grid, or within a grid the slab (level 0, k < `level0_nk`) and the rest.
//! Parts meet at fractional scene k: grids at the shared interface layer (the upper grid's
//! last layer, `interface_layer = "upper"`), slab and rest half-way between the last slab
//! layer and the next.
//!
//! A single-grid store without a slab is one part, and its scene index space is exactly
//! its level-0 index space.

use crate::geometry::NodeGrid;
use crate::scene::LevelInfo;
use crate::topo::Topography;
use serde::{Deserialize, Serialize};

/// One grid of the scene (the `/grids/{n}` attributes of a format-3 store, or the single
/// grid of a format-2 store).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GridInfo {
    /// Grid number, 0 for the top grid, increasing downwards.
    pub n: u8,
    /// Level-0 node grid in SW4 metres: node (i, j, k) at `origin_m + (i, j, k)·h_m`
    /// (nominal z for a curvilinear grid). Lateral origins differ between grids.
    pub grid: NodeGrid,
    /// Its pyramid, level 0 first (shapes with the full nk).
    pub levels: Vec<LevelInfo>,
    /// Finest level with a whole volume (`volume_finest_level`).
    pub volume_finest_level: u8,
    /// Level-0 layers stored (k < this): nk when `volume_finest_level` is 0, the slab's
    /// `level0_nk` otherwise, 0 without a slab.
    pub level0_nk: usize,
    /// Whether the grid is curvilinear.
    pub curvilinear: bool,
    /// SW4 z of the grid's upper bound (m): it owns `depth_top_m < z <= depth_bottom_m`
    /// (grid 0 also everything above, the last grid everything below).
    pub depth_top_m: f64,
    /// SW4 z of the grid's lower bound (m, inclusive).
    pub depth_bottom_m: f64,
    /// Mean SW4 z of each level-0 layer (m, down), increasing.
    pub layer_depth_m: Vec<f64>,
    /// Scene k of the grid's layer 0.
    pub k_offset: usize,
    /// w(k) of a curvilinear grid below the top (`/grids/{n}/grid/layer_weight`); `None`
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_weight: Option<Vec<f32>>,
}

impl GridInfo {
    /// The single grid of a format-2 store (scene k = level-0 k).
    pub fn single(
        grid: NodeGrid,
        levels: Vec<LevelInfo>,
        volume_finest_level: u8,
        level0_nk: usize,
        layer_depth_m: Option<Vec<f64>>,
        curvilinear: bool,
    ) -> GridInfo {
        let nk = grid.shape[2];
        let layer_depth_m = layer_depth_m.unwrap_or_else(|| {
            (0..nk).map(|k| grid.origin_m[2] + k as f64 * grid.h_m[2]).collect()
        });
        let level0_nk = level0_nk.min(nk);
        GridInfo {
            n: 0,
            depth_top_m: layer_depth_m.first().copied().unwrap_or(0.0),
            depth_bottom_m: layer_depth_m.last().copied().unwrap_or(0.0),
            grid,
            levels,
            volume_finest_level,
            level0_nk,
            curvilinear,
            layer_depth_m,
            k_offset: 0,
            layer_weight: None,
        }
    }

    /// Level-0 spacing (m).
    pub fn h_m(&self) -> f64 {
        self.grid.h_m[0]
    }

    /// Whether level 0 is stored for only some layers (a slab, or a `small` store's
    /// shallow `/vol0`).
    pub fn has_slab(&self) -> bool {
        self.level0_nk > 0 && self.level0_nk < self.grid.shape[2]
    }

    /// Whether `level` is stored for at least some layers of this grid.
    pub fn level_stored(&self, level: u8) -> bool {
        usize::from(level) < self.levels.len()
            && (level >= self.volume_finest_level || (level == 0 && self.level0_nk > 0))
    }

    /// The grid placed in the scene's flat index space: lateral origin and spacing its
    /// own, along k the scene's flat spacing `scene.h_m[2]` from its scene offset.
    pub fn flat(&self, scene: &NodeGrid) -> NodeGrid {
        let g = &self.grid;
        NodeGrid {
            h_m: [g.h_m[0], g.h_m[1], scene.h_m[2]],
            origin_m: [
                g.origin_m[0],
                g.origin_m[1],
                scene.origin_m[2] + self.k_offset as f64 * scene.h_m[2],
            ],
            shape: g.shape,
        }
    }

    /// The level grid (in the flat scene space) of `level`.
    pub fn flat_level(&self, scene: &NodeGrid, level: u8) -> NodeGrid {
        let f = self.levels.get(usize::from(level)).map_or([1 << level.min(31); 3], |l| l.factors);
        self.flat(scene).level_grid(f)
    }

    /// The local layer nearest SW4 z (m) inside this grid (`ViewStore.locate_depth`):
    /// Cartesian `clamp(round((z − z0)/h))`, curvilinear the nearest mean layer depth.
    pub fn layer_of_depth(&self, z_m: f64) -> usize {
        let nk = self.grid.shape[2];
        if !self.curvilinear {
            let u = ((z_m - self.grid.origin_m[2]) / self.grid.h_m[2] + 0.5).floor();
            return u.clamp(0.0, (nk - 1) as f64) as usize;
        }
        let mut best = (f64::INFINITY, 0usize);
        for (k, &d) in self.layer_depth_m.iter().enumerate() {
            let e = (d - z_m).abs();
            if e < best.0 {
                best = (e, k);
            }
        }
        best.1
    }
}

/// A part of the scene: a grid, or the slab or the rest of a grid with a slab.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Part {
    /// Grid number.
    pub grid: u8,
    /// Whether this is a slab part (level 0 stored here).
    pub slab: bool,
    /// The part's scene-k range `[top, bottom]` (fractional; ±∞ at the stack's ends).
    pub k_range: [f64; 2],
}

impl Part {
    /// Whether `level` may be drawn in this part: level 0 only where it is stored, never a
    /// level the grid lacks.
    pub fn allows(&self, g: &GridInfo, level: u8) -> bool {
        if usize::from(level) >= g.levels.len() {
            return false;
        }
        if level == 0 {
            return if g.has_slab() { self.slab } else { g.level0_nk > 0 };
        }
        level >= g.volume_finest_level
    }

    /// The level this part draws for a wanted level: the wanted one if allowed, else the
    /// next coarser allowed one (the coarsest at worst).
    pub fn level_for(&self, g: &GridInfo, wanted: u8) -> u8 {
        let coarsest = g.levels.len().saturating_sub(1) as u8;
        let w = wanted.min(coarsest);
        (w..=coarsest).find(|&l| self.allows(g, l)).unwrap_or(coarsest)
    }

    /// The part's flat world z range (km, `[low, high]`) on the scene grid, clamped to
    /// `[z_lo, z_hi]`.
    pub fn z_range_km(&self, scene: &NodeGrid, z_lo: f64, z_hi: f64) -> [f64; 2] {
        let z = |k: f64| -(scene.origin_m[2] + k * scene.h_m[2]) / 1000.0;
        let top = if self.k_range[0].is_finite() { z(self.k_range[0]).min(z_hi) } else { z_hi };
        let bot = if self.k_range[1].is_finite() { z(self.k_range[1]).max(z_lo) } else { z_lo };
        [bot, top]
    }
}

/// The parts of a stack of grids, top down.
pub fn parts(grids: &[GridInfo]) -> Vec<Part> {
    let mut out = Vec::new();
    let last = grids.len().saturating_sub(1);
    for (n, g) in grids.iter().enumerate() {
        let nk = g.grid.shape[2];
        let top = if n == 0 { f64::NEG_INFINITY } else { g.k_offset as f64 - 1.0 };
        let bottom = if n == last { f64::INFINITY } else { (g.k_offset + nk - 1) as f64 };
        if g.has_slab() {
            let b = (g.k_offset + g.level0_nk) as f64 - 0.5;
            out.push(Part { grid: g.n, slab: true, k_range: [top, b] });
            out.push(Part { grid: g.n, slab: false, k_range: [b, bottom] });
        } else {
            out.push(Part { grid: g.n, slab: false, k_range: [top, bottom] });
        }
    }
    out
}

/// The grid and local layer of scene layer `k` (clamped to the stack).
pub fn grid_of_scene_k(grids: &[GridInfo], k: usize) -> (usize, usize) {
    for (n, g) in grids.iter().enumerate().rev() {
        if k >= g.k_offset {
            return (n, (k - g.k_offset).min(g.grid.shape[2] - 1));
        }
    }
    (0, 0)
}

/// The grid and local layer that own SW4 z (m) (DESIGN.md §32.4, `ViewStore.locate_depth`):
/// grid n owns `depth_top_m < z <= depth_bottom_m`, grid 0 also every z above.
pub fn locate_depth(grids: &[GridInfo], z_m: f64) -> (usize, usize) {
    let mut n = 0;
    for (m, g) in grids.iter().enumerate().skip(1) {
        if z_m > g.depth_top_m {
            n = m;
        }
    }
    (n, grids[n].layer_of_depth(z_m))
}

/// Scene k of SW4 z (m): the owning grid's nearest layer.
pub fn scene_k_of_depth(grids: &[GridInfo], z_m: f64) -> usize {
    let (n, k) = locate_depth(grids, z_m);
    grids[n].k_offset + k
}

/// Mean SW4 z (m) of scene layer `k`.
pub fn depth_of_scene_k(grids: &[GridInfo], k: usize) -> f64 {
    let (n, kl) = grid_of_scene_k(grids, k);
    grids[n].layer_depth_m[kl]
}

/// The scene's node grid of a stack: the top grid laterally, `Σ nk` scene layers at the
/// top grid's spacing.
pub fn scene_grid(grids: &[GridInfo]) -> NodeGrid {
    let g0 = &grids[0].grid;
    let nk = grids.iter().map(|g| g.grid.shape[2]).sum();
    NodeGrid { h_m: g0.h_m, origin_m: g0.origin_m, shape: [g0.shape[0], g0.shape[1], nk] }
}

/// The relief of a multi-grid stack (see the module docs): the top grid's elevation (zero
/// for a flat top grid) and every grid's layer profile concatenated; a Cartesian grid has
/// w = 0 and d = its layer depths; a curvilinear grid below the top keeps its own d and w
/// against the top grid's elevation (DESIGN.md §32.5: no real file with two curvilinear
/// grids exists to check against).
pub fn stack_topography(
    grids: &[GridInfo],
    top: Option<&Topography>,
) -> Result<Topography, String> {
    let scene = scene_grid(grids);
    let [ni, nj, _] = scene.shape;
    let elevation = match top {
        Some(t) => t.levels[0].elevation_m.clone(),
        None => vec![0.0; ni * nj],
    };
    let mut depth = Vec::with_capacity(scene.shape[2]);
    let mut weight = Vec::with_capacity(scene.shape[2]);
    for (n, g) in grids.iter().enumerate() {
        match (n, top) {
            (0, Some(t)) => {
                depth.extend_from_slice(&t.layer_depth_m);
                weight.extend_from_slice(&t.layer_weight);
            }
            _ => {
                depth.extend(g.layer_depth_m.iter().map(|&d| d as f32));
                match &g.layer_weight {
                    Some(w) if n > 0 && w.len() == g.grid.shape[2] => weight.extend_from_slice(w),
                    _ => weight.extend(std::iter::repeat_n(0.0f32, g.grid.shape[2])),
                }
            }
        }
    }
    Topography::new(scene, elevation, depth, Some(weight))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: u8, h: f64, origin: [f64; 3], shape: [usize; 3], k_offset: usize) -> GridInfo {
        let g = NodeGrid::isotropic(h, origin, shape);
        let mut info = GridInfo::single(g, LevelInfo::pyramid(&g), 0, shape[2], None, false);
        info.n = n;
        info.k_offset = k_offset;
        info.depth_top_m = origin[2] - h;
        info.depth_bottom_m = origin[2] + (shape[2] - 1) as f64 * h;
        info
    }

    #[test]
    fn parts_and_depths_of_a_stack() {
        let mut g0 = grid(0, 200.0, [0.0; 3], [10, 10, 6], 0);
        g0.depth_top_m = 0.0;
        g0.levels =
            vec![LevelInfo::of(&g0.grid, 0, [1, 1, 1]), LevelInfo::of(&g0.grid, 1, [2, 2, 2])];
        g0.volume_finest_level = 1;
        g0.level0_nk = 4;
        let g1 = grid(1, 400.0, [0.0, 0.0, 1400.0], [5, 5, 4], 6);
        let grids = vec![g0, g1];
        let p = parts(&grids);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].k_range, [f64::NEG_INFINITY, 3.5]);
        assert_eq!(p[1].k_range, [3.5, 5.0]);
        assert_eq!(p[2].k_range, [5.0, f64::INFINITY]);
        assert_eq!(locate_depth(&grids, 1000.0), (0, 5));
        assert_eq!(locate_depth(&grids, 1001.0), (1, 0));
        assert_eq!(locate_depth(&grids, 2600.0), (1, 3));
        assert_eq!(scene_k_of_depth(&grids, 1800.0), 7);
        assert_eq!(depth_of_scene_k(&grids, 7), 1800.0);
        assert_eq!(scene_grid(&grids).shape, [10, 10, 10]);
        let t = stack_topography(&grids, None).unwrap();
        assert_eq!(t.layer_depth_m[6], 1400.0);
        // The flat scene layer 7 is drawn at its true depth.
        let s = scene_grid(&grids);
        let p7 = t.displace_km(s.node_world_km([0, 0, 7]));
        assert!((p7.z + 1.8).abs() < 1e-9, "{p7}");
        // The lower grid's flat grid puts its layer 0 at scene layer 6.
        let f = grids[1].flat(&s);
        assert_eq!(f.node_world_km([0, 0, 0]).z, s.node_world_km([0, 0, 6]).z);
        assert!(p[0].allows(&grids[0], 0) && !p[1].allows(&grids[0], 0));
        assert_eq!(p[1].level_for(&grids[0], 0), 1);
    }
}
