//! [`SceneInfo`]: what the session, renderer and GUI know about the open store ("grid,
//! levels, frame times, display defaults"), built once by [`crate::Hdf5Store::open`].

use crate::DisplayKind;
use crate::geometry::{NodeGrid, Sw4Georef};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The open store as the session sees it. Immutable for the life of a session.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneInfo {
    /// The scene's level-0 node grid: grid 0's, or for a multi-grid store the stacked scene
    /// grid ([`crate::stack::scene_grid`]).
    pub grid: NodeGrid,
    /// Georeference (azimuth for ENU, compass).
    pub georef: Sw4Georef,
    /// Grid 0's wavefield pyramid levels, level 0 first. The surface pyramid has the
    /// same levels with factors `[fi, fj, 1]` and shapes `[ni_L, nj_L, 1]`.
    pub levels: Vec<LevelInfo>,
    /// Grid 0's finest level with a volume; planes and statics are never requested
    /// finer (the top face's surface dataset still starts at level 0).
    pub volume_finest_level: u8,
    /// `/time/frame_s` (s).
    pub frame_times_s: Vec<f64>,
    /// Default normalisation per kind (`/display`).
    pub display: DisplayDefaults,
    /// `/display/lut/*`.
    pub luts: crate::Luts,
    /// `/material/vs` [p1, p99] (m/s); `None` without material.
    pub vs_range_m_s: Option<[f64; 2]>,
    /// Whether the top grid is curvilinear (topography).
    pub curvilinear: bool,
    /// `Some(window_s)` for an envelope store (`time_aggregate = "max"`): each frame is
    /// the per-node maximum over this window (the mean stored frame spacing).
    pub envelope_window_s: Option<f64>,
    /// Rupture products; `None` without `/rupture` (or without segments).
    pub rupture: Option<Arc<crate::RuptureData>>,
    /// The relief of a curvilinear store in scene space (drawn displaced); `None` for
    /// flat stores.
    pub topography: Option<Arc<crate::topo::Topography>>,
    /// The geographic context (`/context`); `None` without one.
    pub context: Option<Arc<crate::context::Context>>,
    /// The grids, top first ([`crate::stack`]); at least one.
    pub grids: Vec<crate::stack::GridInfo>,
}

impl SceneInfo {
    /// Whether the store has more than one grid.
    pub fn multi_grid(&self) -> bool {
        self.grids.len() > 1
    }

    /// The scene's parts, top down ([`crate::stack::parts`]).
    pub fn parts(&self) -> Vec<crate::stack::Part> {
        crate::stack::parts(&self.grids)
    }

    /// Number of frames.
    pub fn nt(&self) -> usize {
        self.frame_times_s.len()
    }

    /// the finest volume spacing (m, along i), coarser than the grid's when the
    /// volume starts above level 0.
    pub(crate) fn volume_spacing_m(&self) -> f64 {
        let l = usize::from(self.volume_finest_level).min(self.levels.len().saturating_sub(1));
        self.levels.get(l).map_or(self.grid.h_m[0], |l| l.h_m[0])
    }

    /// the stored resolutions, e.g. `"volume 400 m, surface 200 m"` (or
    /// `"volume and surface 200 m"` when equal), for the status line.
    pub fn resolution_note(&self) -> String {
        let (v, s) = (self.volume_spacing_m(), self.grid.h_m[0]);
        // Grids and the level-0 slab, e.g. "volume 200 m to 2.9 km, 400 m below,
        // surface 200 m" or "3 grids 200/400/800 m to 5.8 km, surface 200 m".
        let grids = &self.grids;
        if grids.len() > 1 {
            let hs: Vec<String> = grids
                .iter()
                .map(|g| {
                    let h = g
                        .levels
                        .get(usize::from(g.volume_finest_level))
                        .map_or(g.h_m(), |l| l.h_m[0]);
                    if g.has_slab() { format!("{:.0}+{h:.0}", g.h_m()) } else { format!("{h:.0}") }
                })
                .collect();
            let bottom = grids.last().map_or(0.0, |g| g.depth_bottom_m) / 1000.0;
            return format!(
                "{} grids {} m to {bottom:.1} km, surface {s:.0} m",
                grids.len(),
                hs.join("/")
            );
        }
        if let Some(g) = grids.first().filter(|g| g.has_slab()) {
            let d = g.layer_depth_m.get(g.level0_nk - 1).copied().unwrap_or(0.0) / 1000.0;
            return format!(
                "volume {:.0} m to {d:.1} km, {v:.0} m below, surface {s:.0} m",
                g.h_m()
            );
        }
        if v == s {
            format!("volume and surface {s:.0} m")
        } else {
            format!("volume {v:.0} m, surface {s:.0} m")
        }
    }
}

/// One wavefield pyramid level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelInfo {
    /// Level number L.
    pub level: u8,
    /// Cumulative per-axis factors from level 0 (the dataset's `factors` attribute).
    pub factors: [u32; 3],
    /// (ni_L, nj_L, nk_L).
    pub shape: [usize; 3],
    /// Spacing along (i, j, k) (m).
    pub h_m: [f64; 3],
}

impl LevelInfo {
    /// The level of `grid` (level 0) with cumulative `factors`.
    pub fn of(grid: &NodeGrid, level: u8, factors: [u32; 3]) -> LevelInfo {
        let g = grid.level_grid(factors);
        LevelInfo { level, factors, shape: g.shape, h_m: g.h_m }
    }

    /// Every level of `grid`'s pyramid.
    #[cfg(test)]
    pub(crate) fn pyramid(grid: &NodeGrid) -> Vec<LevelInfo> {
        crate::geometry::pyramid_factors(grid.shape)
            .into_iter()
            .enumerate()
            .map(|(l, f)| LevelInfo::of(grid, l as u8, f))
            .collect()
    }
}

/// Default normalisation of each display kind (`/display` attributes).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DisplayDefaults {
    /// `{kind}_vmax` (m/s).
    pub vmax: BTreeMap<DisplayKind, f64>,
    /// `surface_{kind}_vmax`.
    pub surface_vmax: BTreeMap<DisplayKind, f64>,
}
