//! [`SceneInfo`]: what the session, renderer and GUI know about the open store
//! (DESIGN.md §10.3: "grid, levels, frame times, display defaults").
//!
//! R0: the design names `SceneInfo` without fields. It holds exactly what the pure reducer
//! needs (index clamping, time snapping, initial state, defaults, fingerprint matching for
//! `LoadView`) plus what `GET /info` reports (§13.2). The engine builds it once from the
//! store (`svs_store::scene_info`). All types here serialise, so `/info` can embed them.

use crate::DisplayKind;
use crate::geometry::{NodeGrid, Sw4Georef};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The open store as the session sees it. Immutable for the life of a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SceneInfo {
    /// Store path as opened.
    pub store_path: String,
    /// Identity of the store's data, for saved views (§12.5).
    pub fingerprint: StoreFingerprint,
    /// Root attribute `format_version`.
    pub format_version: u32,
    /// Level-0 node grid.
    pub grid: NodeGrid,
    /// Georeference (azimuth for ENU, compass).
    pub georef: Sw4Georef,
    /// Every wavefield pyramid level (§27.1), level 0 first. The surface pyramid has the
    /// same levels with factors `[fi, fj, 1]` and shapes `[ni_L, nj_L, 1]`.
    pub levels: Vec<LevelInfo>,
    /// §31: the finest level with a volume; planes and statics are never requested
    /// finer (the top face's surface dataset still starts at level 0).
    #[serde(default)]
    pub volume_finest_level: u8,
    /// `/time/frame_s` (s).
    pub frame_times_s: Vec<f64>,
    /// Default normalisation per kind (`/display`).
    pub display: DisplayDefaults,
    /// Statistics of `/velocity/stats`, keyed as the schema's `keys.stats`.
    pub stats: BTreeMap<String, f64>,
    /// `/material/vs` [p1, p99] (m/s); `None` without material.
    pub vs_range_m_s: Option<[f64; 2]>,
    /// `/material/vp` max (m/s), for the E2E wavefront bounds; `None` without material.
    pub vp_max_m_s: Option<f64>,
    /// Estimated maximum frequency (Hz).
    pub f_max_hz: f64,
    /// Whether the top grid is curvilinear (topography).
    pub curvilinear: bool,
    /// Rupture summary; `None` without `/rupture`.
    pub rupture: Option<RuptureSummary>,
    /// WP-TOPO: the relief of a curvilinear store (drawn displaced); `None` for flat
    /// stores, which draw exactly as before. Not serialised (`/info` reports
    /// `curvilinear`).
    #[serde(skip)]
    #[schemars(skip)]
    pub topography: Option<std::sync::Arc<crate::topo::Topography>>,
    /// WP-CTX2: the geographic context (`/context`); `None` without one. Not serialised
    /// (`context_summary` is).
    #[serde(skip)]
    #[schemars(skip)]
    pub context: Option<std::sync::Arc<crate::context::Context>>,
    /// WP-CTX2: counts and attribution of the context, for `/info`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_summary: Option<crate::context::ContextSummary>,
    /// WP-MG2: the grids, top first (DESIGN.md §32; [`crate::stack`]). For a multi-grid
    /// store `grid` is the stacked scene grid ([`crate::stack::scene_grid`]) and `levels`
    /// describe grid 0. Empty means one grid described by `grid`, `levels` and
    /// `volume_finest_level` without a slab ([`SceneInfo::grid_list`]).
    #[serde(default)]
    pub grids: Vec<crate::stack::GridInfo>,
}

impl SceneInfo {
    /// WP-MG2: the grids, top first; one grid derived from `grid`, `levels` and
    /// `volume_finest_level` when `grids` is empty.
    pub fn grid_list(&self) -> std::borrow::Cow<'_, [crate::stack::GridInfo]> {
        if self.grids.is_empty() {
            let g = crate::stack::GridInfo::single(
                self.grid,
                self.levels.clone(),
                self.volume_finest_level,
                if self.volume_finest_level == 0 { self.grid.shape[2] } else { 0 },
                None,
                self.curvilinear,
            );
            std::borrow::Cow::Owned(vec![g])
        } else {
            std::borrow::Cow::Borrowed(&self.grids)
        }
    }

    /// WP-MG2: whether the store has more than one grid.
    pub fn multi_grid(&self) -> bool {
        self.grids.len() > 1
    }

    /// WP-MG2: the scene's parts, top down ([`crate::stack::parts`]).
    pub fn parts(&self) -> Vec<crate::stack::Part> {
        crate::stack::parts(&self.grid_list())
    }

    /// Number of frames.
    pub fn nt(&self) -> usize {
        self.frame_times_s.len()
    }

    /// §31: the finest volume spacing (m, along i), coarser than the grid's when the
    /// volume starts above level 0.
    pub fn volume_spacing_m(&self) -> f64 {
        let l = usize::from(self.volume_finest_level).min(self.levels.len().saturating_sub(1));
        self.levels.get(l).map_or(self.grid.h_m[0], |l| l.h_m[0])
    }

    /// §31: the stored resolutions, e.g. `"volume 400 m, surface 200 m"` (or
    /// `"volume and surface 200 m"` when equal), for the status line.
    pub fn resolution_note(&self) -> String {
        let (v, s) = (self.volume_spacing_m(), self.grid.h_m[0]);
        // WP-MG2: grids and the level-0 slab, e.g. "volume 200 m to 2.9 km, 400 m below,
        // surface 200 m" or "3 grids 200/400/800 m to 5.8 km, surface 200 m".
        let grids = self.grid_list();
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

/// One wavefield pyramid level (§27.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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

    /// Every level of `grid`'s §27.1 pyramid.
    pub fn pyramid(grid: &NodeGrid) -> Vec<LevelInfo> {
        crate::geometry::pyramid_factors(grid.shape)
            .into_iter()
            .enumerate()
            .map(|(l, f)| LevelInfo::of(grid, l as u8, f))
            .collect()
    }
}

/// Default normalisation of each display kind (`/display` attributes).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DisplayDefaults {
    /// `{kind}_vmax` (m/s).
    pub vmax: BTreeMap<DisplayKind, f64>,
    /// `surface_{kind}_vmax`.
    pub surface_vmax: BTreeMap<DisplayKind, f64>,
}

/// Identity of a store's data (§12.5). Matching uses (`ssi_header_sha256`, `shape`,
/// `h_m`, `nt`); `path` and `format_version` are informational.
///
/// R0: defined here (re-exported by svs-session) because `SceneInfo` carries the open
/// store's fingerprint for the reducer's `LoadView` matching.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StoreFingerprint {
    /// Store path (informational).
    pub path: String,
    /// Format version (informational).
    pub format_version: u32,
    /// Root attribute `ssi_header_sha256`.
    pub ssi_header_sha256: String,
    /// Level-0 shape (ni, nj, nk).
    pub shape: [u32; 3],
    /// Node spacing (m).
    pub h_m: f64,
    /// Number of frames.
    pub nt: u32,
}

impl StoreFingerprint {
    /// Whether two fingerprints name the same data (§12.5).
    pub fn matches(&self, other: &StoreFingerprint) -> bool {
        self.ssi_header_sha256 == other.ssi_header_sha256
            && self.shape == other.shape
            && self.h_m == other.h_m
            && self.nt == other.nt
    }
}

/// Rupture summary for `/info`, `/rupture` and the reducer (§13.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RuptureSummary {
    /// Segments in fields-file order.
    pub segments: Vec<SegmentSummary>,
    /// Total cells over all segments.
    pub n_cells: u32,
    /// Hypocentre, world km.
    pub hypocentre_km: [f64; 3],
    /// Segment holding the hypocentre.
    pub hypocentre_segment: String,
    /// Max final slip (m).
    pub slip_max_m: f64,
    /// Seismic moment (N m) with each rigidity.
    pub m0_nm: MomentPair,
    /// First and last moment-rate sample times (s); the first may be negative.
    pub moment_rate_span_s: [f64; 2],
    /// Strike and dip of the hypocentre's segment (degrees), for the GUI's "oblique slice
    /// through the hypocentre" button (§17.1). R0: not a store attribute; derived from the
    /// segment's quads by the store reader.
    pub hypocentre_strike_dip_deg: [f64; 2],
}

/// One rupture segment in summaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SegmentSummary {
    /// Segment name.
    pub name: String,
    /// Occupied cells.
    pub n_cells: u32,
    /// Cell grid shape (n_dip, n_strike), from max `cell_ij` + 1.
    pub cell_grid_shape: [u32; 2],
}

/// Seismic moment with the generator's and SW4's rigidity (`m0_nm` of §13.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MomentPair {
    /// Generator rigidity (N m).
    pub generator: f64,
    /// SW4 model rigidity (N m).
    pub sw4: f64,
}
