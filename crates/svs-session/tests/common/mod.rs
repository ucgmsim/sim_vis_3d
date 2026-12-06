//! Shared fixtures: `SceneInfo` literals.

#![allow(dead_code)]

use std::collections::BTreeMap;
use svs_core::{
    DisplayDefaults, GridInfo, LevelInfo, MomentPair, NodeGrid, RuptureSummary, SegmentSummary,
    Sw4Georef,
};
use svs_session::*;

/// Number of frames of [`scene`].
pub(crate) const NT: usize = 40;
/// Frame interval of [`scene`] (exact in binary, so half-way times are exact).
pub(crate) const DT: f64 = 0.25;

/// A small analytic-like scene: h = 200 m, origin 0, (ni, nj, nk) = (41, 36, 21), so world
/// Y ∈ [0, 8] km, X ∈ [0, 7] km, depth ∈ [0, 4] km; 40 frames at t_n = 0.25 (n + 1) s
/// (no t = 0 frame); 3 pyramid levels; a rupture with one segment and the
/// hypocentre at world (3.1, 4.3, −2.5) km (half-way between nodes on X and Y).
pub(crate) fn scene() -> SceneInfo {
    let shape = [41usize, 36, 21];
    let h = 200.0;
    let mut vmax = BTreeMap::new();
    for k in DisplayKind::ALL {
        vmax.insert(*k, 0.1);
    }
    with_grid0(SceneInfo {
        store_path: "/tmp/test.svs.h5".into(),
        format_version: 1,
        grid: NodeGrid::isotropic(h, [0.0, 0.0, 0.0], shape),
        georef: Sw4Georef {
            azimuth_deg: 30.0,
            lon_lat_origin: [172.0, -43.0],
            projection: "+proj=tmerc".into(),
        },
        levels: (0..3u8)
            .map(|l| LevelInfo {
                level: l,
                factors: [1 << l; 3],
                shape: shape.map(|n| n.div_ceil(1 << l)),
                h_m: [h * f64::from(1u32 << l); 3],
            })
            .collect(),
        volume_finest_level: 0,
        frame_times_s: (0..NT).map(|n| DT * (n as f64 + 1.0)).collect(),
        display: DisplayDefaults { vmax: vmax.clone(), surface_vmax: vmax },
        stats: BTreeMap::new(),
        vs_range_m_s: Some([500.0, 3500.0]),
        vp_max_m_s: Some(6000.0),
        f_max_hz: 2.0,
        curvilinear: false,
        topography: None,
        context: None,
        context_summary: None,
        grids: Vec::new(),
        rupture: Some(RuptureSummary {
            segments: vec![SegmentSummary {
                name: "seg0".into(),
                n_cells: 200,
                cell_grid_shape: [10, 20],
            }],
            n_cells: 200,
            hypocentre_km: [3.1, 4.3, -2.5],
            hypocentre_segment: "seg0".into(),
            slip_max_m: 1.2,
            m0_nm: MomentPair { generator: 1e17, sw4: 1.02e17 },
            moment_rate_span_s: [-4.0, 12.0],
        }),
    })
}

/// `s` with its one grid described by `grid` and `levels`.
fn with_grid0(mut s: SceneInfo) -> SceneInfo {
    s.grids = vec![GridInfo::new(s.grid, s.levels.clone(), 0, s.grid.shape[2], None, false)];
    s
}

/// A different store of the same region: a `coarse` copy (h = 400 m, half the nodes,
/// half the frames at twice the interval), no rupture.
pub(crate) fn coarse_scene() -> SceneInfo {
    let mut s = scene();
    s.grid = NodeGrid::isotropic(400.0, [0.0, 0.0, 0.0], [21, 18, 11]);
    s.levels.truncate(2);
    s.frame_times_s = (0..NT / 2).map(|n| 2.0 * DT * (n as f64 + 1.0)).collect();
    s.rupture = None;
    with_grid0(s)
}
