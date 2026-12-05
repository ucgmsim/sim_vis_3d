//! `SceneInfo` from a store.
//!
//! R5: `svs_store::scene_info` is WP-R2's and still `todo!()`; the engine needs one now, so
//! it builds it here from `meta()` and `rupture()` (as svs-render's test fixture does).

use svs_core::{MomentPair, RuptureSummary, SceneInfo, SegmentSummary, StoreFingerprint};
use svs_store::SceneStore;

/// The session's view of a store.
pub fn scene_info(store: &dyn SceneStore) -> SceneInfo {
    let m = store.meta();
    let rupture = store.rupture().filter(|r| !r.segments.is_empty()).map(|r| {
        let segments: Vec<SegmentSummary> = r
            .segments
            .iter()
            .map(|seg| SegmentSummary {
                name: seg.name.clone(),
                n_cells: seg.n_cells() as u32,
                cell_grid_shape: seg
                    .cell_ij
                    .iter()
                    .fold([0u32; 2], |a, c| [a[0].max(c[0] + 1), a[1].max(c[1] + 1)]),
            })
            .collect();
        let hypo =
            r.segments.iter().find(|s| s.name == r.hypocentre_segment).unwrap_or(&r.segments[0]);
        RuptureSummary {
            n_cells: segments.iter().map(|s| s.n_cells).sum(),
            segments,
            hypocentre_km: r.hypocentre_km,
            hypocentre_segment: r.hypocentre_segment.clone(),
            slip_max_m: r.slip_max_m,
            m0_nm: MomentPair { generator: r.m0_generator_nm, sw4: r.m0_sw4_nm },
            moment_rate_span_s: [
                r.moment_time_s.first().copied().unwrap_or(0.0),
                r.moment_time_s.last().copied().unwrap_or(0.0),
            ],
            hypocentre_strike_dip_deg: strike_dip(&hypo.quad_vertices_km),
        }
    });
    SceneInfo {
        store_path: m.path.clone(),
        fingerprint: StoreFingerprint {
            path: m.path.clone(),
            format_version: m.format_version,
            ssi_header_sha256: m.ssi_header_sha256.clone(),
            shape: m.grid.shape.map(|n| n as u32),
            h_m: m.grid.h_m[0],
            nt: m.frame_times_s.len() as u32,
        },
        format_version: m.format_version,
        grid: m.grid,
        georef: m.georef.clone(),
        levels: m.levels.clone(),
        volume_finest_level: m.volume_finest_level,
        frame_times_s: m.frame_times_s.clone(),
        display: m.display.clone(),
        stats: m.stats.clone(),
        vs_range_m_s: m.vs_range_m_s,
        vp_max_m_s: m.vp_max_m_s,
        f_max_hz: m.f_max_hz,
        curvilinear: m.curvilinear,
        rupture,
        topography: store.topography(),
        context_summary: store.context().map(|c| c.summary()),
        context: store.context(),
    }
}

/// Strike (clockwise from world +Y) and dip of a segment from its first cell: corner 0 →
/// 1 runs along strike, 0 → 3 down dip.
fn strike_dip(v: &[[f32; 3]]) -> [f64; 2] {
    if v.len() < 4 {
        return [0.0, 0.0];
    }
    let p = |n: usize| glam::DVec3::from_array(v[n].map(f64::from));
    let (s, d) = (p(1) - p(0), p(3) - p(0));
    let strike = s.x.atan2(s.y).to_degrees().rem_euclid(360.0);
    let n = s.cross(d).normalize_or_zero();
    let dip = n.z.abs().clamp(0.0, 1.0).acos().to_degrees();
    [strike, dip]
}
