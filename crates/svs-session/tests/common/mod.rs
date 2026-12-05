//! Shared fixtures: `SceneInfo` literals (no svs-core function bodies are called) and
//! small helpers around `apply`.

#![allow(dead_code)]

use std::collections::BTreeMap;
use svs_core::{
    DisplayDefaults, LevelInfo, MomentPair, NodeGrid, RuptureSummary, SegmentSummary, Sw4Georef,
};
use svs_session::*;

/// Number of frames of [`scene`].
pub(crate) const NT: usize = 40;
/// Frame interval of [`scene`] (exact in binary, so half-way times are exact).
pub(crate) const DT: f64 = 0.25;

/// A small analytic-like scene: h = 200 m, origin 0, (ni, nj, nk) = (41, 36, 21), so world
/// Y ∈ [0, 8] km, X ∈ [0, 7] km, depth ∈ [0, 4] km; 40 frames at t_n = 0.25 (n + 1) s
/// (no t = 0 frame, as in §5.2); 3 pyramid levels; a rupture with one segment and the
/// hypocentre at world (3.1, 4.3, −2.5) km (half-way between nodes on X and Y).
pub(crate) fn scene() -> SceneInfo {
    let shape = [41usize, 36, 21];
    let h = 200.0;
    let mut vmax = BTreeMap::new();
    for k in DisplayKind::ALL {
        vmax.insert(*k, 0.1);
    }
    SceneInfo {
        store_path: "/tmp/test.svs.h5".into(),
        fingerprint: fingerprint("abc"),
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
    }
}

/// The fingerprint of [`scene`] with another hash.
pub(crate) fn fingerprint(sha: &str) -> StoreFingerprint {
    StoreFingerprint {
        path: "/tmp/test.svs.h5".into(),
        format_version: 1,
        ssi_header_sha256: sha.into(),
        shape: [41, 36, 21],
        h_m: 200.0,
        nt: NT as u32,
    }
}

/// A different store of the same region: a `coarse` copy (h = 400 m, half the nodes,
/// half the frames at twice the interval), no rupture.
pub(crate) fn coarse_scene() -> SceneInfo {
    let mut s = scene();
    s.grid = NodeGrid::isotropic(400.0, [0.0, 0.0, 0.0], [21, 18, 11]);
    s.levels.truncate(2);
    s.frame_times_s = (0..NT / 2).map(|n| 2.0 * DT * (n as f64 + 1.0)).collect();
    s.fingerprint = StoreFingerprint {
        ssi_header_sha256: "other".into(),
        shape: [21, 18, 11],
        h_m: 400.0,
        nt: (NT / 2) as u32,
        ..fingerprint("other")
    };
    s.rupture = None;
    s
}

/// The initial snapshot of a scene (revision 0).
pub(crate) fn snap(scene: &SceneInfo) -> Snapshot {
    Snapshot { revision: 0, state: ViewState::with_sections(scene), last_origin: Origin::Gui }
}

/// A batch without `if_revision`.
pub(crate) fn batch(commands: Vec<Command>) -> CommandBatch {
    CommandBatch { commands, if_revision: None }
}

/// Applies commands to a snapshot as the GUI.
pub(crate) fn run(
    scene: &SceneInfo,
    s: &Snapshot,
    commands: Vec<Command>,
) -> Result<(Snapshot, Applied), CommandError> {
    apply(scene, s, Origin::Gui, &batch(commands))
}

/// Applies and unwraps.
pub(crate) fn ok(scene: &SceneInfo, s: &Snapshot, commands: Vec<Command>) -> (Snapshot, Applied) {
    run(scene, s, commands).unwrap_or_else(|e| panic!("refused: {e:?}"))
}

/// Invariants every reachable state keeps (§18.3).
pub(crate) fn check_invariants(scene: &SceneInfo, s: &ViewState) {
    let shape = scene.grid.shape;
    for (&[lo, hi], &n) in s.block.cuts.iter().zip(&shape) {
        assert!(lo <= hi && (hi as usize) < n, "block cuts in range: {:?}", s.block.cuts);
    }
    assert!((s.time.frame as usize) < scene.nt().max(1), "frame in range");
    assert_eq!(s.time.time_s, scene.frame_times_s[s.time.frame as usize], "time_s synced");
    assert!((MIN_SPEED..=MAX_SPEED).contains(&s.time.speed));
    assert!(s.time.direction == 1 || s.time.direction == -1);
    let mut ids: Vec<u32> = s.slices.iter().map(|x| x.id).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), s.slices.len(), "slice ids unique");
    assert!(ids.iter().all(|&id| id < s.next_slice_id), "next_slice_id above all ids");
    for sl in &s.slices {
        match sl.orientation {
            Orientation::Depth { k } => assert!((k as usize) < shape[2]),
            Orientation::EastWest { i } => assert!((i as usize) < shape[0]),
            Orientation::NorthSouth { j } => assert!((j as usize) < shape[1]),
        }
        if let SliceLayer::WaveOverVs { wave_opacity } = sl.layer {
            assert!((0.0..=1.0).contains(&wave_opacity));
        }
    }
    assert!((-90.0..=90.0).contains(&s.camera.pitch_deg));
    assert!(s.camera.distance_km > 0.0);
    // Serialisable and round-trips.
    let text = serde_json::to_string(s).expect("serialises");
    let back: ViewState = serde_json::from_str(&text).expect("parses");
    assert_eq!(&back, s, "round trip");
}
