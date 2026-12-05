//! [`SyntheticStore`]: the analytic field of `tests/analytic.py`, evaluated at node
//! positions (§18.2: equal to Python to 1e-6 relative). wasm-safe; the store every
//! engine, server and render test can use without a file.
//!
//! Owner: WP-R1; adapted to the format-2 model by WP-R9 (§23, §26, §27).
//!
//! What it holds, and how it differs from a store `prepare` writes from `fake_sw4`:
//! - **Wavefield**: the one stored scalar `mag = √(x² + y² + z²)` (§26.1) of
//!   `analytic.velocity` at every node and frame time (frame n at (n + 1)·0.1 s), from the
//!   components rounded to f32 as an `.ssi` stores them. Level L of the §27.1 pyramid
//!   (factors from [`svs_core::geometry::pyramid_factors_with`]) is the block mean of the
//!   physical level-0 field, by successive pair means along each axis that halves
//!   (repeating the last layer of an odd axis). Every level is served as 8-bit log codes
//!   ([`Companding`]); the surface pyramid is the k = 0 plane with the same (i, j) factors.
//! - **Companding** as §23.2: `vref` = NumPy p99.9 of the per-node peaks, `vclip` = 1.05 ×
//!   the run maximum, D = 4, b = 8; one descriptor for the volume pyramid and the peak map
//!   (from the volume peaks) and one for the surface pyramid (from the k = 0 peaks).
//!   R9: `prepare` may derive one per dataset; block means never exceed the level-0
//!   maximum, so sharing the level-0 descriptor never clips.
//! - **Statistics and display defaults** from the per-node peaks of `mag` (NumPy's linear
//!   percentiles; display vmax = p99.9, floored at 1e-30).
//! - **Material**: `analytic.vs` at the nodes (f32), Vs levels as `prepare`'s log-mean
//!   pyramid; `vs_range_m_s` = NumPy percentiles [p1, p99]; Vp max from `analytic.vp`.
//! - **Rupture**: one small planar segment invented here (not `fake_rupture.py`, which
//!   needs PROJ): 6 × 4 cells of 0.5 km, strike 59°, dip 60°, a circular rupture front
//!   at 2.7 km/s and a Hann slip-rate pulse of 1 s per cell (constants in [`rupture`]).
//! - No topography (`read_static(Mask)` is `Absent`), no receivers or series (§26.2).

use crate::{
    Companding, CostEstimate, Result, SceneStore, StaticField, StoreError, StoreMeta, TexBuf,
    TexFrame,
};
use half::f16;
use std::collections::BTreeMap;
use svs_core::colour::Luts;
use svs_core::geometry::{PYRAMID_MIN_NODES, pyramid_factors_with};
use svs_core::{Axis, DisplayDefaults, DisplayKind, LevelInfo, NodeGrid, RuptureData, Sw4Georef};

/// The closed-form fields of `tests/analytic.py`, in SW4 coordinates (m, z down) and SW4
/// time (s). Constants are `analytic.py`'s.
pub mod analytic {
    /// Grid spacing (m).
    pub const H_M: f64 = 200.0;
    /// SW4 (x, y, z) of node (0, 0, 0) (m).
    pub const ORIGIN_M: [f64; 3] = [6000.0, 6000.0, 0.0];
    /// Grid azimuth (degrees).
    pub const AZIMUTH_DEG: f64 = 30.0;
    /// (lon, lat) of the SW4 origin.
    pub const LON_LAT: [f64; 2] = [172.0, -43.5];
    /// SW4's `grid proj=` string of the fake case.
    pub const PROJECTION: &str = "+proj=tmerc +ellps=GRS80 +lon_0=173 +lat_0=0 +scale=0.9996";
    /// Default node counts (ni, nj, nk).
    pub const SHAPE: [usize; 3] = [40, 36, 20];
    /// Default number of frames.
    pub const NT: usize = 60;
    /// SW4's time step (s).
    pub const SOLVER_DT_S: f64 = 0.025;
    /// Solver steps between frames.
    pub const DUMP_INTERVAL: usize = 4;
    /// Time between frames (s).
    pub const FRAME_DT_S: f64 = DUMP_INTERVAL as f64 * SOLVER_DT_S;
    /// Plane-wave amplitude of the x, y, z components (m/s).
    pub const AMPLITUDE_M_S: [f64; 3] = [0.01, 0.005, 0.0025];
    /// Plane-wave frequency (Hz).
    pub const FREQUENCY_HZ: f64 = 0.3;
    /// Plane-wave phase speed (m/s).
    pub const SPEED_M_S: f64 = 2000.0;
    /// e-folding depth of the amplitude (m).
    pub const DECAY_M: f64 = 4000.0;
    /// Propagation direction from SW4 x towards y (degrees).
    pub const PROPAGATION_DEG: f64 = 40.0;

    /// Time of frame `n`: (n + 1)·dump interval·dt.
    pub fn frame_time_s(n: usize) -> f64 {
        (n as f64 + 1.0) * (DUMP_INTERVAL as f64 * SOLVER_DT_S)
    }

    /// `analytic.taper` with the record ending at `t_end_s`.
    pub fn taper(t: f64, t_end_s: f64) -> f64 {
        0.5 * (1.0 + (core::f64::consts::PI * t / t_end_s).cos())
    }

    /// `analytic.velocity` (m/s, SW4 components) for a record ending at `t_end_s`
    /// (`analytic.T_END_S` = 6 s for the default 60 frames).
    pub fn velocity(t: f64, xyz_m: [f64; 3], t_end_s: f64) -> [f64; 3] {
        let [x, y, z] = xyz_m;
        let phi = PROPAGATION_DEG * (core::f64::consts::PI / 180.0);
        let delay = (x * phi.cos() + y * phi.sin()) / SPEED_M_S;
        let phase = 2.0 * core::f64::consts::PI * FREQUENCY_HZ * (t - delay);
        let shape = phase.sin() * (-z / DECAY_M).exp() * taper(t, t_end_s);
        [shape * AMPLITUDE_M_S[0], shape * AMPLITUDE_M_S[1], shape * AMPLITUDE_M_S[2]]
    }

    /// `analytic.vs` (m/s).
    pub fn vs(xyz_m: [f64; 3]) -> f64 {
        let [x, y, z] = xyz_m;
        let tau = 2.0 * core::f64::consts::PI;
        600.0 + 0.25 * z + 100.0 * (tau * x / 7000.0).sin() + 50.0 * (tau * y / 9000.0).cos()
    }

    /// `analytic.vp` (m/s).
    pub fn vp(xyz_m: [f64; 3]) -> f64 {
        1.9 * vs(xyz_m) + 300.0
    }

    /// `analytic.rho` (kg/m³).
    pub fn rho(xyz_m: [f64; 3]) -> f64 {
        1800.0 + 0.1 * vs(xyz_m)
    }
}

/// The synthetic rupture's constants (invented for the synthetic store).
pub mod rupture {
    /// Segment name.
    pub const SEGMENT: &str = "synthetic";
    /// Strike, degrees clockwise from world +Y.
    pub const STRIKE_DEG: f64 = 59.0;
    /// Dip (degrees).
    pub const DIP_DEG: f64 = 60.0;
    /// Middle of the top edge, world km.
    pub const TOP_CENTRE_KM: [f64; 3] = [9.5, 9.9, -0.5];
    /// Cells along strike and down dip.
    pub const N_STRIKE: usize = 6;
    /// Cells down dip.
    pub const N_DIP: usize = 4;
    /// Cell side (km).
    pub const CELL_KM: f64 = 0.5;
    /// Hypocentre in the plane: (along strike, down dip) from the top-left corner, km.
    pub const HYPOCENTRE_PQ_KM: [f64; 2] = [1.25, 1.25];
    /// Rupture-front speed (km/s).
    pub const RUPTURE_SPEED_KM_S: f64 = 2.7;
    /// Time the rupture starts at the hypocentre (s, SW4 time).
    pub const START_S: f64 = 0.2;
    /// Slip-rate pulse duration (s): rate (1 − cos 2πτ/T)/T on [0, T].
    pub const RISE_S: f64 = 1.0;
    /// Peak final slip (m) of the sin × sin slip distribution.
    pub const SLIP_PEAK_M: f64 = 1.0;
    /// The generator's rigidity (Pa).
    pub const MU_GENERATOR_PA: f64 = 3.0e10;
    /// Pulse / moment-rate sample interval (s).
    pub const PULSE_DT_S: f64 = 0.005;
    /// First moment-rate sample (s): before 0, as a prefiltered real case.
    pub const MOMENT_START_S: f64 = -0.25;
    /// Isochrone spacing (s).
    pub const ISOCHRONE_STEP_S: f64 = 0.25;
}

/// `prepare.MIN_VALUE`: floor of a vmax of an all-zero field.
const MIN_VALUE: f64 = 1e-30;
/// The fixture's coarsest-level size (values), in place of §27.1's 2 M.
///
/// R9: with 2 M the 40 × 36 × 20 fixture would have level 0 only; 10 000 gives it the
/// anisotropic level 1 `[2, 2, 1]` (20 × 18 × 20; nk = 20 would halve to 10 < 16) so every
/// consumer exercises a coarse level and per-axis factors.
pub const SYNTHETIC_MAX_COARSE_VALUES: usize = 10_000;

/// Parameters of the analytic fixture (§18.1: ni 40, nj 36, nk 20, nt 60, az 30°).
#[derive(Debug, Clone, PartialEq)]
pub struct SyntheticParams {
    /// (ni, nj, nk).
    pub shape: [usize; 3],
    /// Frames.
    pub nt: usize,
    /// Grid azimuth (degrees).
    pub azimuth_deg: f64,
    /// The pyramid's coarsest-level size (values); §27.1 uses 2 M.
    pub max_coarse_values: usize,
}

impl Default for SyntheticParams {
    fn default() -> Self {
        SyntheticParams {
            shape: analytic::SHAPE,
            nt: analytic::NT,
            azimuth_deg: analytic::AZIMUTH_DEG,
            max_coarse_values: SYNTHETIC_MAX_COARSE_VALUES,
        }
    }
}

/// An in-memory store computing `analytic.py`'s field on demand.
pub struct SyntheticStore {
    meta: StoreMeta,
    t_end_s: f64,
    /// Level-0 per-node peaks of `mag` over all frames.
    peak_mag: Vec<f64>,
    /// Level-0 Vs (f32 values, as stored).
    vs: Vec<f64>,
    /// Companding of the volume pyramid and the peak map.
    volume_companding: Companding,
    /// Companding of the surface pyramid.
    surface_companding: Companding,
    rupture: RuptureData,
    /// WP-TOPO: the analytic hill of [`SyntheticStore::with_hill`]; `None` (flat) by default.
    topography: Option<std::sync::Arc<svs_core::Topography>>,
    /// WP-CTX2: the built-in context of [`SyntheticStore::with_context`]; `None` by default.
    context: Option<std::sync::Arc<svs_core::Context>>,
    /// WP-MG2: level-0 layers stored (k < this); nk without a slab.
    level0_nk: usize,
    /// WP-MG2: the grids below this one ([`SyntheticStore::stacked`]); empty by default.
    lower: Vec<SyntheticStore>,
}

fn idx(shape: [usize; 3], i: usize, j: usize, k: usize) -> usize {
    (i * shape[1] + j) * shape[2] + k
}

/// Mean of adjacent pairs along `axis`, repeating the last layer if odd
/// (`ssi_store._pair_mean`).
fn pair_mean(v: &[f64], shape: [usize; 3], axis: usize) -> (Vec<f64>, [usize; 3]) {
    let n = shape[axis];
    let mut out_shape = shape;
    out_shape[axis] = n.div_ceil(2);
    let mut out = vec![0.0; out_shape.iter().product()];
    for i in 0..out_shape[0] {
        for j in 0..out_shape[1] {
            for k in 0..out_shape[2] {
                let mut a = [i, j, k];
                let m = a[axis];
                a[axis] = 2 * m;
                let even = v[idx(shape, a[0], a[1], a[2])];
                a[axis] = (2 * m + 1).min(n - 1);
                let odd = v[idx(shape, a[0], a[1], a[2])];
                out[idx(out_shape, i, j, k)] = 0.5 * (even + odd);
            }
        }
    }
    (out, out_shape)
}

/// The block mean over cumulative per-axis `factors` (powers of two): successive pair
/// means along each axis, one per halving (`ssi_store.block_mean` generalised to §27.1).
fn block_mean(v: Vec<f64>, shape: [usize; 3], factors: [u32; 3]) -> (Vec<f64>, [usize; 3]) {
    let (mut v, mut shape) = (v, shape);
    for (axis, f) in factors.into_iter().enumerate() {
        debug_assert!(f.is_power_of_two());
        for _ in 0..f.trailing_zeros() {
            (v, shape) = pair_mean(&v, shape, axis);
        }
    }
    (v, shape)
}

/// NumPy's default (linear) percentile of unsorted values.
fn percentile(values: &[f64], q: f64) -> f64 {
    let mut a = values.to_vec();
    a.sort_by(f64::total_cmp);
    let rank = q / 100.0 * (a.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(a.len() - 1);
    let t = rank - lo as f64;
    let (x, y) = (a[lo], a[hi]);
    let d = y - x;
    // NumPy's _lerp: a + d·t, or b − d·(1 − t) for t ≥ 0.5.
    if t >= 0.5 { y - d * (1.0 - t) } else { x + d * t }
}

/// `prepare._statistics`: p50, p99, p99.9 and max.
fn statistics(values: &[f64]) -> [(&'static str, f64); 4] {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    [
        ("p50", percentile(values, 50.0)),
        ("p99", percentile(values, 99.0)),
        ("p99.9", percentile(values, 99.9)),
        ("max", max),
    ]
}

fn to_f16(v: &[f64]) -> TexBuf {
    TexBuf::F16(v.iter().map(|&x| f16::from_f64(x)).collect())
}

fn to_codes(v: &[f64], companding: Companding) -> TexBuf {
    TexBuf::Codes { data: v.iter().map(|&x| companding.encode(x as f32)).collect(), companding }
}

/// §23.2 companding of a set of per-node peaks: vref = p99.9, vclip = 1.05 × max (both
/// floored at [`MIN_VALUE`] so an all-zero field still has a valid descriptor).
fn companding_of(peaks: &[f64]) -> Companding {
    let [_, _, (_, p999), (_, max)] = statistics(peaks);
    let vref = p999.max(MIN_VALUE);
    let vclip = (1.05 * max).max(vref);
    Companding::standard(vref, vclip).expect("valid companding")
}

/// The k = 0 plane of a level-0 volume.
fn surface_of(v: &[f64], shape: [usize; 3]) -> Vec<f64> {
    (0..shape[0])
        .flat_map(|i| (0..shape[1]).map(move |j| (i, j)))
        .map(|(i, j)| v[idx(shape, i, j, 0)])
        .collect()
}

impl SyntheticStore {
    /// The §18.1 analytic fixture.
    pub fn analytic() -> Self {
        Self::new(SyntheticParams::default())
    }

    /// A fixture with other parameters (same spacing, origin and field; the taper ends
    /// at the last frame, nt·0.1 s). Panics if a dimension or `nt` is zero.
    pub fn new(params: SyntheticParams) -> Self {
        let grid = NodeGrid::isotropic(analytic::H_M, analytic::ORIGIN_M, params.shape);
        Self::new_on(params, grid)
    }

    /// The analytic field on another level-0 grid (spacing, origin and `params.shape`).
    fn new_on(params: SyntheticParams, grid: NodeGrid) -> Self {
        assert!(params.shape.iter().all(|&n| n > 0) && params.nt > 0, "empty synthetic store");
        assert_eq!(grid.shape, params.shape, "grid and params disagree");
        let georef = Sw4Georef {
            azimuth_deg: params.azimuth_deg,
            lon_lat_origin: analytic::LON_LAT,
            projection: analytic::PROJECTION.to_owned(),
        };
        let frame_times_s: Vec<f64> = (0..params.nt).map(analytic::frame_time_s).collect();
        let t_end_s = params.nt as f64 * analytic::FRAME_DT_S;

        // The §27.1 pyramid.
        let levels: Vec<LevelInfo> =
            pyramid_factors_with(params.shape, PYRAMID_MIN_NODES, params.max_coarse_values)
                .into_iter()
                .enumerate()
                .map(|(l, f)| LevelInfo::of(&grid, l as u8, f))
                .collect();
        let placeholder = Companding::standard(1.0, 1.0).expect("valid");

        let mut store = SyntheticStore {
            meta: StoreMeta {
                path: "synthetic:analytic".to_owned(),
                format_version: svs_schema::FORMAT_VERSION,
                ssi_header_sha256: format!(
                    "synthetic-{}x{}x{}-nt{}-az{}",
                    params.shape[0],
                    params.shape[1],
                    params.shape[2],
                    params.nt,
                    params.azimuth_deg
                ),
                grid,
                georef,
                frame_times_s,
                levels,
                volume_finest_level: 0,
                curvilinear: false,
                // The field is a 0.3 Hz carrier under a slow taper; prepare would estimate
                // this from spectra.
                f_max_hz: analytic::FREQUENCY_HZ,
                stats: BTreeMap::new(),
                display: DisplayDefaults::default(),
                luts: Luts::reference(),
                vs_range_m_s: None,
                vp_max_m_s: None,
                layout_json: None,
                time_stride: 1,
                time_aggregate: "none".into(),
                grids: Vec::new(),
            },
            t_end_s,
            peak_mag: Vec::new(),
            vs: Vec::new(),
            volume_companding: placeholder,
            surface_companding: placeholder,
            rupture: RuptureData::default(),
            topography: None,
            context: None,
            level0_nk: params.shape[2],
            lower: Vec::new(),
        };
        store.compute_peaks_and_display();
        store.compute_material();
        store.rupture = store.build_rupture();
        store
    }

    /// WP-TOPO: the same store made curvilinear with a smooth analytic hill
    /// ([`svs_core::Topography::synthetic_hill`]: a Gaussian of `peak_m` over a `base_m`
    /// plain, centred in (i, j)). The field and every dataset stay as they are (index
    /// space), as for a real curvilinear store.
    pub fn with_hill(mut self, base_m: f64, peak_m: f64) -> Self {
        self.meta.curvilinear = true;
        self.topography = Some(std::sync::Arc::new(svs_core::Topography::synthetic_hill(
            self.meta.grid,
            base_m,
            peak_m,
        )));
        self
    }

    /// WP-CTX2: the same store with [`SyntheticStore::builtin_context`] (towns, a station,
    /// a lake ring, a coast, a river, a road and a basin outline inside the domain).
    pub fn with_context(mut self) -> Self {
        self.context = Some(std::sync::Arc::new(Self::builtin_context()));
        self
    }

    /// WP-MG2: the same store with its volume from `finest` (§31) and level 0 kept for the
    /// leading `level0_nk` layers only (the §32.3 slab).
    pub fn with_slab(mut self, finest: u8, level0_nk: usize) -> Self {
        let nk = self.meta.grid.shape[2];
        assert!(usize::from(finest) < self.meta.levels.len() && level0_nk <= nk);
        self.meta.volume_finest_level = finest;
        self.level0_nk = if finest == 0 { nk } else { level0_nk };
        let mut g = svs_core::GridInfo::single(
            self.meta.grid,
            self.meta.levels.clone(),
            finest,
            self.level0_nk,
            None,
            false,
        );
        g.depth_top_m = 0.0;
        self.meta.grids = vec![g];
        self
    }

    /// WP-MG2: a two-grid synthetic store (DESIGN.md §32): the analytic 200 m grid with a
    /// slab (volume from level 1, level 0 for k < 12 of 20) over a Cartesian 400 m grid of
    /// 8 layers starting one 400 m step below the interface (its copy of the interface
    /// layer dropped), on a lateral window shifted by −200 m in x (so its lattice does not
    /// coincide with the top grid's). One companding for both grids.
    pub fn stacked() -> Self {
        let mut top = Self::analytic().with_slab(1, 12);
        let g0 = top.meta.grid;
        let interface = g0.origin_m[2] + (g0.shape[2] - 1) as f64 * g0.h_m[2];
        let h1 = 2.0 * g0.h_m[0];
        let shape1 = [21, 19, 8];
        let grid1 = NodeGrid::isotropic(
            h1,
            [g0.origin_m[0] - 200.0, g0.origin_m[1], interface + h1],
            shape1,
        );
        let params = SyntheticParams { shape: shape1, ..SyntheticParams::default() };
        let mut lower = Self::new_on(params, grid1);
        lower.volume_companding = top.volume_companding;
        top.meta.grids[0].depth_bottom_m = interface;
        let mut g1 =
            svs_core::GridInfo::single(grid1, lower.meta.levels.clone(), 0, shape1[2], None, false);
        g1.n = 1;
        g1.k_offset = g0.shape[2];
        g1.depth_top_m = interface;
        g1.depth_bottom_m = interface + shape1[2] as f64 * h1;
        top.meta.grids.push(g1);
        top.meta.format_version = 3;
        top.meta.path = "synthetic:stacked".to_owned();
        top.lower = vec![lower];
        top
    }

    fn sub(&self, grid: u8) -> Result<&SyntheticStore> {
        match grid {
            0 => Ok(self),
            n => self.lower.get(usize::from(n) - 1).ok_or_else(|| {
                StoreError::Absent(format!("grid {n} (the store has {})", self.lower.len() + 1))
            }),
        }
    }

    /// Whether `level` is stored, and its k extent.
    fn stored_nk(&self, level: u8) -> Result<usize> {
        let info = self.check_level(level)?;
        let finest = self.meta.volume_finest_level;
        if level == 0 && self.level0_nk > 0 {
            return Ok(self.level0_nk);
        }
        if level < finest {
            return Err(StoreError::Absent(format!(
                "volume level {level} (the volume starts at level {finest})"
            )));
        }
        Ok(info.shape[2])
    }

    /// The leading `nk` layers of a `[i][j][k]` volume.
    fn truncate_k(v: Vec<f64>, shape: [usize; 3], nk: usize) -> (Vec<f64>, [usize; 3]) {
        if nk >= shape[2] {
            return (v, shape);
        }
        let out = v.chunks(shape[2]).flat_map(|c| c[..nk].iter().copied()).collect();
        (out, [shape[0], shape[1], nk])
    }

    /// WP-CTX2: the small built-in context (world km; the analytic domain spans X 6–13,
    /// Y 6–13.8). Towns by rank: Wānaka (9.5, 9.9), Glenorchy (7.75, 11.85), Albert Town
    /// (9.9, 10.1, crowding Wānaka), Luggate (11.2, 9.0); station WKZ (11.6, 7.56).
    pub fn builtin_context() -> svs_core::Context {
        use svs_core::context::{ContextLine, LineKind, Place, PlaceKind};
        let place = |x: f64, y: f64, kind, rank, name: &str| Place {
            xy_km: [x, y],
            elevation_m: 0.0,
            kind,
            rank,
            source: u8::from(kind == PlaceKind::Station),
            name: name.to_owned(),
        };
        let line = |v: &[[f64; 2]], closed: bool, name: &str| ContextLine {
            vertices_km: v.to_vec(),
            closed,
            source: 0,
            name: name.to_owned(),
        };
        let mut lines: [Vec<ContextLine>; 5] = Default::default();
        lines[LineKind::Coast.index()] =
            vec![line(&[[6.0, 6.78], [9.5, 7.17], [13.0, 6.78]], false, "")];
        lines[LineKind::Lake.index()] = vec![line(
            &[[7.6, 8.2], [8.8, 8.0], [9.0, 9.0], [8.2, 9.4], [7.5, 8.9]],
            true,
            "Lake Wānaka",
        )];
        lines[LineKind::River.index()] =
            vec![line(&[[6.5, 10.5], [9.0, 10.8], [12.5, 11.0]], false, "")];
        lines[LineKind::Road.index()] = vec![line(&[[6.2, 12.8], [12.8, 12.8]], false, "")];
        lines[LineKind::Basin.index()] =
            vec![line(&[[7.0, 7.4], [12.0, 7.4], [12.0, 12.5], [7.0, 12.5]], true, "Wanaka")];
        svs_core::Context {
            places: vec![
                place(9.5, 9.9, PlaceKind::Town, 0, "Wānaka"),
                place(7.75, 11.85, PlaceKind::Town, 1, "Glenorchy"),
                place(9.9, 10.1, PlaceKind::Town, 2, "Albert Town"),
                place(11.2, 9.0, PlaceKind::Town, 3, "Luggate"),
                place(11.6, 7.56, PlaceKind::Station, 0, "WKZ"),
            ],
            lines,
            sources_json: r#"{"sources": [{"title": "synthetic"}]}"#.into(),
            attribution: "Synthetic context (test data)".into(),
        }
    }

    /// SW4 position (m) of level-0 node (i, j, k).
    fn node_xyz(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let g = &self.meta.grid;
        [
            g.origin_m[0] + g.h_m[0] * i as f64,
            g.origin_m[1] + g.h_m[1] * j as f64,
            g.origin_m[2] + g.h_m[2] * k as f64,
        ]
    }

    fn l0_shape(&self) -> [usize; 3] {
        self.meta.grid.shape
    }

    /// The SW4 components (f32, as an `.ssi` stores them) at a level-0 node and frame.
    pub fn components(&self, node: [usize; 3], frame: usize) -> [f32; 3] {
        let v = analytic::velocity(
            self.meta.frame_times_s[frame],
            self.node_xyz(node[0], node[1], node[2]),
            self.t_end_s,
        );
        v.map(|c| c as f32)
    }

    /// The physical `mag` at a level-0 node and frame (from the f32 components, in f64;
    /// `colour.display_scalar("mag")` before its f32 cast).
    pub fn mag(&self, node: [usize; 3], frame: usize) -> f64 {
        svs_core::colour::magnitude(self.components(node, frame).map(f64::from))
    }

    /// Companding of the volume pyramid and the peak map.
    pub fn volume_companding(&self) -> Companding {
        self.volume_companding
    }

    /// Companding of the surface pyramid.
    pub fn surface_companding(&self) -> Companding {
        self.surface_companding
    }

    /// Level-0 physical `mag` of a frame, `[i][j][k]`.
    fn l0_frame(&self, frame: usize) -> Vec<f64> {
        let shape = self.l0_shape();
        let mut out = Vec::with_capacity(shape.iter().product());
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    out.push(self.mag([i, j, k], frame));
                }
            }
        }
        out
    }

    /// Physical `mag` of a frame at `level`, `[i][j][k]`, and its shape.
    fn level_frame(&self, level: u8, frame: usize) -> Result<(Vec<f64>, [usize; 3])> {
        self.check_frame(frame)?;
        let info = self.check_level(level)?;
        let (v, shape) = block_mean(self.l0_frame(frame), self.l0_shape(), info.factors);
        debug_assert_eq!(shape, info.shape);
        Ok((v, shape))
    }

    fn compute_peaks_and_display(&mut self) {
        let shape = self.l0_shape();
        let mut peak = vec![0.0f64; shape.iter().product()];
        for f in 0..self.meta.frame_times_s.len() {
            for (p, v) in peak.iter_mut().zip(self.l0_frame(f)) {
                *p = p.max(v);
            }
        }
        let top = surface_of(&peak, shape);
        let mut stats = BTreeMap::new();
        for (stat, value) in statistics(&peak) {
            stats.insert(svs_schema::keys::stats("mag", stat), value);
        }
        for (stat, value) in statistics(&top) {
            stats.insert(svs_schema::keys::surface_stats("mag", stat), value);
        }
        let mut display = DisplayDefaults::default();
        for kind in DisplayKind::ALL {
            display.vmax.insert(*kind, statistics(&peak)[2].1.max(MIN_VALUE));
            display.surface_vmax.insert(*kind, statistics(&top)[2].1.max(MIN_VALUE));
        }
        self.meta.stats = stats;
        self.meta.display = display;
        self.volume_companding = companding_of(&peak);
        self.surface_companding = companding_of(&top);
        self.peak_mag = peak;
    }

    fn compute_material(&mut self) {
        let shape = self.l0_shape();
        let mut vs = vec![0.0; shape.iter().product()];
        let mut vp_max = f64::NEG_INFINITY;
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let xyz = self.node_xyz(i, j, k);
                    vs[idx(shape, i, j, k)] = f64::from(analytic::vs(xyz) as f32);
                    vp_max = vp_max.max(f64::from(analytic::vp(xyz) as f32));
                }
            }
        }
        self.meta.vs_range_m_s = Some([percentile(&vs, 1.0), percentile(&vs, 99.0)]);
        self.meta.vp_max_m_s = Some(vp_max);
        self.vs = vs;
    }

    fn check_frame(&self, frame: usize) -> Result<()> {
        let nt = self.meta.frame_times_s.len();
        if frame < nt {
            Ok(())
        } else {
            Err(StoreError::OutOfRange(format!("frame {frame} (nt = {nt})")))
        }
    }

    fn check_level(&self, level: u8) -> Result<LevelInfo> {
        self.meta.levels.get(usize::from(level)).copied().ok_or_else(|| {
            StoreError::OutOfRange(format!("level {level} (levels = {})", self.meta.levels.len()))
        })
    }

    /// World km of in-plane point (p along strike, q down dip) of the rupture plane.
    fn fault_point_km(p: f64, q: f64) -> [f64; 3] {
        use rupture::*;
        let plane = svs_core::ObliquePlane {
            point_km: TOP_CENTRE_KM,
            strike_deg: STRIKE_DEG,
            dip_deg: DIP_DEG,
        };
        let [s, up, _] = plane.axes();
        let length = N_STRIKE as f64 * CELL_KM;
        let o = TOP_CENTRE_KM;
        // Top-left corner = top centre − s·L/2; down dip = −up.
        let along = p - length / 2.0;
        [
            o[0] + along * s.x - q * up.x,
            o[1] + along * s.y - q * up.y,
            o[2] + along * s.z - q * up.z,
        ]
    }

    fn build_rupture(&self) -> RuptureData {
        use rupture::*;
        use svs_core::{Isochrones, MomentCurve, RuptureSegment};
        let [ph, qh] = HYPOCENTRE_PQ_KM;
        let onset_at = |p: f64, q: f64| {
            START_S + ((p - ph).powi(2) + (q - qh).powi(2)).sqrt() / RUPTURE_SPEED_KM_S
        };
        let slip_time_s: Vec<f64> =
            (0..=self.meta.frame_times_s.len()).map(|n| n as f64 * analytic::FRAME_DT_S).collect();
        // Slip so far of a Hann slip-rate pulse: final·(τ/T − sin(2πτ/T)/2π) on [0, T].
        let tau = 2.0 * core::f64::consts::PI;
        let fraction = |tt: f64| -> f64 {
            let x = (tt / RISE_S).clamp(0.0, 1.0);
            x - (tau * x).sin() / tau
        };
        let rate = |tt: f64| -> f64 {
            if (0.0..=RISE_S).contains(&tt) {
                (1.0 - (tau * tt / RISE_S).cos()) / RISE_S
            } else {
                0.0
            }
        };
        let area_m2 = (CELL_KM * 1000.0).powi(2);

        let mut seg = RuptureSegment { name: SEGMENT.to_owned(), ..Default::default() };
        let mut mu_sw4 = Vec::new();
        for a in 0..N_DIP {
            for b in 0..N_STRIKE {
                let c = seg.cell_ij.len() as u32;
                let (p0, q0) = (b as f64 * CELL_KM, a as f64 * CELL_KM);
                for (dq, dp) in [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)] {
                    let v = Self::fault_point_km(p0 + dp * CELL_KM, q0 + dq * CELL_KM);
                    seg.quad_vertices_km.push([v[0] as f32, v[1] as f32, v[2] as f32]);
                }
                seg.triangles.push([4 * c, 4 * c + 1, 4 * c + 2]);
                seg.triangles.push([4 * c, 4 * c + 2, 4 * c + 3]);
                seg.cell_ij.push([a as u32, b as u32]);
                let (pc, qc) = (p0 + CELL_KM / 2.0, q0 + CELL_KM / 2.0);
                let slip = SLIP_PEAK_M
                    * (core::f64::consts::PI * (b as f64 + 0.5) / N_STRIKE as f64).sin()
                    * (core::f64::consts::PI * (a as f64 + 0.5) / N_DIP as f64).sin();
                seg.final_slip_m.push(slip as f32);
                seg.onset_s.push(onset_at(pc, qc) as f32);
                let centre = svs_core::geometry::world_km_to_sw4(Self::fault_point_km(pc, qc));
                mu_sw4.push(analytic::rho(centre) * analytic::vs(centre).powi(2));
            }
        }
        let nc = seg.cell_ij.len();
        for &t in &slip_time_s {
            for c in 0..nc {
                let slip = f64::from(seg.final_slip_m[c]) * fraction(t - f64::from(seg.onset_s[c]));
                seg.slip_m.push(slip as f32);
            }
        }

        // Isochrones: circles of radius v_r (τ − start) about the hypocentre, clipped to
        // the plane, sampled at 128 angles.
        let (length, width) = (N_STRIKE as f64 * CELL_KM, N_DIP as f64 * CELL_KM);
        let last_onset = seg.onset_s.iter().copied().fold(0.0f32, f32::max) as f64;
        let mut iso = Isochrones { offsets: vec![0], ..Default::default() };
        let mut level = START_S + ISOCHRONE_STEP_S;
        while level <= last_onset {
            let r = RUPTURE_SPEED_KM_S * (level - START_S);
            const N: usize = 128;
            let pts: Vec<(f64, f64)> = (0..N)
                .map(|n| {
                    let th = tau * n as f64 / N as f64;
                    (ph + r * th.cos(), qh + r * th.sin())
                })
                .collect();
            let inside =
                |&(p, q): &(f64, f64)| (0.0..=length).contains(&p) && (0.0..=width).contains(&q);
            let start = pts.iter().position(|pt| !inside(pt));
            let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
            match start {
                None => runs.push(pts.iter().copied().chain([pts[0]]).collect()),
                Some(s0) => {
                    let mut run = Vec::new();
                    for n in 0..=N {
                        let pt = pts[(s0 + n) % N];
                        if inside(&pt) {
                            run.push(pt);
                        } else if !run.is_empty() {
                            runs.push(std::mem::take(&mut run));
                        }
                    }
                }
            }
            for run in runs.into_iter().filter(|r| r.len() >= 2) {
                for (p, q) in run {
                    let v = Self::fault_point_km(p, q);
                    iso.polylines.push([v[0] as f32, v[1] as f32, v[2] as f32]);
                }
                iso.level_s.push(level);
                iso.offsets.push(iso.polylines.len() as u32);
            }
            level += ISOCHRONE_STEP_S;
        }
        seg.isochrones = iso;

        // Moment rate on the pulse grid, from MOMENT_START_S to the end of the record.
        let n_moment = ((self.t_end_s - MOMENT_START_S) / PULSE_DT_S).round() as usize + 1;
        let moment_time_s: Vec<f64> =
            (0..n_moment).map(|n| MOMENT_START_S + n as f64 * PULSE_DT_S).collect();
        let mut gen_rate = vec![0.0; n_moment];
        let mut sw4_rate = vec![0.0; n_moment];
        let (mut m0_gen, mut m0_sw4) = (0.0, 0.0);
        for ((&slip, &onset), &mu) in seg.final_slip_m.iter().zip(&seg.onset_s).zip(&mu_sw4) {
            let (slip, onset) = (f64::from(slip), f64::from(onset));
            m0_gen += MU_GENERATOR_PA * area_m2 * slip;
            m0_sw4 += mu * area_m2 * slip;
            for (n, &t) in moment_time_s.iter().enumerate() {
                let r = rate(t - onset);
                gen_rate[n] += MU_GENERATOR_PA * area_m2 * slip * r;
                sw4_rate[n] += mu * area_m2 * slip * r;
            }
        }
        let mut moment_rate = BTreeMap::new();
        moment_rate.insert(MomentCurve::Generator, gen_rate);
        // No prefilter in the synthetic store: the prefiltered curve is the unfiltered one.
        moment_rate.insert(MomentCurve::Sw4MuPrefiltered, sw4_rate.clone());
        moment_rate.insert(MomentCurve::Sw4Mu, sw4_rate);

        let slip_max_m = seg.final_slip_m.iter().copied().fold(0.0f32, f32::max) as f64;
        RuptureData {
            segments: vec![seg],
            slip_time_s,
            slip_max_m,
            hypocentre_km: Self::fault_point_km(ph, qh),
            hypocentre_segment: SEGMENT.to_owned(),
            m0_generator_nm: m0_gen,
            m0_sw4_nm: m0_sw4,
            pulse_dt_s: PULSE_DT_S,
            crs_wkt: String::new(),
            moment_time_s,
            moment_rate,
        }
    }
}

impl SceneStore for SyntheticStore {
    fn meta(&self) -> &StoreMeta {
        &self.meta
    }

    /// Panics for a level the store does not have (`meta().levels`).
    fn level_shape(&self, level: u8) -> [usize; 3] {
        let mut shape = self.meta.levels[usize::from(level)].shape;
        match self.stored_nk(level) {
            Ok(nk) => shape[2] = nk,
            Err(_) => shape = [0; 3],
        }
        shape
    }

    fn read_frame(&self, level: u8, frame: usize) -> Result<TexFrame> {
        let nk = self.stored_nk(level)?;
        let (v, dims) = self.level_frame(level, frame)?;
        let (v, dims) = Self::truncate_k(v, dims, nk);
        Ok(TexFrame { dims, buf: to_codes(&v, self.volume_companding) })
    }

    fn read_plane(&self, axis: Axis, index: usize, frame: usize, level: u8) -> Result<TexFrame> {
        self.check_frame(frame)?;
        let full = self.check_level(level)?.shape;
        let nk = self.stored_nk(level)?;
        let a = axis.index();
        if axis == Axis::Z && index >= nk && index < full[2] {
            return Err(StoreError::Absent(format!(
                "level 0 at k = {index} (the slab stops at k = {nk})"
            )));
        }
        let shape = full;
        if index >= shape[a] {
            return Err(StoreError::OutOfRange(format!(
                "{axis:?} index {index} at level {level} (n = {})",
                shape[a]
            )));
        }
        let (v, _) = self.level_frame(level, frame)?;
        let mut dims = shape;
        dims[a] = 1;
        dims[2] = dims[2].min(nk);
        let mut out = Vec::with_capacity(dims.iter().product());
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let mut node = [i, j, k];
                    node[a] = index;
                    out.push(v[idx(shape, node[0], node[1], node[2])]);
                }
            }
        }
        Ok(TexFrame { dims, buf: to_codes(&out, self.volume_companding) })
    }

    fn read_surface(&self, frame: usize, level: u8) -> Result<TexFrame> {
        // Flat top grid: the free surface is the k = 0 plane, with its own pyramid and
        // companding.
        self.check_frame(frame)?;
        let [fi, fj, _] = self.check_level(level)?.factors;
        let l0 = self.l0_shape();
        let top = surface_of(&self.l0_frame(frame), l0);
        let (v, dims) = block_mean(top, [l0[0], l0[1], 1], [fi, fj, 1]);
        Ok(TexFrame { dims, buf: to_codes(&v, self.surface_companding) })
    }

    fn read_static(&self, what: StaticField, level: u8) -> Result<TexFrame> {
        let info = self.check_level(level)?;
        if what == StaticField::SurfaceVs {
            // WP-L1: level-0 Vs of the top layer, whatever the level.
            let [ni, nj, nk] = self.l0_shape();
            let top: Vec<f64> = (0..ni * nj).map(|n| self.vs[n * nk]).collect();
            return Ok(TexFrame { dims: [ni, nj, 1], buf: to_f16(&top) });
        }
        let nk = self.stored_nk(level)?;
        let l0 = self.l0_shape();
        let buf = match what {
            StaticField::PeakMag => {
                let v = block_mean(self.peak_mag.clone(), l0, info.factors).0;
                to_codes(&v, self.volume_companding)
            }
            StaticField::Vs => {
                // prepare's log-mean pyramid.
                let logs = self.vs.iter().map(|v| v.max(MIN_VALUE).log10()).collect();
                let v: Vec<f64> = block_mean(logs, l0, info.factors)
                    .0
                    .into_iter()
                    .map(|l| f64::from(10f64.powf(l) as f32))
                    .collect();
                to_f16(&v)
            }
            StaticField::Mask => {
                return Err(StoreError::Absent("topography mask (flat synthetic store)".into()));
            }
            StaticField::SurfaceVs => unreachable!("returned above"),
        };
        if nk < info.shape[2] {
            let n = info.shape[2];
            let keep = |i: usize| i % n < nk;
            let (buf, dims) = match buf {
                TexBuf::F16(v) => (
                    TexBuf::F16(
                        v.into_iter().enumerate().filter(|(i, _)| keep(*i)).map(|x| x.1).collect(),
                    ),
                    [info.shape[0], info.shape[1], nk],
                ),
                TexBuf::Codes { data, companding } => (
                    TexBuf::Codes {
                        data: data
                            .into_iter()
                            .enumerate()
                            .filter(|(i, _)| keep(*i))
                            .map(|x| x.1)
                            .collect(),
                        companding,
                    },
                    [info.shape[0], info.shape[1], nk],
                ),
            };
            return Ok(TexFrame { dims, buf });
        }
        Ok(TexFrame { dims: info.shape, buf })
    }

    fn rupture(&self) -> Option<&RuptureData> {
        Some(&self.rupture)
    }

    fn decode_cost(&self, level: u8) -> CostEstimate {
        let values =
            self.meta.levels.get(usize::from(level)).map_or(0, |l| l.shape.iter().product());
        CostEstimate {
            values_per_frame: values as u64,
            chunks_per_frame: 1,
            seconds_per_frame: None,
        }
    }

    fn topography(&self) -> Option<std::sync::Arc<svs_core::Topography>> {
        self.topography.clone()
    }

    fn grid_level_shape(&self, grid: u8, level: u8) -> [usize; 3] {
        match self.sub(grid) {
            Ok(s) if usize::from(level) < s.meta.levels.len() => s.level_shape(level),
            _ => [0; 3],
        }
    }

    fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> Result<TexFrame> {
        self.sub(grid)?.read_frame(level, frame)
    }

    fn read_grid_plane(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
    ) -> Result<TexFrame> {
        self.sub(grid)?.read_plane(axis, index, frame, level)
    }

    fn read_grid_static(&self, grid: u8, what: StaticField, level: u8) -> Result<TexFrame> {
        self.sub(grid)?.read_static(what, level)
    }

    fn grid_decode_cost(&self, grid: u8, level: u8) -> CostEstimate {
        self.sub(grid).map(|s| s.decode_cost(level)).unwrap_or_default()
    }

    fn context(&self) -> Option<std::sync::Arc<svs_core::Context>> {
        self.context.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `analytic.velocity` and `analytic.vs` from Python (`uv run`, numpy, 2026-12-05):
    /// (frame, i, j, k), velocity x, y, z (m/s), vs (m/s).
    type Case = ((usize, usize, usize, usize), [f64; 3], f64);
    const PYTHON: [Case; 5] = [
        (
            (0, 0, 0, 0),
            [-0.009964513695035511, -0.004982256847517756, -0.002491128423758878],
            496.81685175319706,
        ),
        (
            (7, 10, 25, 0),
            [0.009548288179720163, 0.004774144089860081, 0.0023870720449300407],
            686.8655571301495,
        ),
        (
            (23, 31, 7, 12),
            [-0.0021952270558295755, -0.0010976135279147877, -0.0005488067639573939],
            1122.0192506853223,
        ),
        (
            (41, 39, 35, 19),
            [0.00038026120740064154, 0.00019013060370032077, 9.506530185016038e-05],
            1485.1596794808409,
        ),
        ((59, 20, 18, 10), [-0.0, -0.0, -0.0], 1189.065646793886),
    ];

    fn close(got: f64, want: f64, rel: f64) -> bool {
        (got - want).abs() <= rel * want.abs() + 1e-300
    }

    #[test]
    fn synthetic_equals_analytic_py() {
        let s = SyntheticStore::analytic();
        for ((f, i, j, k), v, vs) in PYTHON {
            let got = s.components([i, j, k], f);
            for (got, want) in got.into_iter().zip(v) {
                assert!(close(f64::from(got), want, 1e-6), "{f} {i} {j} {k}: {got} vs {want}");
            }
            // The f64 field itself, before the f32 rounding of the store.
            let exact = analytic::velocity(s.meta().frame_times_s[f], s.node_xyz(i, j, k), 6.0);
            for (got, want) in exact.into_iter().zip(v) {
                assert!(close(got, want, 1e-12), "{f} {i} {j} {k}: {got} vs {want}");
            }
            let mag = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!(close(s.mag([i, j, k], f), mag, 1e-6));
            assert!(close(analytic::vs(s.node_xyz(i, j, k)), vs, 1e-12));
            assert!(close(s.vs[idx(s.l0_shape(), i, j, k)], vs, 1e-6));
        }
    }

    #[test]
    fn synthetic_meta() {
        let s = SyntheticStore::analytic();
        let m = s.meta();
        assert_eq!(m.grid.shape, [40, 36, 20]);
        assert_eq!(m.frame_times_s.len(), 60);
        assert_eq!(m.frame_times_s[0], 0.1);
        assert_eq!(m.frame_times_s[59], 6.0);
        // The pyramid: k stays at 20 (halving would give 10 < 16 nodes).
        assert_eq!(m.levels.len(), 2);
        assert_eq!(m.levels[1].factors, [2, 2, 1]);
        assert_eq!(s.level_shape(0), [40, 36, 20]);
        assert_eq!(s.level_shape(1), [20, 18, 20]);
        assert_eq!(s.level_shape(1), m.grid.level_grid([2, 2, 1]).shape);
        assert_eq!(m.levels[1].h_m, [400.0, 400.0, 200.0]);
        for kind in DisplayKind::ALL {
            let v = m.display.vmax[kind];
            assert!(v > 1e-4 && v < 0.02, "{kind:?} {v}");
            assert!(m.display.surface_vmax[kind] >= v * 0.5, "{kind:?}");
        }
        assert_eq!(m.stats.len(), 4 * 2);
        assert!(m.stats["mag_max"] >= m.stats["mag_p99.9"]);
        assert!(m.stats["surface_mag_p50"] > 0.0);
        // §23.2: vref = p99.9 of the per-node peaks, vclip = 1.05 × the maximum.
        let c = s.volume_companding();
        assert_eq!(c.vref, m.stats["mag_p99.9"]);
        assert_eq!(c.vclip, 1.05 * m.stats["mag_max"]);
        assert_eq!((c.decades, c.bits), (4.0, 8));
        assert_eq!(s.surface_companding().vref, m.stats["surface_mag_p99.9"]);
        let [p1, p99] = m.vs_range_m_s.unwrap();
        assert!(400.0 < p1 && p1 < p99 && p99 < 3300.0, "{p1} {p99}");
        assert!(m.vp_max_m_s.unwrap() > 1.9 * p99);
        assert_eq!(m.luts, Luts::reference());
        // Colour normalisers can be built from the store's defaults.
        for kind in DisplayKind::ALL {
            svs_core::colour::normaliser_for(*kind, m.display.vmax[kind], None, None).unwrap();
        }
        svs_core::colour::vs_normaliser(p1, p99).unwrap();
        svs_core::colour::slip_normaliser(s.rupture().unwrap().slip_max_m).unwrap();
    }

    fn codes(t: &TexFrame) -> (&[u8], Companding) {
        let TexBuf::Codes { data, companding } = &t.buf else { panic!("not codes") };
        (data, *companding)
    }

    #[test]
    fn synthetic_frames_planes_and_levels() {
        let s = SyntheticStore::analytic();
        let f = 12;
        let full = s.read_frame(0, f).unwrap();
        assert_eq!(full.dims, [40, 36, 20]);
        let (data, c) = codes(&full);
        assert_eq!(c, s.volume_companding());
        // [i][j][k], k fastest; the code of the physical mag.
        let node = [7, 30, 4];
        assert_eq!(data[idx([40, 36, 20], 7, 30, 4)], c.encode(s.mag(node, f) as f32));
        assert!(data.iter().any(|&q| q > 200) && data.iter().any(|&q| q < 100));

        // Level 1 = factors [2, 2, 1]: the mean of the 2 × 2 × 1 block of physical values.
        let l1 = s.read_frame(1, f).unwrap();
        assert_eq!(l1.dims, [20, 18, 20]);
        let (d1, _) = codes(&l1);
        let mut sum = 0.0;
        for di in 0..2 {
            for dj in 0..2 {
                sum += s.mag([6 + di, 10 + dj, 4], f);
            }
        }
        assert_eq!(d1[idx([20, 18, 20], 3, 5, 4)], c.encode((sum / 4.0) as f32));

        // Planes in the trait's layout: the fixed axis has extent 1, at every level.
        for level in 0..2u8 {
            let [ni, nj, nk] = s.level_shape(level);
            let vol = s.read_frame(level, f).unwrap();
            let (dv, _) = codes(&vol);
            for (axis, dims) in
                [(Axis::Z, [ni, nj, 1]), (Axis::X, [1, nj, nk]), (Axis::Y, [ni, 1, nk])]
            {
                let index = s.level_shape(level)[axis.index()] / 2;
                let p = s.read_plane(axis, index, f, level).unwrap();
                assert_eq!(p.dims, dims);
                let (dp, _) = codes(&p);
                assert_eq!(dp.len(), dims.iter().product::<usize>());
                // Same codes as the volume's plane.
                let mut node = [dims[0] - 1, dims[1] - 1, dims[2] - 1];
                node[axis.index()] = index;
                assert_eq!(dp[dp.len() - 1], dv[idx([ni, nj, nk], node[0], node[1], node[2])]);
            }
        }

        // Surface pyramid: k = 0 with the level's (i, j) factors and its own companding.
        for level in 0..2u8 {
            let [ni, nj, _] = s.level_shape(level);
            let t = s.read_surface(f, level).unwrap();
            assert_eq!(t.dims, [ni, nj, 1]);
            let (ds, cs) = codes(&t);
            assert_eq!(cs, s.surface_companding());
            let fac = s.meta().levels[usize::from(level)].factors;
            let mut sum = 0.0;
            for di in 0..fac[0] as usize {
                for dj in 0..fac[1] as usize {
                    sum += s.mag([2 * fac[0] as usize + di, 3 * fac[1] as usize + dj, 0], f);
                }
            }
            let n = f64::from(fac[0] * fac[1]);
            assert_eq!(ds[idx([ni, nj, 1], 2, 3, 0)], cs.encode((sum / n) as f32));
        }
    }

    #[test]
    fn synthetic_errors() {
        let s = SyntheticStore::analytic();
        assert!(matches!(s.read_frame(2, 0), Err(StoreError::OutOfRange(_))));
        assert!(matches!(s.read_frame(0, 60), Err(StoreError::OutOfRange(_))));
        assert!(matches!(s.read_plane(Axis::Y, 36, 0, 0), Err(StoreError::OutOfRange(_))));
        assert!(matches!(s.read_plane(Axis::Y, 18, 0, 1), Err(StoreError::OutOfRange(_))));
        assert!(matches!(s.read_plane(Axis::Y, 0, 0, 2), Err(StoreError::OutOfRange(_))));
        assert!(matches!(s.read_surface(60, 0), Err(StoreError::OutOfRange(_))));
        assert!(matches!(s.read_surface(0, 2), Err(StoreError::OutOfRange(_))));
        assert!(matches!(s.read_static(StaticField::Mask, 0), Err(StoreError::Absent(_))));
        assert!(matches!(s.read_static(StaticField::Vs, 2), Err(StoreError::OutOfRange(_))));
    }

    #[test]
    fn synthetic_statics() {
        let s = SyntheticStore::analytic();
        for level in 0..2 {
            let shape = s.level_shape(level);
            for what in [StaticField::PeakMag, StaticField::Vs] {
                let t = s.read_static(what, level).unwrap();
                assert_eq!(t.dims, shape);
                assert_eq!(t.buf.len(), shape.iter().product::<usize>());
            }
            assert!(matches!(s.read_static(StaticField::Vs, level).unwrap().buf, TexBuf::F16(_)));
        }
        // Peak mag at a node is the max over frames of mag; stored as its code.
        let node = [3, 4, 5];
        let peak = (0..60).map(|f| s.mag(node, f)).fold(0.0, f64::max);
        assert!((s.peak_mag[idx([40, 36, 20], 3, 4, 5)] - peak).abs() < 1e-12);
        let t = s.read_static(StaticField::PeakMag, 0).unwrap();
        let (d, c) = codes(&t);
        assert_eq!(d[idx([40, 36, 20], 3, 4, 5)], c.encode(peak as f32));
    }

    #[test]
    fn synthetic_rupture() {
        let s = SyntheticStore::analytic();
        let r = s.rupture().unwrap();
        assert_eq!(r.segments.len(), 1);
        let seg = &r.segments[0];
        let nc = seg.n_cells();
        assert_eq!(nc, 24);
        assert_eq!(seg.quad_vertices_km.len(), 4 * nc);
        assert_eq!(seg.triangles.len(), 2 * nc);
        assert_eq!(seg.slip_m.len(), r.slip_time_s.len() * nc);
        assert_eq!(r.slip_time_s.len(), 61);
        // Slip so far ends at final slip and never decreases.
        let last = &seg.slip_m[(r.slip_time_s.len() - 1) * nc..];
        assert_eq!(last, seg.final_slip_m.as_slice());
        for c in 0..nc {
            for n in 1..r.slip_time_s.len() {
                assert!(seg.slip_m[n * nc + c] >= seg.slip_m[(n - 1) * nc + c]);
            }
        }
        // Inside the domain and below the surface.
        let g = s.meta().grid;
        let far = g.node_world_km([39, 35, 19]);
        let near = g.node_world_km([0, 0, 0]);
        for v in seg.quad_vertices_km.iter().chain(&seg.isochrones.polylines) {
            let v = v.map(f64::from);
            assert!(near.x <= v[0] && v[0] <= far.x && near.y <= v[1] && v[1] <= far.y, "{v:?}");
            assert!(far.z <= v[2] && v[2] < 0.0, "{v:?}");
        }
        // The hypocentre sits at the centre of cell (dip 2, strike 2), which starts first,
        // at START_S.
        let first = seg.onset_s.iter().copied().fold(f32::INFINITY, f32::min);
        assert_eq!(first, rupture::START_S as f32);
        assert_eq!(seg.onset_s[2 * rupture::N_STRIKE + 2], first);
        // Moment: the curves integrate to M0, and the axis starts before 0.
        assert!(r.moment_time_s[0] < 0.0);
        assert_eq!(r.slip_max_m, seg.final_slip_m.iter().copied().fold(0.0, f32::max) as f64);
        for (curve, m0) in [
            (svs_core::MomentCurve::Generator, r.m0_generator_nm),
            (svs_core::MomentCurve::Sw4Mu, r.m0_sw4_nm),
        ] {
            let rate = &r.moment_rate[&curve];
            assert_eq!(rate.len(), r.moment_time_s.len());
            let integral: f64 = rate.iter().sum::<f64>() * r.pulse_dt_s;
            assert!((integral - m0).abs() < 1e-3 * m0, "{curve:?} {integral} {m0}");
        }
        let iso = &seg.isochrones;
        assert!(!iso.level_s.is_empty());
        assert_eq!(iso.offsets.len(), iso.level_s.len() + 1);
        assert_eq!(*iso.offsets.last().unwrap() as usize, iso.polylines.len());
    }

    #[test]
    fn synthetic_other_params() {
        let s = SyntheticStore::new(SyntheticParams {
            shape: [8, 6, 5],
            nt: 4,
            azimuth_deg: 0.0,
            ..SyntheticParams::default()
        });
        assert_eq!(s.meta().levels.len(), 1);
        assert_eq!(s.read_frame(0, 3).unwrap().dims, [8, 6, 5]);
        assert_eq!(s.decode_cost(0).values_per_frame, 240);
        // §27.1's own threshold: a 200 × 180 × 100 grid gets a coarse level of ≤ 2 M values.
        let f = svs_core::pyramid_factors([200, 180, 100]);
        assert_eq!(f, vec![[1, 1, 1], [2, 2, 2]]);
    }
}
