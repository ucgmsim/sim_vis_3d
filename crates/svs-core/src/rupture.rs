//! The rupture products of a store as plain arrays (DESIGN.md §4.2 `/rupture`, §6).
//!
//! R0: §10.4 names `RuptureData` (returned by `SceneStore::rupture`) without defining it.
//! It lives here so svs-store fills it and svs-render draws and picks it without svs-render
//! depending on the store crate. Field names follow the store's dataset names.

use std::collections::BTreeMap;
use svs_schema::MomentCurve;

/// Everything under `/rupture`, loaded eagerly at open.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RuptureData {
    /// Segments in fields-file order.
    pub segments: Vec<RuptureSegment>,
    /// `/rupture/slip_time_s` (nr,): 0, frame_dt, ... (s).
    pub slip_time_s: Vec<f64>,
    /// Max final slip (m): top of the slip colour range.
    pub slip_max_m: f64,
    /// Hypocentre, world km.
    pub hypocentre_km: [f64; 3],
    /// Name of the segment holding the hypocentre.
    pub hypocentre_segment: String,
    /// M0 with the generator's rigidity (N m).
    pub m0_generator_nm: f64,
    /// M0 with SW4's rigidity (N m).
    pub m0_sw4_nm: f64,
    /// Pulse sample interval (s).
    pub pulse_dt_s: f64,
    /// WKT of the fields file's CRS.
    pub crs_wkt: String,
    /// `/rupture/moment_rate/time_s` (nm,) (s); may start before 0.
    pub moment_time_s: Vec<f64>,
    /// Moment-rate curves (N m/s), each (nm,).
    pub moment_rate: BTreeMap<MomentCurve, Vec<f64>>,
}

/// One segment (`/rupture/segments/{seg}` and `/rupture/isochrones/{seg}`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RuptureSegment {
    /// Segment name.
    pub name: String,
    /// (4 Nc) world km: corners (a,b), (a,b+1), (a+1,b+1), (a+1,b) of each cell.
    pub quad_vertices_km: Vec<[f32; 3]>,
    /// (2 Nc) triangles into `quad_vertices_km`.
    pub triangles: Vec<[u32; 3]>,
    /// (Nc) (dip, strike) index of each cell.
    pub cell_ij: Vec<[u32; 2]>,
    /// (nr × Nc) slip so far (m), row-major by slip frame.
    pub slip_m: Vec<f32>,
    /// (Nc) final slip (m).
    pub final_slip_m: Vec<f32>,
    /// (Nc) onset (s, SW4 time).
    pub onset_s: Vec<f32>,
    /// The segment's isochrones.
    pub isochrones: Isochrones,
}

impl RuptureSegment {
    /// Number of cells, Nc.
    pub fn n_cells(&self) -> usize {
        self.cell_ij.len()
    }

    /// Slip so far of `cell` at time `t_s`, interpolated linearly between slip frames
    /// and held at the history's last frame (§6, §15.5).
    ///
    /// R4: before the first slip time (and for NaN `t_s`) the first row is returned (0 m
    /// in a store, whose history starts at t = 0); with no slip frames, 0. The shader
    /// computes the same with a uniform frame interval, f = clamp((t − t₀)/Δt, 0, nr − 1);
    /// here the interval is located by search, so non-uniform times also work.
    ///
    /// Panics if `cell ≥ Nc` or `slip_m` is shorter than `slip_time_s.len() · Nc`.
    pub fn slip_so_far(&self, slip_time_s: &[f64], cell: usize, t_s: f64) -> f32 {
        let nc = self.n_cells();
        assert!(cell < nc, "cell {cell} outside the segment's {nc} cells");
        let nr = slip_time_s.len();
        if nr == 0 {
            return 0.0;
        }
        let at = |row: usize| f64::from(self.slip_m[row * nc + cell]);
        if t_s.is_nan() || t_s <= slip_time_s[0] {
            return at(0) as f32;
        }
        if t_s >= slip_time_s[nr - 1] {
            return at(nr - 1) as f32;
        }
        // slip_time_s[q] <= t < slip_time_s[q + 1].
        let q = slip_time_s.partition_point(|&s| s <= t_s) - 1;
        let (t0, t1) = (slip_time_s[q], slip_time_s[q + 1]);
        let a = (t_s - t0) / (t1 - t0);
        let (s0, s1) = (at(q), at(q + 1));
        (s0 + (s1 - s0) * a) as f32
    }
}

/// Isochrones of a segment: polylines concatenated, `offsets` (nlines + 1) into them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Isochrones {
    /// (nlines) onset time of each polyline (s).
    pub level_s: Vec<f64>,
    /// (P) vertices, world km.
    pub polylines: Vec<[f32; 3]>,
    /// (nlines + 1) start of each polyline in `polylines`.
    pub offsets: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two cells, three slip frames at 0, 1, 2 s.
    fn seg() -> RuptureSegment {
        RuptureSegment {
            cell_ij: vec![[0, 0], [0, 1]],
            slip_m: vec![0.0, 0.0, 1.0, 0.5, 3.0, 0.5],
            ..Default::default()
        }
    }

    #[test]
    fn slip_so_far_interpolates_and_holds() {
        let s = seg();
        let t = [0.0, 1.0, 2.0];
        assert_eq!(s.slip_so_far(&t, 0, -5.0), 0.0);
        assert_eq!(s.slip_so_far(&t, 0, f64::NAN), 0.0);
        assert_eq!(s.slip_so_far(&t, 0, 0.0), 0.0);
        assert_eq!(s.slip_so_far(&t, 0, 0.25), 0.25);
        assert_eq!(s.slip_so_far(&t, 0, 1.0), 1.0);
        assert_eq!(s.slip_so_far(&t, 0, 1.5), 2.0);
        assert_eq!(s.slip_so_far(&t, 0, 2.0), 3.0);
        assert_eq!(s.slip_so_far(&t, 0, 99.0), 3.0);
        assert_eq!(s.slip_so_far(&t, 1, 0.5), 0.25);
        assert_eq!(s.slip_so_far(&t, 1, 1.7), 0.5);
        assert_eq!(s.slip_so_far(&[], 1, 1.7), 0.0);
        // Non-uniform times.
        assert_eq!(s.slip_so_far(&[0.0, 1.0, 5.0], 0, 3.0), 2.0);
    }

    #[test]
    #[should_panic(expected = "outside")]
    fn slip_so_far_checks_cell() {
        seg().slip_so_far(&[0.0, 1.0, 2.0], 2, 0.0);
    }
}
