//! World frame, node grids, plane poses and indices (DESIGN.md §3).
//!
//! Frames: SW4 (x along azimuth, y along azimuth + 90°, z down, metres from the corner);
//! world (X = y/1000, Y = x/1000, Z = −z/1000, km; X grid east, Y grid north, Z up), as
//! `geometry.py` places context and rupture. Indices round with `floor(u + 0.5)` (half
//! up).

use crate::StoreError;
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

/// Metres per kilometre (`geometry.M_PER_KM`).
pub(crate) const M_PER_KM: f64 = 1000.0;

/// A plane's normal axis, in SW4 axes (`geometry.Axis`): `Z` = depth slice (index k),
/// `X` = east–west section (index i, positions world Y), `Y` = north–south section
/// (index j, positions world X). Also the axis a block cut moves; serialised by the
/// sections' names (`depth`, `east_west`, `north_south`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Axis {
    /// SW4 x: an east–west section, fixed i.
    #[serde(rename = "east_west")]
    X,
    /// SW4 y: a north–south section, fixed j.
    #[serde(rename = "north_south")]
    Y,
    /// SW4 z: a depth slice, fixed k.
    #[serde(rename = "depth")]
    Z,
}

impl Axis {
    /// Index of this axis in `[i, j, k]` order.
    pub const fn index(self) -> usize {
        match self {
            Axis::X => 0,
            Axis::Y => 1,
            Axis::Z => 2,
        }
    }

    /// World directions of the plane image's local x (columns), local y (rows) and local
    /// z = x × y (`geometry._PLANE_AXES`; exact unit vectors).
    pub(crate) const fn plane_axes(self) -> [[f64; 3]; 3] {
        match self {
            Axis::Z => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            Axis::X => [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            Axis::Y => [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        }
    }

    /// Unit quaternion (x, y, z, w) rotating the plane's local axes to world
    /// (`geometry._PLANE_QUATERNION`): identity; 90° about +X; 120° about (1, 1, 1).
    pub(crate) fn plane_quaternion_xyzw(self) -> [f64; 4] {
        match self {
            Axis::Z => [0.0, 0.0, 0.0, 1.0],
            Axis::X => {
                let h = 0.5f64.sqrt();
                [h, 0.0, 0.0, h]
            }
            Axis::Y => [0.5, 0.5, 0.5, 0.5],
        }
    }
}

/// World positions (km, Z up) to SW4 positions (m, z down): `(1000 Y, 1000 X, −1000 Z)`.
///
pub(crate) fn world_km_to_sw4(xyz_km: [f64; 3]) -> [f64; 3] {
    [xyz_km[1] * M_PER_KM, xyz_km[0] * M_PER_KM, -xyz_km[2] * M_PER_KM]
}

/// `floor(u + 0.5)` clamped to `[0, extent − 1]`; non-finite `u` is an error
/// (`geometry._round_clamp`).
fn round_clamp(u: f64, extent: usize) -> crate::Result<usize> {
    if !u.is_finite() {
        return Err(StoreError::other("non-finite input: plane position"));
    }
    let r = (u + 0.5).floor();
    let last = extent.saturating_sub(1);
    if r <= 0.0 {
        Ok(0)
    } else if r >= last as f64 {
        Ok(last)
    } else {
        // 0 < r < last: an exact integer below usize::MAX.
        Ok(r as usize)
    }
}

fn check_index(value: usize, extent: usize, what: &str) -> crate::Result<()> {
    if value < extent {
        Ok(())
    } else {
        Err(StoreError::Other(format!(
            "out of range: {what} {value} is outside [0, {}]",
            extent as i64 - 1
        )))
    }
}

/// An axis stops halving once it would drop below this many nodes.
const PYRAMID_MIN_NODES: usize = 16;
/// The coarsest level is the first whose whole volume has at most this many values
///.
const PYRAMID_MAX_COARSE_VALUES: usize = 2_000_000;

/// Cumulative per-axis factors of every level of the pyramid, level 0 (`[1, 1, 1]`)
/// first: each level halves every axis whose halved count `ceil(n/2)` stays at least
/// [`PYRAMID_MIN_NODES`]; the last level is the first with at most
/// [`PYRAMID_MAX_COARSE_VALUES`] values (or the first that no axis can halve). For a
/// surface pass `nk = 1`.
pub fn pyramid_factors(shape: [usize; 3]) -> Vec<[u32; 3]> {
    let mut out = vec![[1u32; 3]];
    let mut n = shape;
    while n.iter().product::<usize>() > PYRAMID_MAX_COARSE_VALUES {
        let mut f = *out.last().expect("level 0");
        let mut halved = false;
        for a in 0..3 {
            let h = n[a].div_ceil(2);
            if h >= PYRAMID_MIN_NODES {
                n[a] = h;
                f[a] *= 2;
                halved = true;
            }
        }
        if !halved {
            break;
        }
        out.push(f);
    }
    out
}

/// A node grid (`geometry.NodeGrid`): spacing, origin and shape in SW4 metres.
///
/// The spacing is per axis, because pyramid stops halving an axis below
/// [`PYRAMID_MIN_NODES`] nodes, so a level's factors may differ per axis. Level 0 has
/// equal entries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodeGrid {
    /// Node spacing along (i, j, k) (m).
    pub h_m: [f64; 3],
    /// SW4 position of node (0, 0, 0) (m): (x0, y0, z0).
    pub origin_m: [f64; 3],
    /// Node counts (ni, nj, nk).
    pub shape: [usize; 3],
}

impl NodeGrid {
    /// An isotropic grid of spacing `h_m` (level 0 of every store).
    pub fn isotropic(h_m: f64, origin_m: [f64; 3], shape: [usize; 3]) -> NodeGrid {
        NodeGrid { h_m: [h_m; 3], origin_m, shape }
    }

    /// The grid of a level with cumulative factors `factors`: per
    /// axis, h' = h·f, n' = ceil(n/f), origin + (f − 1)·h/2. The 2× pyramid of §3 is the
    /// special case `[2^L; 3]`; composes like it (`g.level_grid(a).level_grid(b) ==
    /// g.level_grid(a·b)`, exactly for power-of-two factors).
    pub fn level_grid(&self, factors: [u32; 3]) -> NodeGrid {
        let mut g = *self;
        for (a, f) in factors.into_iter().enumerate() {
            let f = f.max(1);
            g.origin_m[a] = self.origin_m[a] + f64::from(f - 1) * self.h_m[a] / 2.0;
            g.h_m[a] = self.h_m[a] * f64::from(f);
            g.shape[a] = self.shape[a].div_ceil(f as usize);
        }
        g
    }

    /// World position (km) of node (i, j, k), evaluated in f64:
    /// `((y0 + j h_j), (x0 + i h_i), −(z0 + k h_k)) / 1000`. Not range-checked (indices
    /// past the grid extrapolate linearly).
    pub fn node_world_km(&self, node: [usize; 3]) -> DVec3 {
        self.node_world_km_f64([node[0] as f64, node[1] as f64, node[2] as f64])
    }

    /// World Z (km, up) of (fractional) layer `k`: `−(z0 + k h_k) / 1000`.
    pub fn z_km(&self, k: f64) -> f64 {
        -(self.origin_m[2] + k * self.h_m[2]) / M_PER_KM
    }

    /// [`Self::node_world_km`] at fractional (or negative) indices.
    pub fn node_world_km_f64(&self, ijk: [f64; 3]) -> DVec3 {
        let [x0, y0, z0] = self.origin_m;
        let [hi, hj, hk] = self.h_m;
        DVec3::new(
            (y0 + ijk[1] * hj) / M_PER_KM,
            (x0 + ijk[0] * hi) / M_PER_KM,
            -(z0 + ijk[2] * hk) / M_PER_KM,
        )
    }

    /// Index of the plane of normal `axis` nearest to a world position:
    /// u = (c − c0)/h along the normal (c in SW4 m: 1000 Y for `X`, 1000 X for `Y`,
    /// −1000 Z for `Z`), floor(u + 0.5) in f64, clamped to [0, n − 1]. Only the
    /// coordinate along the normal is read. Non-finite input (or c overflowing to ±inf)
    /// is an error.
    pub fn plane_index(&self, axis: Axis, world_km: [f64; 3]) -> crate::Result<usize> {
        let c = world_km_to_sw4(world_km)[axis.index()];
        self.index_along(axis, c)
    }

    /// The fractional index u = (c − c0)/h of a world position along `axis` (before
    /// [`Self::plane_index`]'s rounding and clamp; may be non-finite).
    pub fn fractional_index(&self, axis: Axis, world_km: [f64; 3]) -> f64 {
        let c = world_km_to_sw4(world_km)[axis.index()];
        self.u_along(axis, c)
    }

    fn u_along(&self, axis: Axis, c_m: f64) -> f64 {
        let n = axis.index();
        (c_m - self.origin_m[n]) / self.h_m[n]
    }

    /// The nearest index to an SW4 coordinate `c_m` along `axis`
    /// (`geometry._index_along`).
    fn index_along(&self, axis: Axis, c_m: f64) -> crate::Result<usize> {
        let u = self.u_along(axis, c_m);
        round_clamp(u, self.shape[axis.index()])
    }

    /// User-facing position of a plane (§3): depth (km, positive down) for `Z`, world Y
    /// for `X` (grid-north offset), world X for `Y` (grid-east offset), all
    /// `(c0 + index·h) / 1000`. Not range-checked (callers hold clamped
    /// indices).
    pub fn user_position_km(&self, axis: Axis, index: usize) -> f64 {
        let n = axis.index();
        (self.origin_m[n] + index as f64 * self.h_m[n]) / M_PER_KM
    }

    /// [`Self::user_position_km`], checked: an error unless
    /// `index < n` along `axis`.
    pub fn try_user_position_km(&self, axis: Axis, index: usize) -> crate::Result<f64> {
        check_index(index, self.shape[axis.index()], "plane index")?;
        Ok(self.user_position_km(axis, index))
    }

    /// Inverse of [`Self::user_position_km`], with [`Self::plane_index`]'s rounding and
    /// clamp: c = position_km·1000 along `axis`.
    pub fn index_from_user(&self, axis: Axis, position_km: f64) -> crate::Result<usize> {
        self.index_along(axis, position_km * M_PER_KM)
    }

    /// Pose of the plane image of `axis` = `index` (§3 table). Not range-checked: an
    /// out-of-range index gives the pose of the extrapolated
    /// plane.
    pub fn plane_pose(&self, axis: Axis, index: usize) -> PlanePose {
        let g = *self;
        let [ni, nj, nk] = g.shape;
        let (height, width) = match axis {
            Axis::Z => (ni, nj),
            Axis::X => (nk, nj),
            Axis::Y => (nk, ni),
        };
        let last_k = g.shape[2] - 1;
        let node = match axis {
            Axis::Z => [0, 0, index],
            Axis::X => [index, 0, last_k],
            Axis::Y => [0, index, last_k],
        };
        let [lx, ly, lz] = axis.plane_axes();
        let [qx, qy, qz, qw] = axis.plane_quaternion_xyzw();
        let origin = g.node_world_km(node);
        // (column, row) grid axes of the image (§3 table).
        let (ca, ra) = match axis {
            Axis::Z => (1, 0),
            Axis::X => (1, 2),
            Axis::Y => (0, 2),
        };
        let cell_km = [g.h_m[ca] / M_PER_KM, g.h_m[ra] / M_PER_KM];
        let (hx, hy) = (cell_km[0] / 2.0, cell_km[1] / 2.0);
        let o = origin.to_array();
        let corner = [
            o[0] - (hx * lx[0] + hy * ly[0]),
            o[1] - (hx * lx[1] + hy * ly[1]),
            o[2] - (hx * lx[2] + hy * ly[2]),
        ];
        PlanePose {
            rotation: DQuat::from_xyzw(qx, qy, qz, qw),
            origin_km: origin,
            corner_km: DVec3::from_array(corner),
            cell_km,
            size: [width, height],
            axis_x: DVec3::from_array(lx),
            axis_y: DVec3::from_array(ly),
            normal: DVec3::from_array(lz),
        }
    }
}

/// SW4's georeference (`geometry.Sw4Georef`), without the CRS conversions.

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sw4Georef {
    /// Grid azimuth (degrees clockwise from north of SW4 x).
    pub azimuth_deg: f64,
    /// (lon, lat) of the SW4 origin (degrees).
    pub lon_lat_origin: [f64; 2],
    /// SW4's `grid proj=` PROJ string.
    pub projection: String,
}

impl Sw4Georef {
    /// sin and cos of the azimuth.
    pub fn sin_cos_az(&self) -> (f64, f64) {
        sin_cos_deg(self.azimuth_deg)
    }

    /// Map-grid (e, n, u) to SW4 components: `(e s + n c, e c − n s, −u)` (the matrix is its
    /// own inverse), unfused, left to right, as `geometry.py`.
    pub(crate) fn enu_to_sw4(&self, enu: [f64; 3]) -> [f64; 3] {
        let (s, c) = self.sin_cos_az();
        let [x, y, z] = enu;
        [x * s + y * c, x * c - y * s, -z]
    }
}

/// sin and cos of `deg · (π / 180)`.
pub(crate) fn sin_cos_deg(deg: f64) -> (f64, f64) {
    let az = deg * (core::f64::consts::PI / 180.0);
    az.sin_cos()
}

/// Where a plane image sits in the world (`geometry.PlanePose`).
///
/// `axis_x`, `axis_y` and `normal` are exact unit vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanePose {
    /// Rotation from local (x, y, z = x × y) to world.
    pub rotation: DQuat,
    /// World position (km) of pixel (0, 0)'s node.
    pub origin_km: DVec3,
    /// Quad corner: origin − cell/2·(lx + ly) (km).
    pub corner_km: DVec3,
    /// Pixel size (km) along local x (columns) and y (rows), h / 1000 of those grid
    /// axes. A pyramid level may be anisotropic; equal at level 0.
    pub cell_km: [f64; 2],
    /// Image width (cols) and height (rows).
    pub size: [usize; 2],
    /// World direction of local x (one column step / `cell_km`).
    pub axis_x: DVec3,
    /// World direction of local y (one row step / `cell_km`).
    pub axis_y: DVec3,
    /// World direction of local z = x × y (`geometry.PlanePose.normal_km`): +Z for a depth
    /// slice, **−Y** for an east–west section, +X for a north–south section.
    pub normal: DVec3,
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// Coarsening by a then b is coarsening by a·b, per axis.
        #[test]
        fn level_grid_composes(
            h in 1..=500u32,
            origin in [-20_000..20_000i32, -20_000..20_000i32, 0..5_000i32],
            shape in [1..300usize, 1..300usize, 1..300usize],
            a in [0..=3u32, 0..=3u32, 0..=3u32],
            b in [0..=3u32, 0..=3u32, 0..=3u32],
        ) {
            let g = NodeGrid::isotropic(f64::from(h), origin.map(f64::from), shape);
            let (fa, fb) = (a.map(|e| 1u32 << e), b.map(|e| 1u32 << e));
            let ab = std::array::from_fn(|n| fa[n] * fb[n]);
            prop_assert_eq!(g.level_grid(fa).level_grid(fb), g.level_grid(ab));
        }
    }
}
