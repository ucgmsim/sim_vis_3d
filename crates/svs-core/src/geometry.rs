//! World frame, node grids, plane images and indices: the Rust port of `geometry.py`
//! (DESIGN.md §3). `geometry.py`'s module docstring is normative; this port matches the
//! golden vectors (`testdata/golden/geometry.json`) bit for bit (§18.1).
//!
//! Frames: SW4 (x along azimuth, y along azimuth + 90°, z down, metres from the corner);
//! world (X = y/1000, Y = x/1000, Z = −z/1000, km; X grid east, Y grid north, Z up).
//!
//! Exactness rules followed here (from `geometry.py`'s "Conventions a port ... must
//! reproduce exactly"): every formula is evaluated in f64 in the order Python writes it,
//! never with fused multiply-adds (Rust never contracts `a * b + c` on its own, and this
//! module never calls `mul_add`); indices round with `floor(u + 0.5)` (half up), not
//! `round()` or `round_ties_even()`.

use crate::CoreError;
use crate::fmath;
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

/// Metres per kilometre (`geometry.M_PER_KM`).
pub const M_PER_KM: f64 = 1000.0;

/// A plane's normal axis, in SW4 axes (`geometry.Axis`): `Z` = depth slice (index k),
/// `X` = east–west section (index i), `Y` = north–south section (index j).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    /// SW4 x: an east–west section, fixed i.
    X,
    /// SW4 y: a north–south section, fixed j.
    Y,
    /// SW4 z: a depth slice, fixed k.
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

    /// The user-facing slice kind of this normal (`geometry.kind_of`).
    pub const fn kind(self) -> SliceKind {
        match self {
            Axis::X => SliceKind::Ew,
            Axis::Y => SliceKind::Ns,
            Axis::Z => SliceKind::Depth,
        }
    }

    /// World directions of the plane image's local x (columns), local y (rows) and local
    /// z = x × y (`geometry._PLANE_AXES`; exact unit vectors).
    pub const fn plane_axes(self) -> [[f64; 3]; 3] {
        match self {
            Axis::Z => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            Axis::X => [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            Axis::Y => [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        }
    }

    /// Unit quaternion (x, y, z, w) rotating the plane's local axes to world
    /// (`geometry._PLANE_QUATERNION`): identity; 90° about +X; 120° about (1, 1, 1).
    pub fn plane_quaternion_xyzw(self) -> [f64; 4] {
        match self {
            Axis::Z => [0.0, 0.0, 0.0, 1.0],
            Axis::X => {
                let h = fmath::sqrt(0.5);
                [h, 0.0, 0.0, h]
            }
            Axis::Y => [0.5, 0.5, 0.5, 0.5],
        }
    }
}

/// A slice's user-facing name (`geometry.SliceKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SliceKind {
    /// Depth slice, [`Axis::Z`].
    Depth,
    /// East–west section (constant SW4 x, about constant grid north), [`Axis::X`].
    Ew,
    /// North–south section (constant SW4 y), [`Axis::Y`].
    Ns,
}

impl SliceKind {
    /// The plane normal of this kind.
    pub const fn axis(self) -> Axis {
        match self {
            SliceKind::Depth => Axis::Z,
            SliceKind::Ew => Axis::X,
            SliceKind::Ns => Axis::Y,
        }
    }
}

/// SW4 positions (m, z down) to world positions (km, Z up): `(y, x, −z) / 1000`.
pub fn sw4_to_world_km(xyz_m: [f64; 3]) -> [f64; 3] {
    [xyz_m[1] / M_PER_KM, xyz_m[0] / M_PER_KM, -xyz_m[2] / M_PER_KM]
}

/// World positions (km, Z up) to SW4 positions (m, z down): `(1000 Y, 1000 X, −1000 Z)`.
///
/// Each component is the selected world coordinate times 1000 (Python's matrix product
/// adds exact zeros, which differs only for non-finite inputs in the other components).
pub fn world_km_to_sw4(xyz_km: [f64; 3]) -> [f64; 3] {
    [xyz_km[1] * M_PER_KM, xyz_km[0] * M_PER_KM, -xyz_km[2] * M_PER_KM]
}

/// `floor(u + 0.5)` clamped to `[0, extent − 1]`; non-finite `u` is an error
/// (`geometry._round_clamp`).
fn round_clamp(u: f64, extent: usize) -> Result<usize, CoreError> {
    if !u.is_finite() {
        return Err(CoreError::NonFinite("plane position"));
    }
    let r = fmath::floor(u + 0.5);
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

fn check_index(value: usize, extent: usize, what: &str) -> Result<(), CoreError> {
    if value < extent {
        Ok(())
    } else {
        Err(CoreError::OutOfRange(format!("{what} {value} is outside [0, {}]", extent as i64 - 1)))
    }
}

/// An axis stops halving once it would drop below this many nodes (§27.1).
pub const PYRAMID_MIN_NODES: usize = 16;
/// The coarsest level is the first whose whole volume has at most this many values
/// (§27.1).
pub const PYRAMID_MAX_COARSE_VALUES: usize = 2_000_000;

/// Cumulative per-axis factors of every level of the §27.1 pyramid, level 0 (`[1, 1, 1]`)
/// first: each level halves every axis whose halved count `ceil(n/2)` stays at least
/// [`PYRAMID_MIN_NODES`]; the last level is the first with at most
/// [`PYRAMID_MAX_COARSE_VALUES`] values (or the first that no axis can halve). For a
/// surface pass `nk = 1`.
pub fn pyramid_factors(shape: [usize; 3]) -> Vec<[u32; 3]> {
    pyramid_factors_with(shape, PYRAMID_MIN_NODES, PYRAMID_MAX_COARSE_VALUES)
}

/// [`pyramid_factors`] with other thresholds (fixtures use a smaller coarsest size).
pub fn pyramid_factors_with(
    shape: [usize; 3],
    min_nodes: usize,
    max_coarse_values: usize,
) -> Vec<[u32; 3]> {
    let mut out = vec![[1u32; 3]];
    let mut n = shape;
    while n.iter().product::<usize>() > max_coarse_values {
        let mut f = *out.last().expect("level 0");
        let mut halved = false;
        for a in 0..3 {
            let h = n[a].div_ceil(2);
            if h >= min_nodes {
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
/// R9: the spacing is per axis, because the §27.1 pyramid stops halving an axis below
/// [`PYRAMID_MIN_NODES`] nodes, so a level's factors may differ per axis. Level 0 has
/// equal entries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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

    /// The grid of a level with cumulative factors `factors` (§27.1): per
    /// axis, h' = h·f, n' = ceil(n/f), origin + (f − 1)·h/2. The 2× pyramid of §3 is the
    /// special case `[2^L; 3]`; composes like it (`g.level_grid(a).level_grid(b) ==
    /// g.level_grid(a·b)`, exactly for power-of-two factors).
    pub fn level_grid(&self, factors: [u32; 3]) -> NodeGrid {
        let mut g = *self;
        for (a, f) in factors.into_iter().enumerate() {
            let f = f.max(1);
            // Python: (factor - 1) * h / 2, an int times a float, then halved.
            g.origin_m[a] = self.origin_m[a] + f64::from(f - 1) * self.h_m[a] / 2.0;
            g.h_m[a] = self.h_m[a] * f64::from(f);
            g.shape[a] = self.shape[a].div_ceil(f as usize);
        }
        g
    }

    /// World position (km) of node (i, j, k), evaluated in f64:
    /// `((y0 + j h_j), (x0 + i h_i), −(z0 + k h_k)) / 1000`. Not range-checked (indices
    /// past the grid extrapolate linearly, as in Python).
    pub fn node_world_km(&self, node: [usize; 3]) -> DVec3 {
        self.node_world_km_f64([node[0] as f64, node[1] as f64, node[2] as f64])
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

    /// Image shape (rows, cols) of an axis plane of this grid (§3 table): `(ni, nj)` for
    /// `Z`, `(nk, nj)` for `X`, `(nk, ni)` for `Y`.
    ///
    /// R9: the plane methods act on `self`; for a coarser level, call them on
    /// [`Self::level_grid`] (Python's `level=L` argument is `level_grid([2^L; 3])`).
    pub fn plane_shape(&self, axis: Axis) -> (usize, usize) {
        let [ni, nj, nk] = self.shape;
        match axis {
            Axis::Z => (ni, nj),
            Axis::X => (nk, nj),
            Axis::Y => (nk, ni),
        }
    }

    /// Node (i, j, k) at `image[row, col]` of the plane `axis` = `index` (§3 table):
    /// `(row, col, index)` for `Z`, `(index, col, nk − 1 − row)` for `X`,
    /// `(col, index, nk − 1 − row)` for `Y`.
    ///
    /// Errors with [`CoreError::OutOfRange`] (Python's `IndexError`) if `index`, `row` or
    /// `col` is out of range.
    pub fn pixel_to_node(
        &self,
        axis: Axis,
        index: usize,
        row: usize,
        col: usize,
    ) -> Result<[usize; 3], CoreError> {
        let shape = self.shape;
        let (height, width) = self.plane_shape(axis);
        check_index(index, shape[axis.index()], "plane index")?;
        check_index(row, height, "row")?;
        check_index(col, width, "column")?;
        let nk = shape[2];
        Ok(match axis {
            Axis::Z => [row, col, index],
            Axis::X => [index, col, nk - 1 - row],
            Axis::Y => [col, index, nk - 1 - row],
        })
    }

    /// (row, col) of a node in the image of the plane normal to `axis` through it; the
    /// plane's index is `node[axis.index()]`.
    ///
    /// Errors with [`CoreError::OutOfRange`] if the node is outside the grid.
    pub fn node_to_pixel(&self, axis: Axis, node: [usize; 3]) -> Result<(usize, usize), CoreError> {
        let [ni, nj, nk] = self.shape;
        let [i, j, k] = node;
        check_index(i, ni, "i")?;
        check_index(j, nj, "j")?;
        check_index(k, nk, "k")?;
        Ok(match axis {
            Axis::Z => (i, j),
            Axis::X => (nk - 1 - k, j),
            Axis::Y => (nk - 1 - k, i),
        })
    }

    /// Index of the plane of normal `axis` nearest to a world position:
    /// u = (c − c0)/h along the normal (c in SW4 m: 1000 Y for `X`, 1000 X for `Y`,
    /// −1000 Z for `Z`), floor(u + 0.5) in f64, clamped to [0, n − 1]. Only the
    /// coordinate along the normal is read. Non-finite input (or c overflowing to ±inf)
    /// is [`CoreError::NonFinite`].
    pub fn plane_index(&self, axis: Axis, world_km: [f64; 3]) -> Result<usize, CoreError> {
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
    fn index_along(&self, axis: Axis, c_m: f64) -> Result<usize, CoreError> {
        let u = self.u_along(axis, c_m);
        round_clamp(u, self.shape[axis.index()])
    }

    /// User-facing position of a plane (§3): depth (km, positive down) for `Z`, world Y
    /// for `X` (grid-north offset), world X for `Y` (grid-east offset), all
    /// `(c0 + index·h) / 1000`. Not range-checked (Python raises `IndexError`; callers
    /// here hold clamped indices).
    pub fn user_position_km(&self, axis: Axis, index: usize) -> f64 {
        let n = axis.index();
        (self.origin_m[n] + index as f64 * self.h_m[n]) / M_PER_KM
    }

    /// [`Self::user_position_km`], checked like Python: [`CoreError::OutOfRange`] unless
    /// `index < n` along `axis`.
    pub fn try_user_position_km(&self, axis: Axis, index: usize) -> Result<f64, CoreError> {
        check_index(index, self.shape[axis.index()], "plane index")?;
        Ok(self.user_position_km(axis, index))
    }

    /// [`Self::plane_pose`], checked like Python: [`CoreError::OutOfRange`] unless
    /// `index < n` along `axis`.
    pub fn try_plane_pose(&self, axis: Axis, index: usize) -> Result<PlanePose, CoreError> {
        check_index(index, self.shape[axis.index()], "plane index")?;
        Ok(self.plane_pose(axis, index))
    }

    /// Inverse of [`Self::user_position_km`], with [`Self::plane_index`]'s rounding and
    /// clamp: c = position_km·1000 along the kind's axis.
    pub fn index_from_user(&self, kind: SliceKind, position_km: f64) -> Result<usize, CoreError> {
        self.index_along(kind.axis(), position_km * M_PER_KM)
    }

    /// Pose of the plane image of `axis` = `index` (§3 table). Not range-checked (Python
    /// raises `IndexError`): an out-of-range index gives the pose of the extrapolated
    /// plane.
    pub fn plane_pose(&self, axis: Axis, index: usize) -> PlanePose {
        let g = *self;
        let (height, width) = self.plane_shape(axis);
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
///
/// R0: `crs_to_sw4`/`sw4_to_crs` need PROJ and are used only by Python's `prepare`; the
/// Rust port has the map and ENU conversions only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Sw4Georef {
    /// Grid azimuth (degrees clockwise from north of SW4 x).
    pub azimuth_deg: f64,
    /// (lon, lat) of the SW4 origin (degrees).
    pub lon_lat_origin: [f64; 2],
    /// SW4's `grid proj=` PROJ string.
    pub projection: String,
}

impl Sw4Georef {
    /// sin and cos of `radians(azimuth_deg)` = `azimuth_deg · (π / 180)` (Python's
    /// `math.radians`; Rust's `to_radians` is the same product).
    pub fn sin_cos_az(&self) -> (f64, f64) {
        sin_cos_deg(self.azimuth_deg)
    }

    /// The symmetric, self-inverse component matrix (rows): `[[s, c, 0], [c, −s, 0],
    /// [0, 0, −1]]` with s, c of the azimuth.
    pub fn component_matrix(&self) -> [[f64; 3]; 3] {
        let (s, c) = self.sin_cos_az();
        [[s, c, 0.0], [c, -s, 0.0], [0.0, 0.0, -1.0]]
    }

    /// SW4 (x, y) m to map-grid (easting, northing) m relative to the origin's (e0, n0):
    /// `(x s + y c, x c − y s)`.
    pub fn sw4_to_map(&self, xy_m: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.sin_cos_az();
        let [x, y] = xy_m;
        [x * s + y * c, x * c - y * s]
    }

    /// Inverse of [`Self::sw4_to_map`] (`(Δe s + Δn c, Δe c − Δn s)`, relative to (e0, n0)).
    pub fn map_to_sw4(&self, en_m: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.sin_cos_az();
        let [de, dn] = en_m;
        [de * s + dn * c, de * c - dn * s]
    }

    /// SW4 components (x, y, z down) to map-grid (e, n, u) (§3; symmetric, own inverse):
    /// `(x s + y c, x c − y s, −z)`, unfused, left to right, as `geometry.py`.
    /// Non-finite inputs follow IEEE rules (at azimuth 0, `inf · sin = inf · 0 = NaN`).
    pub fn to_enu(&self, xyz: [f64; 3]) -> [f64; 3] {
        let (s, c) = self.sin_cos_az();
        rotate(xyz, s, c)
    }

    /// Map-grid (e, n, u) to SW4 components (the same matrix: it is its own inverse).
    pub fn from_enu(&self, enu: [f64; 3]) -> [f64; 3] {
        let (s, c) = self.sin_cos_az();
        rotate(enu, s, c)
    }
}

/// sin and cos of `deg · (π / 180)`.
pub(crate) fn sin_cos_deg(deg: f64) -> (f64, f64) {
    let az = deg * (core::f64::consts::PI / 180.0);
    (fmath::sin(az), fmath::cos(az))
}

/// `geometry.Sw4Georef._rotate`, unfused.
fn rotate(v: [f64; 3], s: f64, c: f64) -> [f64; 3] {
    let [x, y, z] = v;
    [x * s + y * c, x * c - y * s, -z]
}

/// Where a plane image sits in the world (`geometry.PlanePose`).
///
/// WP-R1 added `axis_x`, `axis_y` and `normal` (exact unit vectors; Python's
/// `_PLANE_AXES`), so callers need not recover them from the quaternion with rounding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanePose {
    /// Rotation from local (x, y, z = x × y) to world.
    pub rotation: DQuat,
    /// World position (km) of pixel (0, 0)'s node.
    pub origin_km: DVec3,
    /// Quad corner: origin − cell/2·(lx + ly) (km).
    pub corner_km: DVec3,
    /// Pixel size (km) along local x (columns) and y (rows), h / 1000 of those grid
    /// axes. R9: two entries since a pyramid level may be anisotropic; equal at level 0.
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

impl PlanePose {
    /// World position (km) of the centre of pixel (row, col):
    /// `origin + (col·cell)·lx + (row·cell)·ly`, per component, left to right.
    pub fn pixel_world_km(&self, row: f64, col: f64) -> DVec3 {
        let c = col * self.cell_km[0];
        let r = row * self.cell_km[1];
        let o = self.origin_km.to_array();
        let lx = self.axis_x.to_array();
        let ly = self.axis_y.to_array();
        DVec3::new(
            o[0] + c * lx[0] + r * ly[0],
            o[1] + c * lx[1] + r * ly[1],
            o[2] + c * lx[2] + r * ly[2],
        )
    }

    /// Rotation matrix rows (columns are local x, y, z in world), exact
    /// (`geometry.PlanePose.rotation`).
    pub fn rotation_rows(&self) -> [[f64; 3]; 3] {
        let (x, y, z) = (self.axis_x, self.axis_y, self.normal);
        [[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]]
    }
}

/// An oblique plane (§3 "Oblique slices"): strike φ clockwise from world +Y, dip δ,
/// through a point. Local x = strike, local y = up-dip, normal = d × s.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObliquePlane {
    /// A point on the plane, world km.
    pub point_km: [f64; 3],
    /// Strike (degrees clockwise from world +Y).
    pub strike_deg: f64,
    /// Dip (degrees, 0..=90).
    pub dip_deg: f64,
}

impl ObliquePlane {
    /// (local x = strike vector s, local y = −down-dip, normal n), unit vectors in world km:
    /// s = (sin φ, cos φ, 0), d = (cos δ cos φ, −cos δ sin φ, −sin δ),
    /// n = d × s = (sin δ cos φ, −sin δ sin φ, cos δ). With δ = 90°, φ = 0 these are the
    /// N–S section's axes; with φ = 90°, the E–W section's (normal −Y), up to rounding of
    /// cos 90° ≈ 6e−17.
    pub fn axes(&self) -> [DVec3; 3] {
        let (sp, cp) = sin_cos_deg(self.strike_deg);
        let (sd, cd) = sin_cos_deg(self.dip_deg);
        let s = DVec3::new(sp, cp, 0.0);
        let up_dip = DVec3::new(-(cd * cp), cd * sp, sd);
        let n = DVec3::new(sd * cp, -(sd * sp), cd);
        [s, up_dip, n]
    }

    /// Checks the plane: finite point and angles, dip in [0, 90].
    pub fn validate(&self) -> Result<(), CoreError> {
        if !(self.point_km.iter().all(|v| v.is_finite())
            && self.strike_deg.is_finite()
            && self.dip_deg.is_finite())
        {
            return Err(CoreError::NonFinite("oblique plane"));
        }
        if !(0.0..=90.0).contains(&self.dip_deg) {
            return Err(CoreError::Domain(format!(
                "dip must be in [0, 90] degrees, not {}",
                self.dip_deg
            )));
        }
        Ok(())
    }
}

/// A plane to sample: an axis plane at a node index of some level, or an oblique plane.
///
/// R0: §10.4's `plane_image` takes a `PlaneSpec` that the design never defines. It lives
/// here (not in svs-session) because svs-store, which does not depend on the session,
/// needs it. The index is a level-0 index; `plane_image`'s `level` argument picks the
/// level sampled.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlaneSpec {
    /// The axis plane normal to `axis` at level-0 node `index`.
    Axis {
        /// Normal axis.
        axis: Axis,
        /// Level-0 node index along `axis`.
        index: u32,
    },
    /// An oblique plane.
    Oblique(ObliquePlane),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> NodeGrid {
        NodeGrid::isotropic(200.0, [6000.0, 6000.0, 0.0], [40, 36, 20])
    }

    #[test]
    fn level_composes() {
        let g = grid();
        let p = |l: u32| [1u32 << l; 3];
        for a in 0..4u32 {
            for b in 0..4u32 {
                assert_eq!(g.level_grid(p(a)).level_grid(p(b)), g.level_grid(p(a + b)), "{a} {b}");
            }
        }
        // Anisotropic factors compose per axis.
        let f = [2, 4, 1];
        assert_eq!(g.level_grid(f).level_grid([2, 1, 2]), g.level_grid([4, 4, 2]));
    }

    #[test]
    fn pyramid() {
        assert_eq!(pyramid_factors([100, 100, 100]), vec![[1; 3]]);
        // 2000 × 2000 × 100: k stops below 16 nodes (100 → 50 → 25 → stays).
        let f = pyramid_factors([2000, 2000, 100]);
        assert_eq!(&f[..4], &[[1, 1, 1], [2, 2, 2], [4, 4, 4], [8, 8, 4]]);
        let last = *f.last().unwrap();
        let n = |s: usize, f: u32| s.div_ceil(f as usize);
        assert!(n(2000, last[0]) * n(2000, last[1]) * n(100, last[2]) <= 2_000_000);
        // Surface: nk = 1 never halves.
        assert!(pyramid_factors([4000, 4000, 1]).iter().all(|f| f[2] == 1));
        // Axes below 32 nodes never halve; the others carry on.
        assert_eq!(pyramid_factors([20, 20, 20_000]), vec![[1, 1, 1], [1, 1, 2], [1, 1, 4]]);
    }

    #[test]
    fn anisotropic_level() {
        let g = grid();
        let p = g.level_grid([4, 4, 2]);
        assert_eq!(p.h_m, [800.0, 800.0, 400.0]);
        // Origin offset (f − 1)·h/2 per axis.
        assert_eq!(p.origin_m, [6000.0 + 300.0, 6000.0 + 300.0, 100.0]);
        assert_eq!(p.shape, [10, 9, 10]);
        // Anisotropic plane pose: cell sizes follow the image's column and row axes.
        assert_eq!(p.plane_pose(Axis::X, 0).cell_km, [0.8, 0.4]);
        assert_eq!(p.plane_pose(Axis::Z, 0).cell_km, [0.8, 0.8]);
        assert_eq!(p.plane_pose(Axis::Y, 0).cell_km, [0.8, 0.4]);
    }

    #[test]
    fn oblique_axes_reduce_to_sections() {
        let ns = ObliquePlane { point_km: [0.0; 3], strike_deg: 0.0, dip_deg: 90.0 }.axes();
        let ew = ObliquePlane { point_km: [0.0; 3], strike_deg: 90.0, dip_deg: 90.0 }.axes();
        for (got, want) in ns.iter().zip(Axis::Y.plane_axes()) {
            assert!((*got - DVec3::from_array(want)).length() < 1e-15, "{got} {want:?}");
        }
        for (got, want) in ew.iter().zip(Axis::X.plane_axes()) {
            assert!((*got - DVec3::from_array(want)).length() < 1e-15, "{got} {want:?}");
        }
        // Right-handed: n = x × y, all unit.
        let p = ObliquePlane { point_km: [1.0, 2.0, -3.0], strike_deg: 59.0, dip_deg: 37.0 };
        let [x, y, n] = p.axes();
        assert!((x.cross(y) - n).length() < 1e-15);
        for v in [x, y, n] {
            assert!((v.length() - 1.0).abs() < 1e-15);
        }
        assert!(p.validate().is_ok());
        assert!(ObliquePlane { dip_deg: 91.0, ..p }.validate().is_err());
        assert!(ObliquePlane { strike_deg: f64::NAN, ..p }.validate().is_err());
    }

    #[test]
    fn quaternions_match_axes() {
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            let [qx, qy, qz, qw] = axis.plane_quaternion_xyzw();
            let q = DQuat::from_xyzw(qx, qy, qz, qw);
            let [lx, ly, lz] = axis.plane_axes();
            for (local, world) in [(DVec3::X, lx), (DVec3::Y, ly), (DVec3::Z, lz)] {
                assert!((q * local - DVec3::from_array(world)).length() < 1e-15);
            }
        }
    }

    #[test]
    fn round_clamp_rules() {
        assert_eq!(round_clamp(0.5, 10), Ok(1));
        assert_eq!(round_clamp(1.5, 10), Ok(2)); // half up, not to even
        assert_eq!(round_clamp(-0.5, 10), Ok(0));
        assert_eq!(round_clamp(-0.0, 10), Ok(0));
        assert_eq!(round_clamp(-1e300, 10), Ok(0));
        assert_eq!(round_clamp(1e300, 10), Ok(9));
        assert_eq!(round_clamp(8.5, 10), Ok(9));
        assert!(round_clamp(f64::NAN, 10).is_err());
        assert!(round_clamp(f64::INFINITY, 10).is_err());
        assert!(round_clamp(f64::NEG_INFINITY, 10).is_err());
    }
}
