"""SW4's frames, the world frame, and where slice planes sit (DESIGN.md §3).

Three frames are involved:

- **SW4 frame**: x along the grid azimuth ``az`` (degrees clockwise from
  north), y along ``az + 90``, z down, in metres from the domain's corner. It
  is right-handed (like north-east-down).
- **Map frame**: easting and northing (m) in SW4's own projection, the PROJ
  string SW4 builds from its ``grid`` command. Grid point (x, y) sits at::

      e_map = e0 + x sin(az) + y cos(az)
      n_map = n0 + x cos(az) - y sin(az)

  where (e0, n0) is the grid command's (lon, lat) projected from
  `SW4_GEOGRAPHIC_CRS`. This relation and the PROJ string are vendored from
  ``shake_movie.sw4_images.GridGeometry`` (ucgmsim/shake_movie, MIT licence),
  which follows SW4's ``GeographicProjection.C``.
- **World frame**: what every viewer draws in. Grid-aligned, right-handed,
  Z up, in km, with its origin at SW4's (0, 0, 0)::

      X = y / 1000,   Y = x / 1000,   Z = -z / 1000

  The matrix `SW4_TO_WORLD_AXES` has determinant +1. X is grid east and Y
  grid north, which differ from map east and north by the azimuth's
  difference from 0 (or 360) degrees.

**Conventions a port to another language must reproduce exactly.**

- **Pyramid levels.** Level L has spacing ``h_L = h * 2**L`` and shape
  ``n_L = ceil(n / 2**L) = (n + 2**L - 1) // 2**L`` on each axis. Its node
  (i, j, k) is the centre of the level-0 block it averages, so the level-L
  origin is the level-0 origin plus ``(2**L - 1) * h / 2`` on all three axes,
  z included. Positions are nominal: at an odd extent the last block is
  edge-replicated, and its node is placed at the block's nominal centre, up
  to ``(2**L - 1) * h / 2`` beyond the last level-0 node.
  ``NodeGrid.level`` composes: ``g.level(1).level(1) == g.level(2)``.
- **Node position.** Node (i, j, k) of a (level) grid is at world
  ``((y0 + j h), (x0 + i h), -(z0 + k h)) / 1000`` km, evaluated in float64.
- **Plane images.** See `Axis` and `pixel_to_node`. Row 0 is local y = 0, and
  sections flip k so that local y points up.
- **Cells.** Each pixel is a square cell of side ``h_L`` centred on its node.
  A plane's quad therefore spans from ``origin - cell/2 (lx + ly)`` to
  ``origin + (width - 1/2) cell lx + (height - 1/2) cell ly``, where lx and ly
  are its local axes in the world frame (`PlanePose.corner_km`).
- **Index from position.** ``u = (c - c0_L) / h_L`` with c the SW4
  coordinate (m) along the plane normal and c0_L the level-L origin on that
  axis; the index is ``floor(u + 0.5)`` (round half up, evaluated in float64,
  not banker's rounding), then clamped to ``[0, n_L - 1]``. Non-finite input
  is an error.
- **Components.** SW4 components rotate to map east, north, up by the same
  matrix as positions: ``v_e = v_x sin(az) + v_y cos(az)``,
  ``v_n = v_x cos(az) - v_y sin(az)``, ``v_u = -v_z``, with
  ``az = radians(azimuth_deg)``, each evaluated in float64 as written (no
  fused multiply-add). The matrix is symmetric and its own inverse.
"""

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pyproj import CRS, Transformer

M_PER_KM: Final = 1000.0
"""Metres per kilometre: SW4 lengths are in m, world lengths in km."""

SW4_GEOGRAPHIC_CRS: Final = "+proj=latlong +datum=NAD83"
"""The geographic CRS SW4 projects its grid origin's (lon, lat) from
(``GeographicProjection.C``; vendored from shake_movie)."""

GRID_PROJECTION_PARAMETERS: Final = {
    "proj": ("+proj=", False),
    "ellps": (" +ellps=", False),
    "datum": (" +datum=", False),
    "lon_p": (" +lon_0=", True),
    "lat_p": (" +lat_0=", True),
    "scale": (" +scale=", True),
}
"""How SW4's ``grid`` command parameters become its PROJ string, in SW4's
order, with whether SW4 reads the value as a number. Numbers are written with
``:g``, matching the six significant digits C++ streams give ``atof``'s
result. Vendored from ``shake_movie.sw4_images`` (MIT licence)."""

SW4_TO_WORLD_AXES: Final = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
)
"""World axes from SW4 axes: ``world = SW4_TO_WORLD_AXES @ sw4 / 1000``. It
is symmetric, its own inverse, and has determinant +1."""


@functools.lru_cache(maxsize=32)
def _transformer(source: str, target: str) -> Transformer:
    """A cached transformer between two CRSs, in (east, north) axis order."""
    return Transformer.from_crs(
        CRS.from_user_input(source), CRS.from_user_input(target), always_xy=True
    )


def _float64(values: ArrayLike) -> NDArray[np.float64]:
    """``values`` as a float64 array."""
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class Sw4Georef:
    """Where SW4's grid sits on the Earth.

    Vendored from ``shake_movie.sw4_images.GridGeometry`` (ucgmsim/shake_movie,
    MIT licence), with the map-frame relation of the module docstring.
    """

    lon: float
    """Longitude of the grid origin (degrees), from the ``grid`` command."""
    lat: float
    """Latitude of the grid origin (degrees), from the ``grid`` command."""
    azimuth_deg: float
    """Bearing of SW4's x axis, degrees clockwise from map north."""
    projection: str
    """The PROJ string SW4 projects with (see `GRID_PROJECTION_PARAMETERS`)."""

    @classmethod
    def from_grid_command(cls, grid: Mapping[str, str]) -> Self:
        """Build the georeference from the parameters of SW4's ``grid`` command.

        Parameters
        ----------
        grid : Mapping[str, str]
            The ``grid`` command's parameters, as written in the input file.

        Returns
        -------
        Sw4Georef
            The grid's georeference; azimuth 0 if ``az`` is not given.

        Raises
        ------
        ValueError
            If the grid has no map projection or origin.
        """
        if "proj" not in grid or "lon" not in grid or "lat" not in grid:
            raise ValueError(
                "The SW4 grid command must set proj, lon and lat to place the"
                " simulation on a map."
            )
        projection = "".join(
            prefix + (f"{float(grid[key]):g}" if numeric else grid[key])
            for key, (prefix, numeric) in GRID_PROJECTION_PARAMETERS.items()
            if key in grid
        )
        return cls(
            lon=float(grid["lon"]),
            lat=float(grid["lat"]),
            azimuth_deg=float(grid.get("az", 0.0)),
            projection=projection,
        )

    @property
    def map_origin_m(self) -> tuple[float, float]:
        """The grid origin in the map frame, (e0, n0) (m).

        Returns
        -------
        tuple[float, float]
            Easting and northing of SW4's (x, y) = (0, 0) in `projection`.
        """
        e0, n0 = _transformer(SW4_GEOGRAPHIC_CRS, self.projection).transform(
            self.lon, self.lat
        )
        return float(e0), float(n0)

    def _sin_cos(self) -> tuple[float, float]:
        """Sine and cosine of the azimuth."""
        az = math.radians(self.azimuth_deg)
        return math.sin(az), math.cos(az)

    def sw4_to_map(
        self, x_m: ArrayLike, y_m: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map SW4 grid coordinates to the map frame.

        Parameters
        ----------
        x_m : ArrayLike
            SW4 x coordinates (m).
        y_m : ArrayLike
            SW4 y coordinates (m), broadcastable against `x_m`.

        Returns
        -------
        easting : NDArray[np.float64]
            Map easting in `projection` (m).
        northing : NDArray[np.float64]
            Map northing in `projection` (m).
        """
        x, y = _float64(x_m), _float64(y_m)
        e0, n0 = self.map_origin_m
        s, c = self._sin_cos()
        return e0 + x * s + y * c, n0 + x * c - y * s

    def map_to_sw4(
        self, e_m: ArrayLike, n_m: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map map-frame coordinates to SW4 grid coordinates.

        Parameters
        ----------
        e_m : ArrayLike
            Map easting in `projection` (m).
        n_m : ArrayLike
            Map northing in `projection` (m), broadcastable against `e_m`.

        Returns
        -------
        x : NDArray[np.float64]
            SW4 x coordinates (m).
        y : NDArray[np.float64]
            SW4 y coordinates (m).
        """
        e0, n0 = self.map_origin_m
        de, dn = _float64(e_m) - e0, _float64(n_m) - n0
        s, c = self._sin_cos()
        return de * s + dn * c, de * c - dn * s

    def crs_to_sw4(
        self, east_m: ArrayLike, north_m: ArrayLike, crs_wkt: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map coordinates in another CRS to SW4 grid coordinates.

        Parameters
        ----------
        east_m : ArrayLike
            First coordinate in `crs_wkt`, in traditional GIS order (easting,
            or longitude for a geographic CRS), in that CRS's units (m for a
            projected CRS such as NZTM).
        north_m : ArrayLike
            Second coordinate (northing, or latitude).
        crs_wkt : str
            The CRS, as WKT or anything ``pyproj.CRS.from_user_input`` takes.

        Returns
        -------
        x : NDArray[np.float64]
            SW4 x coordinates (m).
        y : NDArray[np.float64]
            SW4 y coordinates (m).
        """
        e, n = _transformer(crs_wkt, self.projection).transform(
            _float64(east_m), _float64(north_m)
        )
        return self.map_to_sw4(e, n)

    def sw4_to_crs(
        self, x_m: ArrayLike, y_m: ArrayLike, crs_wkt: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map SW4 grid coordinates to another CRS, the inverse of `crs_to_sw4`.

        Parameters
        ----------
        x_m : ArrayLike
            SW4 x coordinates (m).
        y_m : ArrayLike
            SW4 y coordinates (m).
        crs_wkt : str
            The CRS, as WKT or anything ``pyproj.CRS.from_user_input`` takes.

        Returns
        -------
        east : NDArray[np.float64]
            First coordinate in `crs_wkt` (traditional GIS order).
        north : NDArray[np.float64]
            Second coordinate in `crs_wkt`.
        """
        e, n = self.sw4_to_map(x_m, y_m)
        east, north = _transformer(self.projection, crs_wkt).transform(e, n)
        return _float64(east), _float64(north)

    def _rotate(self, v: ArrayLike) -> NDArray[np.float64]:
        """The symmetric, self-inverse component rotation, unfused, left to right.

        A matrix product (``@``) goes through BLAS, which may fuse
        multiply-adds and add the zero terms, so its last bit depends on the
        machine (and ``0 x inf`` would give NaN). Written out, the result is
        reproducible and matches a port evaluating the same formula.
        """
        v = _float64(v)
        s, c = self._sin_cos()
        x, y, z = v[..., 0], v[..., 1], v[..., 2]
        return np.stack([x * s + y * c, x * c - y * s, -z], axis=-1)

    def to_enu(self, v_xyz: ArrayLike) -> NDArray[np.float64]:
        """Rotate vectors from SW4 components to map east, north, up.

        East and north are the map projection's grid directions, which differ
        from true east and north by the projection's meridian convergence.

        Parameters
        ----------
        v_xyz : ArrayLike
            Vectors ``(..., 3)`` in SW4 components x, y, z (z down).

        Returns
        -------
        NDArray[np.float64]
            The same vectors ``(..., 3)`` as east, north, up:
            ``(x sin(az) + y cos(az), x cos(az) - y sin(az), -z)``, each
            evaluated in float64 without fused multiply-adds.
        """
        return self._rotate(v_xyz)

    def from_enu(self, v_enu: ArrayLike) -> NDArray[np.float64]:
        """Rotate vectors from map east, north, up to SW4 components.

        Parameters
        ----------
        v_enu : ArrayLike
            Vectors ``(..., 3)`` as east, north, up.

        Returns
        -------
        NDArray[np.float64]
            The same vectors ``(..., 3)`` in SW4 components x, y, z (z down).
        """
        # The matrix is its own inverse.
        return self._rotate(v_enu)


def sw4_to_world_km(xyz_m: ArrayLike) -> NDArray[np.float64]:
    """Map SW4 positions to world positions.

    Parameters
    ----------
    xyz_m : ArrayLike
        Positions ``(..., 3)`` in SW4's frame (m, z down).

    Returns
    -------
    NDArray[np.float64]
        Positions ``(..., 3)`` in the world frame (km, Z up):
        ``(y, x, -z) / 1000``.
    """
    return _float64(xyz_m) @ SW4_TO_WORLD_AXES.T / M_PER_KM


def world_km_to_sw4(xyz_km: ArrayLike) -> NDArray[np.float64]:
    """Map world positions to SW4 positions, the inverse of `sw4_to_world_km`.

    Parameters
    ----------
    xyz_km : ArrayLike
        Positions ``(..., 3)`` in the world frame (km, Z up).

    Returns
    -------
    NDArray[np.float64]
        Positions ``(..., 3)`` in SW4's frame (m, z down):
        ``(1000 Y, 1000 X, -1000 Z)``.
    """
    return _float64(xyz_km) @ SW4_TO_WORLD_AXES.T * M_PER_KM


class Axis(StrEnum):
    """A plane's normal, in SW4 axes (internal; users see `SliceKind`).

    The image of a plane is ``image[row, col]``, holding these nodes (with
    ``nk`` the level's k extent):

    - `Z` (depth slice at k): node (i=row, j=col, k);
    - `X` (east-west section at i): node (i, j=col, k=nk-1-row);
    - `Y` (north-south section at j): node (i=col, j, k=nk-1-row).
    """

    X = "x"
    """Normal along SW4 x: a plane of constant i, the east-west section."""
    Y = "y"
    """Normal along SW4 y: a plane of constant j, the north-south section."""
    Z = "z"
    """Normal along SW4 z: a plane of constant k, the depth slice."""


class SliceKind(StrEnum):
    """A slice's user-facing name, in map terms."""

    DEPTH = "depth"
    """Depth slice, `Axis.Z`."""
    EW = "ew"
    """East-west section (constant SW4 x, about constant northing), `Axis.X`."""
    NS = "ns"
    """North-south section (constant SW4 y), `Axis.Y`."""


_AXIS_OF_KIND: Final = {
    SliceKind.DEPTH: Axis.Z,
    SliceKind.EW: Axis.X,
    SliceKind.NS: Axis.Y,
}
_KIND_OF_AXIS: Final = {axis: kind for kind, axis in _AXIS_OF_KIND.items()}
_SW4_AXIS_INDEX: Final = {Axis.X: 0, Axis.Y: 1, Axis.Z: 2}


def axis_of(kind: SliceKind) -> Axis:
    """The internal normal axis of a slice kind.

    Parameters
    ----------
    kind : SliceKind
        The slice kind.

    Returns
    -------
    Axis
        `Axis.Z` for a depth slice, `Axis.X` for east-west, `Axis.Y` for
        north-south.
    """
    return _AXIS_OF_KIND[SliceKind(kind)]


def kind_of(axis: Axis) -> SliceKind:
    """The slice kind of an internal normal axis, the inverse of `axis_of`.

    Parameters
    ----------
    axis : Axis
        The normal axis.

    Returns
    -------
    SliceKind
        The user-facing kind.
    """
    return _KIND_OF_AXIS[Axis(axis)]


@dataclass(frozen=True)
class NodeGrid:
    """A regular node grid in SW4's frame, in SW4's (i, j, k) order."""

    h_m: float
    """Node spacing h (m), the same on all three axes."""
    origin_m: tuple[float, float, float]
    """SW4 coordinate (x0, y0, z0) of node (0, 0, 0) (m)."""
    shape: tuple[int, int, int]
    """Node counts (ni, nj, nk)."""

    def __post_init__(self) -> None:
        """Normalise the field types and check the grid is non-empty."""
        object.__setattr__(self, "h_m", float(self.h_m))
        object.__setattr__(self, "origin_m", tuple(float(v) for v in self.origin_m))
        object.__setattr__(self, "shape", tuple(int(n) for n in self.shape))
        if len(self.origin_m) != 3 or len(self.shape) != 3:
            raise ValueError("A node grid has a 3-vector origin and a 3-vector shape.")
        if not (math.isfinite(self.h_m) and self.h_m > 0):
            raise ValueError(f"Node spacing must be positive, not {self.h_m}.")
        if min(self.shape) < 1:
            raise ValueError(
                f"A node grid needs at least one node per axis, not {self.shape}."
            )

    def level(self, level: int) -> "NodeGrid":
        """The grid of pyramid level `level` relative to this one.

        Parameters
        ----------
        level : int
            Pyramid level L >= 0; 0 returns this grid.

        Returns
        -------
        NodeGrid
            Spacing ``h 2**L``, origin shifted by ``(2**L - 1) h / 2`` on every
            axis, shape ``ceil(n / 2**L)`` on every axis.

        Raises
        ------
        ValueError
            If `level` is negative.
        """
        if level < 0:
            raise ValueError(f"Pyramid level must be >= 0, not {level}.")
        factor = 1 << level
        offset = (factor - 1) * self.h_m / 2
        x0, y0, z0 = self.origin_m
        ni, nj, nk = self.shape
        return NodeGrid(
            h_m=self.h_m * factor,
            origin_m=(x0 + offset, y0 + offset, z0 + offset),
            shape=(
                (ni + factor - 1) // factor,
                (nj + factor - 1) // factor,
                (nk + factor - 1) // factor,
            ),
        )


def node_world_km(grid: NodeGrid, i: ArrayLike, j: ArrayLike, k: ArrayLike) -> NDArray:
    """World position of a node.

    Parameters
    ----------
    grid : NodeGrid
        The grid the indices refer to (a level grid for level indices).
    i, j, k : ArrayLike
        Node indices, broadcastable together. They are not range-checked, so
        indices past the grid extrapolate linearly.

    Returns
    -------
    NDArray
        ``(..., 3)`` float64 world positions (km), ``(3,)`` for scalar
        indices: ``((y0 + j h), (x0 + i h), -(z0 + k h)) / 1000``.
    """
    x0, y0, z0 = grid.origin_m
    h = grid.h_m
    i, j, k = np.broadcast_arrays(_float64(i), _float64(j), _float64(k))
    return np.stack(
        [(y0 + j * h) / M_PER_KM, (x0 + i * h) / M_PER_KM, -(z0 + k * h) / M_PER_KM],
        axis=-1,
    )


def plane_shape(grid: NodeGrid, axis: Axis, level: int = 0) -> tuple[int, int]:
    """The image shape of a plane.

    Parameters
    ----------
    grid : NodeGrid
        The level-0 grid.
    axis : Axis
        The plane's normal.
    level : int, optional
        Pyramid level.

    Returns
    -------
    tuple[int, int]
        ``(height, width)`` = (rows, cols): ``(ni_L, nj_L)`` for `Axis.Z`,
        ``(nk_L, nj_L)`` for `Axis.X`, ``(nk_L, ni_L)`` for `Axis.Y`.
    """
    ni, nj, nk = grid.level(level).shape
    match Axis(axis):
        case Axis.Z:
            return ni, nj
        case Axis.X:
            return nk, nj
        case Axis.Y:
            return nk, ni


def _check_index(value: int, extent: int, what: str) -> None:
    """Raise IndexError unless 0 <= value < extent."""
    if not 0 <= value < extent:
        raise IndexError(f"{what} {value} is outside [0, {extent - 1}].")


def pixel_to_node(
    grid: NodeGrid, axis: Axis, index: int, row: int, col: int, level: int = 0
) -> tuple[int, int, int]:
    """The node a plane's pixel shows.

    Parameters
    ----------
    grid : NodeGrid
        The level-0 grid.
    axis : Axis
        The plane's normal.
    index : int
        The plane's node index along `axis`, at `level`.
    row, col : int
        The pixel.
    level : int, optional
        Pyramid level.

    Returns
    -------
    tuple[int, int, int]
        Level-L node (i, j, k): ``(row, col, index)`` for `Axis.Z`,
        ``(index, col, nk_L - 1 - row)`` for `Axis.X` and
        ``(col, index, nk_L - 1 - row)`` for `Axis.Y`.

    Raises
    ------
    IndexError
        If `index`, `row` or `col` is out of range.
    """
    axis = Axis(axis)
    shape = grid.level(level).shape
    height, width = plane_shape(grid, axis, level)
    _check_index(index, shape[_SW4_AXIS_INDEX[axis]], f"{axis} index")
    _check_index(row, height, "Row")
    _check_index(col, width, "Column")
    nk = shape[2]
    match axis:
        case Axis.Z:
            return row, col, index
        case Axis.X:
            return index, col, nk - 1 - row
        case Axis.Y:
            return col, index, nk - 1 - row


def node_to_pixel(
    grid: NodeGrid, axis: Axis, i: int, j: int, k: int, level: int = 0
) -> tuple[int, int, int]:
    """The plane and pixel showing a node, the inverse of `pixel_to_node`.

    Parameters
    ----------
    grid : NodeGrid
        The level-0 grid.
    axis : Axis
        The plane's normal.
    i, j, k : int
        Level-L node index.
    level : int, optional
        Pyramid level.

    Returns
    -------
    tuple[int, int, int]
        ``(index, row, col)``.

    Raises
    ------
    IndexError
        If the node is outside the level-L grid.
    """
    axis = Axis(axis)
    ni, nj, nk = grid.level(level).shape
    _check_index(i, ni, "i")
    _check_index(j, nj, "j")
    _check_index(k, nk, "k")
    match axis:
        case Axis.Z:
            return k, i, j
        case Axis.X:
            return i, nk - 1 - k, j
        case Axis.Y:
            return j, nk - 1 - k, i


_HALF_SQRT2: Final = math.sqrt(0.5)

_PLANE_QUATERNION: Final = {
    Axis.Z: (0.0, 0.0, 0.0, 1.0),
    Axis.X: (_HALF_SQRT2, 0.0, 0.0, _HALF_SQRT2),
    Axis.Y: (0.5, 0.5, 0.5, 0.5),
}
"""Rotation (x, y, z, w) taking a plane's local axes to the world: identity;
90 degrees about +X; 120 degrees about (1, 1, 1)."""

_PLANE_AXES: Final = {
    Axis.Z: ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    Axis.X: ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    Axis.Y: ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
}
"""World directions of each plane's local x (columns), local y (rows) and
local z = x cross y."""


@dataclass(frozen=True)
class PlanePose:
    """Where a slice plane's image sits in the world frame.

    Pixel (row, col) is centred on ``origin_km + col cell_km lx + row cell_km
    ly``, with lx, ly the world directions of local x and y (the first two
    columns of `rotation`).
    """

    axis: Axis
    """The plane's normal, in SW4 axes."""
    index: int
    """The plane's node index along `axis`, at `level`."""
    level: int
    """Pyramid level."""
    width: int
    """Image columns: nj_L for `Axis.Z` and `Axis.X`, ni_L for `Axis.Y`."""
    height: int
    """Image rows: ni_L for `Axis.Z`, nk_L for sections."""
    cell_km: float
    """Pixel side, the level spacing ``h 2**L / 1000`` (km)."""
    origin_km: tuple[float, float, float]
    """World position of the node at pixel (row 0, col 0) (km): its centre,
    not the quad's corner (see `corner_km`)."""
    quaternion_xyzw: tuple[float, float, float, float]
    """Unit quaternion (x, y, z, w) rotating local axes to world: (0, 0, 0, 1)
    for a depth slice, (sqrt(1/2), 0, 0, sqrt(1/2)) for an east-west section
    and (1/2, 1/2, 1/2, 1/2) for a north-south section."""
    normal_km: tuple[float, float, float]
    """Unit world direction of local z = local x cross local y (a direction,
    dimensionless despite the name): +Z for a depth slice (pointing up, against
    increasing k), -Y for an east-west section (against increasing i) and +X
    for a north-south section (along increasing j)."""

    @property
    def rotation(self) -> NDArray[np.float64]:
        """The rotation matrix of `quaternion_xyzw`.

        Returns
        -------
        NDArray[np.float64]
            ``(3, 3)``; its columns are the world directions of local x, y, z.
        """
        lx, ly, lz = _PLANE_AXES[self.axis]
        return np.array([lx, ly, lz], dtype=np.float64).T

    @property
    def corner_km(self) -> tuple[float, float, float]:
        """World position of the image quad's corner at local (0, 0) (km).

        Returns
        -------
        tuple[float, float, float]
            ``origin_km - cell_km / 2 (lx + ly)``: half a cell before pixel
            (0, 0)'s centre along both local axes.
        """
        lx, ly, _ = _PLANE_AXES[self.axis]
        half = self.cell_km / 2
        x, y, z = (
            o - half * (a + b) for o, a, b in zip(self.origin_km, lx, ly, strict=True)
        )
        return x, y, z

    def pixel_world_km(self, row: ArrayLike, col: ArrayLike) -> NDArray[np.float64]:
        """World position of pixel centres.

        Parameters
        ----------
        row, col : ArrayLike
            Pixel rows and columns, broadcastable together.

        Returns
        -------
        NDArray[np.float64]
            ``(..., 3)`` world positions (km).
        """
        lx, ly, _ = _PLANE_AXES[self.axis]
        row, col = np.broadcast_arrays(_float64(row), _float64(col))
        return (
            np.asarray(self.origin_km)
            + (col * self.cell_km)[..., None] * np.asarray(lx)
            + (row * self.cell_km)[..., None] * np.asarray(ly)
        )


def plane_pose(grid: NodeGrid, axis: Axis, index: int, level: int = 0) -> PlanePose:
    """The pose of a slice plane.

    Parameters
    ----------
    grid : NodeGrid
        The level-0 grid.
    axis : Axis
        The plane's normal.
    index : int
        The plane's node index along `axis`, at `level`.
    level : int, optional
        Pyramid level.

    Returns
    -------
    PlanePose
        The plane's pose. Its origin is the node at pixel (0, 0): world
        ``(y0, x0, -z_k)``, ``(y0, x_i, -z_{nk-1})`` and
        ``(y_j, x0, -z_{nk-1})`` / 1000 for depth, east-west and north-south,
        with the level-L origin and spacing.

    Raises
    ------
    IndexError
        If `index` is out of range.
    """
    axis = Axis(axis)
    level_grid = grid.level(level)
    height, width = plane_shape(grid, axis, level)
    node = pixel_to_node(grid, axis, index, 0, 0, level)
    x, y, z = (float(v) for v in node_world_km(level_grid, *node))
    return PlanePose(
        axis=axis,
        index=index,
        level=level,
        width=width,
        height=height,
        cell_km=level_grid.h_m / M_PER_KM,
        origin_km=(x, y, z),
        quaternion_xyzw=_PLANE_QUATERNION[axis],
        normal_km=_PLANE_AXES[axis][2],
    )


def _round_clamp(u: float, extent: int) -> int:
    """``floor(u + 0.5)`` clamped to ``[0, extent - 1]``."""
    if not math.isfinite(u):
        raise ValueError(f"Cannot index a plane at a non-finite position ({u}).")
    return min(max(math.floor(u + 0.5), 0), extent - 1)


def _index_along(grid: NodeGrid, axis: Axis, coordinate_m: float, level: int) -> int:
    """The nearest level-L node index to an SW4 coordinate along `axis`."""
    level_grid = grid.level(level)
    n = _SW4_AXIS_INDEX[Axis(axis)]
    u = (coordinate_m - level_grid.origin_m[n]) / level_grid.h_m
    return _round_clamp(u, level_grid.shape[n])


def plane_index(grid: NodeGrid, axis: Axis, world_km: ArrayLike, level: int = 0) -> int:
    """The plane of normal `axis` nearest to a world position.

    Parameters
    ----------
    grid : NodeGrid
        The level-0 grid.
    axis : Axis
        The plane's normal.
    world_km : ArrayLike
        A world position (X, Y, Z) (km); only the coordinate along `axis` is
        used (Z for `Axis.Z`, Y for `Axis.X`, X for `Axis.Y`).
    level : int, optional
        Pyramid level.

    Returns
    -------
    int
        The level-L index ``floor(u + 0.5)`` clamped to ``[0, n_L - 1]``, with
        ``u = (c - c0_L) / h_L``: c is ``-1000 Z``, ``1000 Y`` or ``1000 X``.

    Raises
    ------
    ValueError
        If the coordinate is not finite.
    """
    xyz = world_km_to_sw4(np.asarray(world_km, dtype=np.float64)[:3])
    axis = Axis(axis)
    return _index_along(grid, axis, float(xyz[_SW4_AXIS_INDEX[axis]]), level)


def user_position_km(grid: NodeGrid, axis: Axis, index: int, level: int = 0) -> float:
    """The position users see for a plane.

    Parameters
    ----------
    grid : NodeGrid
        The level-0 grid.
    axis : Axis
        The plane's normal.
    index : int
        The plane's node index along `axis`, at `level`.
    level : int, optional
        Pyramid level.

    Returns
    -------
    float
        For `Axis.Z`, the depth ``(z0 + k h) / 1000`` (km, positive down): SW4
        z, which is the depth below the free surface for a flat top grid. For
        `Axis.X`, world Y ``(x0 + i h) / 1000`` (km, grid-north offset). For
        `Axis.Y`, world X ``(y0 + j h) / 1000`` (km, grid-east offset). Origin
        and spacing are the level's.

    Raises
    ------
    IndexError
        If `index` is out of range.
    """
    axis = Axis(axis)
    level_grid = grid.level(level)
    n = _SW4_AXIS_INDEX[axis]
    _check_index(index, level_grid.shape[n], f"{axis} index")
    return (level_grid.origin_m[n] + index * level_grid.h_m) / M_PER_KM


def index_from_user(
    grid: NodeGrid, kind: SliceKind, position_km: float, level: int = 0
) -> int:
    """The plane nearest to a user-facing position, the inverse of `user_position_km`.

    Parameters
    ----------
    grid : NodeGrid
        The level-0 grid.
    kind : SliceKind
        The slice kind.
    position_km : float
        Depth (km, positive down) for a depth slice, world Y (km) for an
        east-west section, world X (km) for a north-south section.
    level : int, optional
        Pyramid level.

    Returns
    -------
    int
        The level-L index, rounded half up and clamped as in `plane_index`.

    Raises
    ------
    ValueError
        If `position_km` is not finite.
    """
    return _index_along(grid, axis_of(kind), float(position_km) * M_PER_KM, level)
