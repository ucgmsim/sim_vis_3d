"""SW4's frames, the world frame, and the node grid.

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


class Axis(StrEnum):
    """A plane's normal, in SW4 axes.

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
