"""SW4's frames, the world frame, and the node grid.

- SW4 frame: x along the grid azimuth ``az`` (degrees clockwise from north),
  y along ``az + 90``, z down, metres from the domain's corner.
- Map frame: easting/northing (m) in SW4's PROJ string, with
  ``e = e0 + x sin(az) + y cos(az)``, ``n = n0 + x cos(az) - y sin(az)`` and
  (e0, n0) the grid command's (lon, lat) projected from `SW4_GEOGRAPHIC_CRS`.
  Vendored from ``shake_movie.sw4_images.GridGeometry`` (MIT licence), which
  follows SW4's ``GeographicProjection.C``.
- World frame: km, Z up, origin at SW4's (0, 0, 0):
  ``X = y / 1000, Y = x / 1000, Z = -z / 1000`` (grid east/north, not map).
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
"""The geographic CRS SW4 projects its grid origin's (lon, lat) from."""

GRID_PROJECTION_PARAMETERS: Final = {
    "proj": ("+proj=", False),
    "ellps": (" +ellps=", False),
    "datum": (" +datum=", False),
    "lon_p": (" +lon_0=", True),
    "lat_p": (" +lat_0=", True),
    "scale": (" +scale=", True),
}
"""``grid`` parameter -> (PROJ prefix, numeric), in SW4's order.

Numbers are written with ``:g``, the six significant digits C++ streams give.
"""

SW4_TO_WORLD_AXES: Final = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
)
"""World axes from SW4 axes: ``world = SW4_TO_WORLD_AXES @ sw4 / 1000`` (det +1)."""


@functools.lru_cache(maxsize=32)
def _transformer(source: str, target: str) -> Transformer:
    return Transformer.from_crs(
        CRS.from_user_input(source), CRS.from_user_input(target), always_xy=True
    )


def _float64(values: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class Sw4Georef:
    """Where SW4's grid sits on the Earth (vendored from shake_movie's GridGeometry)."""

    lon: float
    lat: float
    azimuth_deg: float
    """Bearing of SW4's x axis, degrees clockwise from map north."""
    projection: str
    """The PROJ string SW4 projects with."""

    @classmethod
    def from_grid_command(cls, grid: Mapping[str, str]) -> Self:
        """Build the georeference from SW4's ``grid`` command (azimuth 0 without ``az``).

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
        """Return SW4's (x, y) = (0, 0) in the map frame, (e0, n0) (m)."""
        e0, n0 = _transformer(SW4_GEOGRAPHIC_CRS, self.projection).transform(
            self.lon, self.lat
        )
        return float(e0), float(n0)

    def _sin_cos(self) -> tuple[float, float]:
        az = math.radians(self.azimuth_deg)
        return math.sin(az), math.cos(az)

    def sw4_to_map(
        self, x_m: ArrayLike, y_m: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map SW4 grid coordinates (m) to map easting and northing (m)."""
        x, y = _float64(x_m), _float64(y_m)
        e0, n0 = self.map_origin_m
        s, c = self._sin_cos()
        return e0 + x * s + y * c, n0 + x * c - y * s

    def map_to_sw4(
        self, e_m: ArrayLike, n_m: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map map easting and northing (m) to SW4 grid coordinates (m)."""
        e0, n0 = self.map_origin_m
        de, dn = _float64(e_m) - e0, _float64(n_m) - n0
        s, c = self._sin_cos()
        return de * s + dn * c, de * c - dn * s

    def crs_to_sw4(
        self, east_m: ArrayLike, north_m: ArrayLike, crs_wkt: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map coordinates in another CRS to SW4 grid coordinates (m).

        Parameters
        ----------
        east_m, north_m : ArrayLike
            Coordinates in traditional GIS order (easting or longitude first),
            in the CRS's own units.
        crs_wkt : str
            WKT or anything ``pyproj.CRS.from_user_input`` takes.
        """
        e, n = _transformer(crs_wkt, self.projection).transform(
            _float64(east_m), _float64(north_m)
        )
        return self.map_to_sw4(e, n)

    def sw4_to_crs(
        self, x_m: ArrayLike, y_m: ArrayLike, crs_wkt: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map SW4 grid coordinates to another CRS (GIS order), inverting `crs_to_sw4`."""
        e, n = self.sw4_to_map(x_m, y_m)
        east, north = _transformer(self.projection, crs_wkt).transform(e, n)
        return _float64(east), _float64(north)


def sw4_to_world_km(xyz_m: ArrayLike) -> NDArray[np.float64]:
    """Map ``(..., 3)`` SW4 positions (m, z down) to world positions ``(y, x, -z) / 1000``."""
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
    Y = "y"
    Z = "z"


@dataclass(frozen=True)
class NodeGrid:
    """A regular node grid in SW4's frame, in SW4's (i, j, k) order."""

    h_m: float
    """Node spacing (m), the same on all three axes."""
    origin_m: tuple[float, float, float]
    """SW4 (x0, y0, z0) of node (0, 0, 0) (m)."""
    shape: tuple[int, int, int]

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
