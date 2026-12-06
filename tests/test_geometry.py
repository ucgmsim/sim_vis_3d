"""Tests of `sim_vis_3d.geometry`: frames and transforms."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray
from pyproj import CRS, Transformer

from sim_vis_3d.geometry import SW4_TO_WORLD_AXES, NodeGrid, Sw4Georef, sw4_to_world_km

REAL_GRID = {
    "proj": "tmerc",
    "ellps": "GRS80",
    "lon_p": "173.0",
    "lat_p": "0.0",
    "scale": "0.9996",
    "x": "44000",
    "y": "44000",
    "z": "20000",
    "h": "200",
    "az": "359.76569985",
    "lon": "172.38546185",
    "lat": "-43.75865283",
}
"""The ``grid`` command of ``sw4_case/sw4_case.in``."""

AZIMUTHS = (0.0, 30.0, 359.76569985, 123.4, -45.0)
"""Azimuths tested: 30 is the fixtures', 359.77 the real case's."""

NZTM_WKT = CRS.from_epsg(2193).to_wkt()
"""NZTM as WKT, as the rupture fields file stores its CRS."""


def _georef(azimuth_deg: float) -> Sw4Georef:
    """Return the real case's georeference with another azimuth."""
    return Sw4Georef.from_grid_command(REAL_GRID | {"az": str(azimuth_deg)})


def _shake_movie_to_map(
    georef: Sw4Georef, x: NDArray, y: NDArray
) -> tuple[NDArray, NDArray]:
    """Map to SW4's projection as shake_movie's ``GridGeometry`` does (copied, not imported)."""
    crs = CRS.from_proj4(georef.projection)
    to_sw4 = Transformer.from_crs(
        CRS.from_proj4("+proj=latlong +datum=NAD83"), crs, always_xy=True
    )
    x0, y0 = to_sw4.transform(georef.lon, georef.lat)
    az = np.radians(georef.azimuth_deg)
    return x * np.sin(az) + y * np.cos(az) + x0, x * np.cos(az) - y * np.sin(az) + y0


def _shake_movie_to_nztm(
    georef: Sw4Georef, x: NDArray, y: NDArray
) -> tuple[NDArray, NDArray]:
    """Map to NZTM as shake_movie's ``GridGeometry.to_nztm`` does."""
    xmap, ymap = _shake_movie_to_map(georef, x, y)
    to_nztm = Transformer.from_crs(
        CRS.from_proj4(georef.projection), "EPSG:2193", always_xy=True
    )
    e, n = to_nztm.transform(xmap, ymap)
    return np.asarray(e), np.asarray(n)


def _random_xy(seed: int, n: int = 100) -> tuple[NDArray, NDArray]:
    """Return random SW4 (x, y) over and around the real case's 44 km domain."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-10e3, 54e3, n), rng.uniform(-10e3, 54e3, n)


# --------------------------------------------------------------------------
# Georeference
# --------------------------------------------------------------------------


def test_projection_string_matches_sw4() -> None:
    """The PROJ string is built as SW4 builds it, numbers in ``:g``."""
    georef = Sw4Georef.from_grid_command(REAL_GRID)
    assert (
        georef.projection
        == "+proj=tmerc +ellps=GRS80 +lon_0=173 +lat_0=0 +scale=0.9996"
    )
    assert georef.lon == pytest.approx(172.38546185)
    assert georef.lat == pytest.approx(-43.75865283)
    assert georef.azimuth_deg == pytest.approx(359.76569985)


def test_azimuth_defaults_to_zero() -> None:
    """A grid command without ``az`` has azimuth 0."""
    grid = {k: v for k, v in REAL_GRID.items() if k != "az"}
    assert Sw4Georef.from_grid_command(grid).azimuth_deg == 0.0


@pytest.mark.parametrize("missing", ["proj", "lon", "lat"])
def test_grid_without_placement_is_refused(missing: str) -> None:
    """A grid command missing its projection or origin cannot be placed."""
    grid = {k: v for k, v in REAL_GRID.items() if k != missing}
    with pytest.raises(ValueError, match="proj, lon and lat"):
        Sw4Georef.from_grid_command(grid)


@pytest.mark.parametrize("azimuth", AZIMUTHS)
def test_map_frame_agrees_with_shake_movie(azimuth: float) -> None:
    """The vendored relation matches shake_movie's GridGeometry to well under 1 mm."""
    georef = _georef(azimuth)
    x, y = _random_xy(seed=int(azimuth * 1000) % 2**32)
    e, n = georef.sw4_to_map(x, y)
    e_ref, n_ref = _shake_movie_to_map(georef, x, y)
    np.testing.assert_allclose(e, e_ref, rtol=0, atol=1e-6)
    np.testing.assert_allclose(n, n_ref, rtol=0, atol=1e-6)
    e, n = georef.sw4_to_crs(x, y, NZTM_WKT)
    e_ref, n_ref = _shake_movie_to_nztm(georef, x, y)
    np.testing.assert_allclose(e, e_ref, rtol=0, atol=1e-3)
    np.testing.assert_allclose(n, n_ref, rtol=0, atol=1e-3)


def test_grid_origin_is_the_grid_commands_lon_lat() -> None:
    """SW4's (0, 0) maps back to the grid command's (lon, lat) in NAD83."""
    georef = Sw4Georef.from_grid_command(REAL_GRID)
    lon, lat = georef.sw4_to_crs(0.0, 0.0, "EPSG:4269")
    assert float(lon) == pytest.approx(georef.lon, abs=1e-9)
    assert float(lat) == pytest.approx(georef.lat, abs=1e-9)
    x, y = georef.crs_to_sw4(georef.lon, georef.lat, "EPSG:4269")
    assert float(x) == pytest.approx(0.0, abs=1e-6)
    assert float(y) == pytest.approx(0.0, abs=1e-6)


def test_map_axes_follow_the_azimuth() -> None:
    """With azimuth 30, x points 30 degrees east of map north and y 120."""
    georef = _georef(30.0)
    e0, n0 = georef.map_origin_m
    e, n = georef.sw4_to_map([1000.0, 0.0], [0.0, 1000.0])
    np.testing.assert_allclose(e - e0, [500.0, 1000.0 * math.cos(math.radians(30))])
    np.testing.assert_allclose(n - n0, [1000.0 * math.cos(math.radians(30)), -500.0])


SW4_XY = st.lists(
    st.tuples(st.floats(-10e3, 54e3), st.floats(-10e3, 54e3)), min_size=1, max_size=20
)
"""SW4 (x, y) over and around the real case's 44 km domain."""


@given(st.floats(-360.0, 360.0), SW4_XY)
def test_map_and_crs_round_trips(
    azimuth: float, points: list[tuple[float, float]]
) -> None:
    """map_to_sw4 inverts sw4_to_map, and crs_to_sw4 sw4_to_crs through NZTM."""
    georef = _georef(azimuth)
    x, y = np.array(points).T
    x2, y2 = georef.map_to_sw4(*georef.sw4_to_map(x, y))
    np.testing.assert_allclose(x2, x, rtol=0, atol=1e-7)
    np.testing.assert_allclose(y2, y, rtol=0, atol=1e-7)
    x3, y3 = georef.crs_to_sw4(*georef.sw4_to_crs(x, y, NZTM_WKT), NZTM_WKT)
    np.testing.assert_allclose(x3, x, rtol=0, atol=1e-6)
    np.testing.assert_allclose(y3, y, rtol=0, atol=1e-6)


# --------------------------------------------------------------------------
# World frame
# --------------------------------------------------------------------------


def test_world_frame_formula_and_handedness() -> None:
    """X = y/1000, Y = x/1000, Z = -z/1000, by a determinant +1 matrix."""
    np.testing.assert_allclose(
        sw4_to_world_km([1000.0, 2000.0, 3000.0]), [2.0, 1.0, -3.0]
    )
    assert np.linalg.det(SW4_TO_WORLD_AXES) == pytest.approx(1.0)


def test_grid_validation() -> None:
    """Bad grids are refused; fields are normalised."""
    with pytest.raises(ValueError, match="spacing"):
        NodeGrid(0.0, (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="at least one node"):
        NodeGrid(1.0, (0, 0, 0), (1, 0, 1))
    with pytest.raises(ValueError, match="3-vector"):
        NodeGrid(1.0, (0, 0), (1, 1, 1))  # ty: ignore[invalid-argument-type]
    grid = NodeGrid(np.float32(200), np.array([1, 2, 3]), np.array([4, 5, 6]))  # ty: ignore[invalid-argument-type]
    assert grid == NodeGrid(200.0, (1.0, 2.0, 3.0), (4, 5, 6))
    assert isinstance(grid.shape[0], int)
