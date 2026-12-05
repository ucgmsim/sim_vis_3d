"""Tests of `sim_vis_3d.geometry`: frames, transforms and plane layout."""

import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray
from pyproj import CRS, Transformer

from sim_vis_3d.geometry import (
    SW4_TO_WORLD_AXES,
    Axis,
    NodeGrid,
    SliceKind,
    Sw4Georef,
    axis_of,
    index_from_user,
    kind_of,
    node_to_pixel,
    node_world_km,
    pixel_to_node,
    plane_index,
    plane_pose,
    plane_shape,
    sw4_to_world_km,
    user_position_km,
    world_km_to_sw4,
)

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
"""Azimuths the transforms are tested at: 30 degrees is the fixtures', 359.77
the real case's."""

GRID = NodeGrid(h_m=200.0, origin_m=(6000.0, 6000.0, 0.0), shape=(40, 36, 20))
"""The fixtures' grid (DESIGN.md §20): distinct extents on every axis."""

ODD_GRID = NodeGrid(h_m=150.0, origin_m=(-1234.5, 777.0, 300.0), shape=(13, 9, 7))
"""A grid with odd extents and an offset origin, so every level edge-replicates."""

LEVELS = range(4)
"""Pyramid levels tested."""

NZTM_WKT = CRS.from_epsg(2193).to_wkt()
"""NZTM as WKT, as the rupture fields file stores its CRS."""


def _georef(azimuth_deg: float) -> Sw4Georef:
    """The real case's georeference with another azimuth."""
    return Sw4Georef.from_grid_command(REAL_GRID | {"az": str(azimuth_deg)})


def _shake_movie_to_map(
    georef: Sw4Georef, x: NDArray, y: NDArray
) -> tuple[NDArray, NDArray]:
    """Independent oracle: ``shake_movie.sw4_images.GridGeometry.to_nztm`` up to the
    final NZTM step, copied from shake_movie rather than imported (it pulls in
    matplotlib, pyvista and parse)."""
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
    """Independent oracle: ``GridGeometry.to_nztm`` in full."""
    xmap, ymap = _shake_movie_to_map(georef, x, y)
    to_nztm = Transformer.from_crs(
        CRS.from_proj4(georef.projection), "EPSG:2193", always_xy=True
    )
    e, n = to_nztm.transform(xmap, ymap)
    return np.asarray(e), np.asarray(n)


def _random_xy(seed: int, n: int = 100) -> tuple[NDArray, NDArray]:
    """Random SW4 (x, y) over and around the real case's 44 km domain."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-10e3, 54e3, n), rng.uniform(-10e3, 54e3, n)


def _quaternion_matrix(q: tuple[float, float, float, float]) -> NDArray:
    """Rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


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
    """The vendored relation matches shake_movie's GridGeometry on 100 random
    points to well under 1 mm, in SW4's projection and in NZTM."""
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


@pytest.mark.parametrize("azimuth", AZIMUTHS)
def test_map_round_trip(azimuth: float) -> None:
    """map_to_sw4 inverts sw4_to_map."""
    georef = _georef(azimuth)
    x, y = _random_xy(seed=1)
    x2, y2 = georef.map_to_sw4(*georef.sw4_to_map(x, y))
    np.testing.assert_allclose(x2, x, rtol=0, atol=1e-7)
    np.testing.assert_allclose(y2, y, rtol=0, atol=1e-7)


@pytest.mark.parametrize("azimuth", AZIMUTHS)
def test_crs_round_trip(azimuth: float) -> None:
    """crs_to_sw4 inverts sw4_to_crs through NZTM."""
    georef = _georef(azimuth)
    x, y = _random_xy(seed=2)
    x2, y2 = georef.crs_to_sw4(*georef.sw4_to_crs(x, y, NZTM_WKT), NZTM_WKT)
    np.testing.assert_allclose(x2, x, rtol=0, atol=1e-6)
    np.testing.assert_allclose(y2, y, rtol=0, atol=1e-6)


# --------------------------------------------------------------------------
# Vector components
# --------------------------------------------------------------------------


@pytest.mark.parametrize("azimuth", AZIMUTHS)
def test_to_enu_matches_map_displacement(azimuth: float) -> None:
    """Rotating a vector equals mapping the displacement it describes, since
    the map relation is affine; up is minus SW4's z (down)."""
    georef = _georef(azimuth)
    rng = np.random.default_rng(3)
    v = rng.normal(size=(50, 3))
    x, y = _random_xy(seed=4, n=50)
    e1, n1 = georef.sw4_to_map(x + v[:, 0], y + v[:, 1])
    e0, n0 = georef.sw4_to_map(x, y)
    enu = georef.to_enu(v)
    np.testing.assert_allclose(enu[:, 0], e1 - e0, atol=1e-8)
    np.testing.assert_allclose(enu[:, 1], n1 - n0, atol=1e-8)
    np.testing.assert_array_equal(enu[:, 2], -v[:, 2])


def test_to_enu_at_30_degrees() -> None:
    """Unit SW4 components at azimuth 30, worked by hand."""
    enu = _georef(30.0).to_enu(np.eye(3))
    c = math.cos(math.radians(30))
    np.testing.assert_allclose(enu, [[0.5, c, 0.0], [c, -0.5, 0.0], [0.0, 0.0, -1.0]])


def test_to_enu_at_the_real_azimuth() -> None:
    """At 359.7657 degrees x points north and very slightly west, y east and
    very slightly north."""
    enu = _georef(359.76569985).to_enu(np.eye(3))
    a = math.radians(359.76569985 - 360.0)
    np.testing.assert_allclose(enu[0], [math.sin(a), math.cos(a), 0.0])
    np.testing.assert_allclose(enu[1], [math.cos(a), -math.sin(a), 0.0])
    assert enu[0, 0] < 0 < enu[1, 1]


@pytest.mark.parametrize("azimuth", AZIMUTHS)
def test_enu_round_trip_and_handedness(azimuth: float) -> None:
    """from_enu inverts to_enu, the rotation keeps lengths, and it is proper
    (determinant +1: both frames are right-handed)."""
    georef = _georef(azimuth)
    v = np.random.default_rng(5).normal(size=(4, 7, 3))
    np.testing.assert_allclose(georef.from_enu(georef.to_enu(v)), v, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(georef.to_enu(v), axis=-1), np.linalg.norm(v, axis=-1)
    )
    assert np.linalg.det(georef.to_enu(np.eye(3))) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# World frame
# --------------------------------------------------------------------------


def test_world_frame_formula_and_handedness() -> None:
    """X = y/1000, Y = x/1000, Z = -z/1000, by a determinant +1 matrix."""
    np.testing.assert_allclose(
        sw4_to_world_km([1000.0, 2000.0, 3000.0]), [2.0, 1.0, -3.0]
    )
    assert np.linalg.det(SW4_TO_WORLD_AXES) == pytest.approx(1.0)


def test_world_round_trip() -> None:
    """world_km_to_sw4 inverts sw4_to_world_km, for any leading shape."""
    xyz = np.random.default_rng(6).uniform(-5e4, 5e4, size=(3, 5, 3))
    np.testing.assert_allclose(world_km_to_sw4(sw4_to_world_km(xyz)), xyz, atol=1e-9)
    assert sw4_to_world_km(xyz).shape == xyz.shape


# --------------------------------------------------------------------------
# Node grid and pyramid levels
# --------------------------------------------------------------------------


@pytest.mark.parametrize("grid", [GRID, ODD_GRID])
@pytest.mark.parametrize("level", LEVELS)
def test_level_grid(grid: NodeGrid, level: int) -> None:
    """Level L has spacing h 2^L, shape ceil(n/2^L), origin shifted (2^L-1)h/2."""
    level_grid = grid.level(level)
    f = 2**level
    assert level_grid.h_m == grid.h_m * f
    assert level_grid.shape == tuple(math.ceil(n / f) for n in grid.shape)
    np.testing.assert_allclose(
        level_grid.origin_m, np.asarray(grid.origin_m) + (f - 1) * grid.h_m / 2
    )


@pytest.mark.parametrize("grid", [GRID, ODD_GRID])
@pytest.mark.parametrize(("a", "b"), [(0, 0), (0, 2), (1, 1), (1, 2), (2, 1)])
def test_levels_compose(grid: NodeGrid, a: int, b: int) -> None:
    """Coarsening a level again gives the combined level."""
    composed = grid.level(a).level(b)
    direct = grid.level(a + b)
    assert composed.shape == direct.shape
    assert composed.h_m == pytest.approx(direct.h_m)
    np.testing.assert_allclose(composed.origin_m, direct.origin_m)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_level_node_is_the_centre_of_its_block(level: int) -> None:
    """A level-L node sits at the mean position of the 2^L-cubed level-0 nodes it
    averages, for every block that needs no edge replication."""
    f = 2**level
    level_grid = GRID.level(level)
    for i, j, k in itertools.product(*(range(n // f) for n in level_grid.shape)):
        block = np.stack(
            np.meshgrid(*(np.arange(f) + f * q for q in (i, j, k)), indexing="ij"), -1
        ).reshape(-1, 3)
        expected = node_world_km(GRID, block[:, 0], block[:, 1], block[:, 2]).mean(0)
        np.testing.assert_allclose(node_world_km(level_grid, i, j, k), expected)


def test_node_world_km() -> None:
    """Node (i, j, k) is at ((y0 + j h), (x0 + i h), -(z0 + k h)) / 1000, and
    indices broadcast."""
    np.testing.assert_allclose(node_world_km(GRID, 0, 0, 0), [6.0, 6.0, 0.0])
    np.testing.assert_allclose(node_world_km(GRID, 1, 2, 3), [6.4, 6.2, -0.6])
    assert node_world_km(GRID, np.arange(4)[:, None], np.arange(5), 0).shape == (
        4,
        5,
        3,
    )


def test_grid_validation() -> None:
    """Bad grids and negative levels are refused; fields are normalised."""
    with pytest.raises(ValueError, match="spacing"):
        NodeGrid(0.0, (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="at least one node"):
        NodeGrid(1.0, (0, 0, 0), (1, 0, 1))
    with pytest.raises(ValueError, match="3-vector"):
        NodeGrid(1.0, (0, 0), (1, 1, 1))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="level"):
        GRID.level(-1)
    grid = NodeGrid(np.float32(200), np.array([1, 2, 3]), np.array([4, 5, 6]))  # ty: ignore[invalid-argument-type]
    assert grid == NodeGrid(200.0, (1.0, 2.0, 3.0), (4, 5, 6))
    assert isinstance(grid.shape[0], int)


# --------------------------------------------------------------------------
# Slice kinds and plane images
# --------------------------------------------------------------------------


def test_axis_and_kind() -> None:
    """Depth slices are normal to z, east-west sections to x, north-south to y."""
    assert axis_of(SliceKind.DEPTH) is Axis.Z
    assert axis_of(SliceKind.EW) is Axis.X
    assert axis_of(SliceKind.NS) is Axis.Y
    for kind in SliceKind:
        assert kind_of(axis_of(kind)) is kind


@pytest.mark.parametrize("level", LEVELS)
def test_plane_shape(level: int) -> None:
    """Depth images are (ni, nj); east-west (nk, nj); north-south (nk, ni)."""
    ni, nj, nk = GRID.level(level).shape
    assert plane_shape(GRID, Axis.Z, level) == (ni, nj)
    assert plane_shape(GRID, Axis.X, level) == (nk, nj)
    assert plane_shape(GRID, Axis.Y, level) == (nk, ni)


def test_pixel_to_node_by_hand() -> None:
    """The §3 table, at level 0 (nk = 20)."""
    assert pixel_to_node(GRID, Axis.Z, 7, 3, 5) == (3, 5, 7)
    assert pixel_to_node(GRID, Axis.X, 7, 3, 5) == (7, 5, 16)
    assert pixel_to_node(GRID, Axis.Y, 7, 3, 5) == (5, 7, 16)
    assert pixel_to_node(GRID, Axis.X, 7, 0, 0) == (7, 0, 19)


@pytest.mark.parametrize("grid", [GRID, ODD_GRID])
@pytest.mark.parametrize("axis", list(Axis))
@pytest.mark.parametrize("level", LEVELS)
def test_pixel_to_node_and_node_to_pixel_are_inverse(
    grid: NodeGrid, axis: Axis, level: int
) -> None:
    """Every level-L node is shown by exactly one (plane, pixel), and back."""
    shape = grid.level(level).shape
    seen = set()
    for i, j, k in itertools.product(*(range(n) for n in shape)):
        index, row, col = node_to_pixel(grid, axis, i, j, k, level)
        assert pixel_to_node(grid, axis, index, row, col, level) == (i, j, k)
        seen.add((index, row, col))
    assert len(seen) == math.prod(shape)


@pytest.mark.parametrize("axis", list(Axis))
def test_out_of_range_pixels_and_nodes(axis: Axis) -> None:
    """Indices outside the level's grid or image raise IndexError."""
    height, width = plane_shape(GRID, axis, 1)
    with pytest.raises(IndexError):
        pixel_to_node(GRID, axis, 0, height, 0, 1)
    with pytest.raises(IndexError):
        pixel_to_node(GRID, axis, 0, 0, width, 1)
    with pytest.raises(IndexError):
        pixel_to_node(GRID, axis, -1, 0, 0, 1)
    with pytest.raises(IndexError):
        node_to_pixel(GRID, axis, *GRID.level(1).shape, level=1)
    with pytest.raises(IndexError):
        plane_pose(GRID, axis, 10_000)


# --------------------------------------------------------------------------
# Plane poses
# --------------------------------------------------------------------------


@pytest.mark.parametrize("grid", [GRID, ODD_GRID])
@pytest.mark.parametrize("axis", list(Axis))
@pytest.mark.parametrize("level", LEVELS)
def test_plane_pose_places_every_pixel_on_its_node(
    grid: NodeGrid, axis: Axis, level: int
) -> None:
    """For every plane of every level, each pixel centre of the pose is at the
    world position of the node pixel_to_node names."""
    level_grid = grid.level(level)
    height, width = plane_shape(grid, axis, level)
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    for index in range(level_grid.shape[{Axis.X: 0, Axis.Y: 1, Axis.Z: 2}[axis]]):
        pose = plane_pose(grid, axis, index, level)
        assert (pose.height, pose.width) == (height, width)
        assert pose.cell_km == pytest.approx(level_grid.h_m / 1000)
        nodes = np.array(
            [
                pixel_to_node(grid, axis, index, int(r), int(c), level)
                for r, c in zip(rows.ravel(), cols.ravel(), strict=True)
            ]
        )
        expected = node_world_km(level_grid, nodes[:, 0], nodes[:, 1], nodes[:, 2])
        np.testing.assert_allclose(
            pose.pixel_world_km(rows, cols).reshape(-1, 3), expected, atol=1e-12
        )
        np.testing.assert_allclose(pose.origin_km, expected[0], atol=1e-12)


@pytest.mark.parametrize("axis", list(Axis))
def test_plane_pose_rotation_is_proper_and_matches_its_quaternion(axis: Axis) -> None:
    """The quaternion's matrix equals the pose's rotation, which is proper,
    and the normal is local x cross local y."""
    pose = plane_pose(GRID, axis, 2)
    rotation = pose.rotation
    np.testing.assert_allclose(
        _quaternion_matrix(pose.quaternion_xyzw), rotation, atol=1e-15
    )
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-15)
    np.testing.assert_array_equal(
        np.cross(rotation[:, 0], rotation[:, 1]), pose.normal_km
    )
    assert np.linalg.norm(pose.quaternion_xyzw) == pytest.approx(1.0)


def test_plane_pose_table() -> None:
    """The §3 table: local axes, quaternions and origins, by hand."""
    depth = plane_pose(GRID, Axis.Z, 5)
    assert depth.quaternion_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert depth.normal_km == (0.0, 0.0, 1.0)
    np.testing.assert_allclose(depth.origin_km, [6.0, 6.0, -1.0])
    ew = plane_pose(GRID, Axis.X, 5)
    assert ew.quaternion_xyzw == pytest.approx(
        (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
    )
    assert ew.normal_km == (0.0, -1.0, 0.0)
    np.testing.assert_allclose(ew.origin_km, [6.0, 7.0, -3.8])
    ns = plane_pose(GRID, Axis.Y, 5, level=1)
    assert ns.quaternion_xyzw == (0.5, 0.5, 0.5, 0.5)
    assert ns.normal_km == (1.0, 0.0, 0.0)
    # Level 1: spacing 400 m, origin (6100, 6100, 100) m, nk_1 = 10.
    np.testing.assert_allclose(ns.origin_km, [8.1, 6.1, -3.7])


@pytest.mark.parametrize("axis", list(Axis))
@pytest.mark.parametrize("level", LEVELS)
def test_corner_is_half_a_cell_before_the_origin(axis: Axis, level: int) -> None:
    """The quad's corner is half a cell back along both local axes, so cell
    (0, 0) is centred on its node."""
    pose = plane_pose(GRID, axis, 1, level)
    half = pose.cell_km / 2
    centre = np.asarray(pose.corner_km) + half * (
        pose.rotation[:, 0] + pose.rotation[:, 1]
    )
    np.testing.assert_allclose(centre, pose.origin_km, atol=1e-12)
    far = pose.pixel_world_km(pose.height - 1, pose.width - 1)
    opposite = far + half * (pose.rotation[:, 0] + pose.rotation[:, 1])
    extent = opposite - np.asarray(pose.corner_km)
    np.testing.assert_allclose(
        extent @ pose.rotation[:, :2],
        [pose.width * pose.cell_km, pose.height * pose.cell_km],
        atol=1e-12,
    )


# --------------------------------------------------------------------------
# Indices from positions
# --------------------------------------------------------------------------


@pytest.mark.parametrize("grid", [GRID, ODD_GRID])
@pytest.mark.parametrize("axis", list(Axis))
@pytest.mark.parametrize("level", LEVELS)
def test_plane_index_inverts_the_pose(grid: NodeGrid, axis: Axis, level: int) -> None:
    """Any point of a plane, moved less than half a cell along its normal,
    indexes that plane."""
    rng = np.random.default_rng(level)
    n = grid.level(level).shape[{Axis.X: 0, Axis.Y: 1, Axis.Z: 2}[axis]]
    for index in range(n):
        pose = plane_pose(grid, axis, index, level)
        row = rng.integers(pose.height)
        col = rng.integers(pose.width)
        for shift in (-0.49, 0.0, 0.49):
            point = pose.pixel_world_km(row, col) + shift * pose.cell_km * np.asarray(
                pose.normal_km
            )
            assert plane_index(grid, axis, point, level) == index


@pytest.mark.parametrize("axis", list(Axis))
def test_plane_index_clamps(axis: Axis) -> None:
    """Positions beyond the grid give the first or last plane."""
    last = GRID.shape[{Axis.X: 0, Axis.Y: 1, Axis.Z: 2}[axis]] - 1
    far = np.array([1e6, 1e6, -1e6])
    assert plane_index(GRID, axis, far, 0) == last
    assert plane_index(GRID, axis, -far, 0) == 0


def test_plane_index_rounds_half_up() -> None:
    """Ties round up (floor(u + 0.5)), not to even."""
    for u, expected in [(0.5, 1), (1.5, 2), (2.5, 3), (-0.5, 0), (2.4999, 2)]:
        depth_km = (GRID.origin_m[2] + u * GRID.h_m) / 1000
        assert plane_index(GRID, Axis.Z, (0.0, 0.0, -depth_km)) == expected
        assert index_from_user(GRID, SliceKind.DEPTH, depth_km) == expected


def test_plane_index_refuses_non_finite() -> None:
    """A NaN position has no plane."""
    with pytest.raises(ValueError, match="non-finite"):
        plane_index(GRID, Axis.Z, (0.0, 0.0, math.nan))


@pytest.mark.parametrize("grid", [GRID, ODD_GRID])
@pytest.mark.parametrize("axis", list(Axis))
@pytest.mark.parametrize("level", LEVELS)
def test_user_positions(grid: NodeGrid, axis: Axis, level: int) -> None:
    """index_from_user inverts user_position_km, which is depth for depth
    slices, world Y for east-west and world X for north-south sections."""
    kind = kind_of(axis)
    n = grid.level(level).shape[{Axis.X: 0, Axis.Y: 1, Axis.Z: 2}[axis]]
    for index in range(n):
        position = user_position_km(grid, axis, index, level)
        assert index_from_user(grid, kind, position, level) == index
        origin = np.asarray(plane_pose(grid, axis, index, level).origin_km)
        world = {Axis.Z: -origin[2], Axis.X: origin[1], Axis.Y: origin[0]}[axis]
        assert position == pytest.approx(world)


def test_user_position_by_hand() -> None:
    """Depth is positive down; sections give grid-north and grid-east offsets."""
    assert user_position_km(GRID, Axis.Z, 5) == pytest.approx(1.0)
    assert user_position_km(GRID, Axis.X, 5) == pytest.approx(7.0)
    assert user_position_km(GRID, Axis.Y, 5, level=1) == pytest.approx(8.1)
    with pytest.raises(IndexError):
        user_position_km(GRID, Axis.Z, GRID.shape[2])
