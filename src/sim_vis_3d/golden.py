"""Golden test vectors from the Python reference, for the Rust port (DESIGN.md §18.1).

``uv run python -m sim_vis_3d.golden --out testdata/golden`` writes three JSON
files, deterministically (seeded, no timestamps), and CI checks that the
checked-in files equal a fresh run byte for byte:

- ``geometry.json``: `sim_vis_3d.geometry` on three grids at levels 0-3 (node
  positions, plane poses, pixel and node indices, plane indices including
  exact half-way points and out-of-range values, user positions), component
  rotations, and the map and CRS transforms;
- ``colour.json``: `sim_vis_3d.colour`'s normalisers for every display kind
  and scale on 500 values each, the LUT index rule, masking, display scalars
  at two azimuths, and the Vs and slip normalisers;
- ``luts.json``: the four colour tables;
- ``companding.json``: the store's 8-bit log companding
  (`sim_vis_3d.store.format.compand` and `~sim_vis_3d.store.format.expand`)
  for three parameter sets: codes of special and spread values, values near
  every rounding boundary, and the decoded value of every code.

Each file starts with a ``description`` of every field and a ``conventions``
block, so a test author in another language needs only the JSON.

**Float encoding.** Finite floats are JSON numbers written by Python's
``repr``: the shortest decimal that reads back as the same IEEE-754 binary64
value, so a correctly rounded parser recovers every bit (``-0.0`` keeps its
sign). JSON has no literal for NaN or infinities, so they are the strings
``"NaN"``, ``"Infinity"`` and ``"-Infinity"``, and the files are written with
``allow_nan=False``. Where exact bits matter, a sibling ``*_bits`` field holds
the bit pattern as ``"0x"`` and 16 (binary64) or 8 (binary32) lower-case hex
digits; it is authoritative. A float32 result's decimal is its value widened
to binary64.

**Self-checks.** `Sw4Georef.to_enu` evaluates the documented formula
elementwise without fused multiply-adds (``v_e = v_x sin(az) + v_y cos(az)``
and so on, left to right), and the generator checks its result against that
formula bit for bit. Normaliser intermediates ``s64`` are recomputed with the C library's ``log10`` and
``asinh`` (Python's `math`) and checked bit for bit against `Normaliser`'s
float32 output, so a NumPy build with non-libm SIMD kernels fails loudly
rather than writing machine-specific vectors.
"""

import argparse
import itertools
import json
import math
import struct
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike
from pyproj import CRS

from sim_vis_3d import colour, geometry
from sim_vis_3d.geometry import Axis, NodeGrid, SliceKind, Sw4Georef
from sim_vis_3d.store import format as store_format

GOLDEN_VERSION: Final = 1
"""Version of the golden files' structure."""

SEED: Final = 20261205
"""Seed of every random choice; each section draws from its own stream."""

FILES: Final = ("geometry.json", "colour.json", "luts.json", "companding.json")
"""The files `generate` produces, in order."""

DEFAULT_OUT: Final = Path("testdata") / "golden"
"""Where the files are checked in, relative to the repository root."""

LEVELS: Final = (0, 1, 2, 3)
"""Pyramid levels of the geometry vectors."""

GRIDS: Final[Mapping[str, NodeGrid]] = {
    "test_case": NodeGrid(
        h_m=200.0, origin_m=(6000.0, 6000.0, 0.0), shape=(161, 161, 71)
    ),
    "analytic": NodeGrid(h_m=200.0, origin_m=(6000.0, 6000.0, 0.0), shape=(40, 36, 20)),
    "production_odd": NodeGrid(
        h_m=100.0, origin_m=(1250.0, -730.0, 50.0), shape=(2001, 1999, 101)
    ),
}
"""The three grids: the SW4 test case's ``.ssi`` window, the analytic fixture
(``tests/analytic.py``), and a production-like grid with odd extents and an
origin offset on all three axes."""

REAL_GRID_COMMAND: Final[Mapping[str, str]] = {
    "proj": "tmerc",
    "ellps": "GRS80",
    "lon_p": "173.0",
    "lat_p": "0.0",
    "scale": "0.9996",
    "az": "359.76569985",
    "lon": "172.38546185",
    "lat": "-43.75865283",
}
"""The ``grid`` command of ``sw4_case/sw4_case.in`` (georeference only)."""

AZIMUTHS: Final = (359.76569985, 30.0)
"""Azimuths of the colour and CRS vectors: the real case's and a 30 degree
one (the fixtures'), where sin and cos are both far from 0 and 1."""

ENU_AZIMUTHS: Final = (0.0, 30.0, 359.76569985)
"""Azimuths of the component-rotation vectors."""

CRS_INPUT: Final = "EPSG:2193"
"""The CRS of the CRS-transform vectors: NZTM, as rupture fields files use."""

DISPLAY_ATTRS: Final[Mapping[str, float]] = {
    "hmag_vmax": 0.0731,
    "mag_vmax": 0.0912,
    "up_vmax": 0.0417,
    "east_vmax": 0.0583,
    "north_vmax": 0.0649,
    "peak_hmag_vmax": 0.168,
    "surface_hmag_vmax": 0.121,
    "surface_mag_vmax": 0.137,
    "surface_up_vmax": 0.0533,
    "surface_east_vmax": 0.0897,
    "surface_north_vmax": 0.0991,
    "surface_peak_hmag_vmax": 0.204,
}
"""A store's ``/display`` attributes, invented for the vectors (m/s)."""

VS_RANGES: Final = ((500.0, 3500.0), (612.3, 3456.7))
"""(p1, p99) of the Vs normaliser vectors (m/s)."""

SLIP_MAX_M: Final = 2.345
"""``slip_max_m`` of the slip normaliser vectors (m)."""

NORMALISER_VALUES: Final = 500
"""Values per normaliser case."""

# The geometry axis order: (SW4 index of the axis, world component holding
# it, sign from world to SW4).
_AXIS_COORDINATE: Final = {
    Axis.X: (0, 1, 1.0),
    Axis.Y: (1, 0, 1.0),
    Axis.Z: (2, 2, -1.0),
}


# ==========================================================================
# Encoding
# ==========================================================================


def encode_float(value: float) -> float | str:
    """A float as the golden files store it.

    Parameters
    ----------
    value : float
        Any float (NumPy scalars included).

    Returns
    -------
    float or str
        The binary64 value itself if finite (written with ``repr``), else
        ``"NaN"``, ``"Infinity"`` or ``"-Infinity"``.
    """
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def f64_bits(value: float) -> str:
    """The binary64 bit pattern of a float.

    Parameters
    ----------
    value : float
        The value.

    Returns
    -------
    str
        ``"0x"`` and 16 lower-case hex digits; every NaN is written as the
        canonical quiet NaN ``0x7ff8000000000000``.
    """
    value = float(value)
    if math.isnan(value):
        return "0x7ff8000000000000"
    return f"0x{struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"


def f32_bits(value: ArrayLike) -> str:
    """The binary32 bit pattern of a float32 value.

    Parameters
    ----------
    value : ArrayLike
        A scalar exactly representable in binary32 (or NaN).

    Returns
    -------
    str
        ``"0x"`` and 8 lower-case hex digits; every NaN is written as the
        canonical quiet NaN ``0x7fc00000``.
    """
    single = np.asarray(value, dtype=np.float32).reshape(())
    if np.isnan(single):
        return "0x7fc00000"
    return f"0x{int(single.view(np.uint32)):08x}"


def _floats(values: Sequence[float] | np.ndarray) -> list[float | str]:
    """Several floats, encoded."""
    return [encode_float(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def _depth(value: object) -> int:
    """Nesting depth of a JSON value: 0 for a scalar."""
    if isinstance(value, Mapping):
        return 1 + max((_depth(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((_depth(v) for v in value), default=0)
    return 0


def _inline(value: object) -> bool:
    """Whether a value is written on one line: flat lists, small objects."""
    depth = _depth(value)
    if isinstance(value, Mapping):
        prose = any(isinstance(v, str) and len(v) > 80 for v in value.values())
        return depth <= 2 and not prose
    if isinstance(value, list):
        return depth <= 1 or (len(value) <= 4 and depth <= 2)
    return True


def _dump(value: object, indent: int = 0) -> Iterator[str]:
    """Yield the text of a JSON value, nested values indented by two spaces."""
    if _inline(value):
        yield json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)
        return
    pad = "  " * (indent + 1)
    if isinstance(value, Mapping):
        items = sorted(value.items())
        yield "{\n"
        for n, (key, item) in enumerate(items):
            yield f"{pad}{json.dumps(key)}: "
            yield from _dump(item, indent + 1)
            yield ",\n" if n < len(items) - 1 else "\n"
        yield "  " * indent + "}"
    else:
        assert isinstance(value, list)
        yield "[\n"
        for n, item in enumerate(value):
            yield pad
            yield from _dump(item, indent + 1)
            yield ",\n" if n < len(value) - 1 else "\n"
        yield "  " * indent + "]"


def render(content: Mapping[str, Any]) -> str:
    """The canonical text of a golden file.

    Parameters
    ----------
    content : Mapping[str, Any]
        The file's JSON value: dicts, lists, str, int, finite float, bool,
        None.

    Returns
    -------
    str
        JSON with sorted keys, two-space indentation, flat arrays and small
        objects on one line, and a trailing newline.

    Raises
    ------
    ValueError
        If `content` holds a non-finite float.
    """
    return "".join(_dump(content)) + "\n"


CONVENTIONS: Final = {
    "floats": "Finite floats are JSON numbers written by Python repr: the "
    "shortest decimal that parses back to the same IEEE-754 binary64 value, so "
    "a correctly rounded parser recovers every bit (Rust: str::parse::<f64>, or "
    "serde_json with its float_roundtrip feature; serde_json's default parser "
    "may be off by one ulp). -0.0 is written as -0.0 and keeps its sign.",
    "non_finite": "NaN and infinities are the strings 'NaN', 'Infinity' and "
    "'-Infinity' wherever a float may appear.",
    "bits": "A *_bits field is the bit pattern as '0x' + 16 hex digits "
    "(binary64) or 8 (binary32), lower case; it is authoritative. Every NaN is "
    "written as the canonical quiet NaN (0x7ff8000000000000, 0x7fc00000): "
    "compare NaNs with is_nan, not by bits.",
    "f32": "A float32 result's decimal is its value widened to binary64.",
    "zeros": "Signed zeros are kept (-0.0 inputs, and -0.0 outputs where "
    "the reference gives them, e.g. a linear scale of -0.0). Compare results "
    "with == (which equates the two zeros) unless a test is about the sign; "
    "Rust's f64::max/min may return either zero.",
    "integers": "Indices are JSON integers.",
    "errors": "A case whose call raises has 'error': 'ValueError' or "
    "'IndexError' (Python's exception class) and null results.",
}
"""The encoding rules every golden file states."""


# ==========================================================================
# geometry.json
# ==========================================================================


def _rng(*stream: int) -> np.random.Generator:
    """A random stream of its own for one section."""
    return np.random.default_rng((SEED, *stream))


def _grid_dict(grid: NodeGrid) -> dict[str, Any]:
    """A grid's fields."""
    return {
        "h_m": encode_float(grid.h_m),
        "origin_m": _floats(grid.origin_m),
        "shape": list(grid.shape),
    }


def _nodes(grid: NodeGrid, level_grid: NodeGrid, rng: np.random.Generator) -> list:
    """`node_world_km` at the 8 corners and 42 random nodes of a level."""
    shape = level_grid.shape
    corners = list(itertools.product(*((0, n - 1) for n in shape)))
    randoms = [tuple(int(rng.integers(0, n)) for n in shape) for _ in range(42)]
    cases = []
    for ijk in corners + randoms:
        world = geometry.node_world_km(level_grid, *ijk)
        cases.append({"ijk": list(ijk), "world_km": _floats(world)})
    return cases


def _poses(grid: NodeGrid, level: int) -> list:
    """`plane_pose` for every axis at the first, middle and last index."""
    shape = grid.level(level).shape
    cases = []
    for axis in Axis:
        n = shape[_AXIS_COORDINATE[axis][0]]
        for index in sorted({0, n // 2, n - 1}):
            pose = geometry.plane_pose(grid, axis, index, level)
            far = pose.pixel_world_km(pose.height - 1, pose.width - 1)
            cases.append(
                {
                    "axis": axis.value,
                    "index": index,
                    "width": pose.width,
                    "height": pose.height,
                    "cell_km": encode_float(pose.cell_km),
                    "origin_km": _floats(pose.origin_km),
                    "corner_km": _floats(pose.corner_km),
                    "quaternion_xyzw": _floats(pose.quaternion_xyzw),
                    "normal_km": _floats(pose.normal_km),
                    "rotation": [_floats(row) for row in pose.rotation],
                    "far_pixel_world_km": _floats(far),
                }
            )
    return cases


def _pixels(grid: NodeGrid, level: int, rng: np.random.Generator) -> list:
    """`pixel_to_node` (and its inverse) at 20 pixels per axis."""
    shape = grid.level(level).shape
    cases = []
    for axis in Axis:
        n = shape[_AXIS_COORDINATE[axis][0]]
        height, width = geometry.plane_shape(grid, axis, level)
        picks = [(0, 0, 0), (n - 1, height - 1, width - 1), (0, height - 1, 0)]
        picks += [(0, 0, width - 1)]
        while len(picks) < 20:
            picks.append(
                (
                    int(rng.integers(0, n)),
                    int(rng.integers(0, height)),
                    int(rng.integers(0, width)),
                )
            )
        for index, row, col in picks:
            node = geometry.pixel_to_node(grid, axis, index, row, col, level)
            back = geometry.node_to_pixel(grid, axis, *node, level=level)
            assert back == (index, row, col)
            cases.append(
                {
                    "axis": axis.value,
                    "index": index,
                    "row": row,
                    "col": col,
                    "node": list(node),
                }
            )
    return cases


def _pixel_errors(grid: NodeGrid, level: int) -> list:
    """`pixel_to_node` and `node_to_pixel` just outside the ranges."""
    ni, nj, nk = grid.level(level).shape
    cases = []
    for axis in Axis:
        n = (ni, nj, nk)[_AXIS_COORDINATE[axis][0]]
        height, width = geometry.plane_shape(grid, axis, level)
        for index, row, col in ((n, 0, 0), (0, height, 0), (0, 0, width), (-1, 0, 0)):
            try:
                geometry.pixel_to_node(grid, axis, index, row, col, level)
            except IndexError:
                pass
            else:  # pragma: no cover (a generator self-check)
                raise AssertionError("pixel_to_node accepted an out-of-range pixel")
            cases.append(
                {
                    "function": "pixel_to_node",
                    "axis": axis.value,
                    "args": [index, row, col],
                    "error": "IndexError",
                }
            )
        for ijk in ((ni, 0, 0), (0, nj, 0), (0, 0, nk), (0, 0, -1)):
            try:
                geometry.node_to_pixel(grid, axis, *ijk, level=level)
            except IndexError:
                pass
            else:  # pragma: no cover (a generator self-check)
                raise AssertionError("node_to_pixel accepted an out-of-range node")
            cases.append(
                {
                    "function": "node_to_pixel",
                    "axis": axis.value,
                    "args": list(ijk),
                    "error": "IndexError",
                }
            )
    return cases


def _step(value: float, ulps: int) -> float:
    """`value` moved by `ulps` units in the last place (negative: down)."""
    direction = math.inf if ulps > 0 else -math.inf
    for _ in range(abs(ulps)):
        value = math.nextafter(value, direction)
    return value


def _exact_input(
    target: float, to_coordinate: Callable[[float], float], sign: float
) -> float | None:
    """An input whose coordinate is exactly `target`, searching a few ulps."""
    start = sign * target / geometry.M_PER_KM
    for ulps in (0, 1, -1, 2, -2, 3, -3, 4, -4):
        candidate = _step(start, ulps)
        if to_coordinate(candidate) == target:
            return candidate
    return None  # pragma: no cover (every target the grids give is reachable)


def _nudged(
    value: float, to_coordinate: Callable[[float], float], up: bool, sign: float
) -> float:
    """The nearest input whose coordinate is strictly above (or below) `value`'s."""
    base = to_coordinate(value)
    step = 1 if up == (sign > 0) else -1
    ulps = step
    while True:
        candidate = _step(value, ulps)
        coordinate = to_coordinate(candidate)
        if (coordinate > base) if up else (coordinate < base):
            return candidate
        ulps += step  # pragma: no cover (one ulp always suffices here)


def _position_cases(
    level_grid: NodeGrid,
    axis: Axis,
    to_coordinate: Callable[[float], float],
    sign: float,
    randoms: int,
    rng: np.random.Generator,
) -> Iterator[tuple[str, float]]:
    """(case, input) pairs along one axis: half-way, nodes, out of range, random.

    `to_coordinate` maps the input (a world or user position, km) to the SW4
    coordinate (m) the index function uses; `sign` is +1 if they increase
    together, -1 if not (world Z against SW4 z).
    """
    n_axis, _, _ = _AXIS_COORDINATE[axis]
    c0, h = level_grid.origin_m[n_axis], level_grid.h_m
    n = level_grid.shape[n_axis]
    for m in sorted({0, n // 2, max(n - 2, 0)}):
        exact = _exact_input(c0 + (m + 0.5) * h, to_coordinate, sign)
        if exact is None:  # pragma: no cover
            continue
        yield "halfway", exact
        yield "halfway_below", _nudged(exact, to_coordinate, False, sign)
        yield "halfway_above", _nudged(exact, to_coordinate, True, sign)
    for m in sorted({0, n // 2, n - 1}):
        node = _exact_input(c0 + m * h, to_coordinate, sign)
        if node is not None:
            yield "node", node
    for u in (-0.5, -0.5000001, -3.0, n - 0.5, n + 2.0, 1e6):
        yield "out_of_range", sign * (c0 + u * h) / geometry.M_PER_KM
    yield "out_of_range", 1e300
    yield "out_of_range", -1e300
    for _ in range(randoms):
        u = rng.uniform(-2.0, n + 1.0)
        yield "random", sign * (c0 + u * h) / geometry.M_PER_KM
    yield "overflow", 1e306
    yield "non_finite", math.nan
    yield "non_finite", math.inf
    yield "non_finite", -math.inf


def _plane_index(grid: NodeGrid, level: int, rng: np.random.Generator) -> list:
    """`plane_index` at 200 world positions over the three axes."""
    level_grid = grid.level(level)
    cases = []
    other = [float(a) for a in rng.uniform(-5.0, 50.0, 3)]
    for axis in Axis:
        n_axis, n_world, sign = _AXIS_COORDINATE[axis]

        def world_of(p: float, n_world: int = n_world) -> list[float]:
            """The world position with `p` on the axis' world component."""
            world = list(other)
            world[n_world] = p
            return world

        def coordinate(p: float, n_axis: int = n_axis, n_world: int = n_world) -> float:
            """The SW4 coordinate plane_index computes from world `p`."""
            return float(geometry.world_km_to_sw4(world_of(p, n_world))[n_axis])

        for case, p in _position_cases(level_grid, axis, coordinate, sign, 43, rng):
            world = world_of(p)
            entry: dict[str, Any] = {
                "case": case,
                "axis": axis.value,
                "world_km": _floats(world),
                "world_km_bits": [f64_bits(v) for v in world],
            }
            try:
                index = geometry.plane_index(grid, axis, world, level)
            except ValueError:
                entry |= {"index": None, "u": None, "error": "ValueError"}
            else:
                c = coordinate(p)
                u = (c - level_grid.origin_m[n_axis]) / level_grid.h_m
                entry |= {"index": index, "u": encode_float(u), "error": None}
            cases.append(entry)
    return cases


def _user_positions(grid: NodeGrid, level: int) -> list:
    """`user_position_km` at the first, middle and last plane of each axis."""
    shape = grid.level(level).shape
    cases = []
    for axis in Axis:
        n = shape[_AXIS_COORDINATE[axis][0]]
        for index in sorted({0, n // 2, n - 1}):
            position = geometry.user_position_km(grid, axis, index, level)
            cases.append(
                {
                    "axis": axis.value,
                    "kind": geometry.kind_of(axis).value,
                    "index": index,
                    "position_km": encode_float(position),
                }
            )
    return cases


def _index_from_user(grid: NodeGrid, level: int, rng: np.random.Generator) -> list:
    """`index_from_user` for every slice kind at half-way, node and odd positions."""
    level_grid = grid.level(level)
    cases = []
    for kind in SliceKind:
        axis = geometry.axis_of(kind)

        def coordinate(p: float) -> float:
            """The SW4 coordinate index_from_user computes from `p`."""
            return float(p) * geometry.M_PER_KM

        for case, p in _position_cases(level_grid, axis, coordinate, 1.0, 8, rng):
            entry: dict[str, Any] = {
                "case": case,
                "kind": kind.value,
                "axis": axis.value,
                "position_km": encode_float(p),
                "position_km_bits": f64_bits(p),
            }
            try:
                index = geometry.index_from_user(grid, kind, p, level)
            except ValueError:
                entry |= {"index": None, "error": "ValueError"}
            else:
                entry |= {"index": index, "error": None}
            cases.append(entry)
    return cases


def _grid_section(name: str, grid: NodeGrid, number: int) -> dict[str, Any]:
    """Every geometry vector of one grid."""
    levels = []
    for level in LEVELS:
        rng = _rng(1, number, level)
        level_grid = grid.level(level)
        levels.append(
            {
                "level": level,
                "grid": _grid_dict(level_grid),
                "node_world_km": _nodes(grid, level_grid, rng),
                "plane_poses": _poses(grid, level),
                "pixels": _pixels(grid, level, rng),
                "pixel_errors": _pixel_errors(grid, level),
                "plane_index": _plane_index(grid, level, rng),
                "user_positions": _user_positions(grid, level),
                "index_from_user": _index_from_user(grid, level, rng),
            }
        )
    return {"name": name, "grid": _grid_dict(grid), "levels": levels}


def _enu_formula(v: Sequence[float], s: float, c: float) -> list[float]:
    """The documented rotation, unfused, left to right (its own inverse)."""
    x, y, z = (float(a) for a in v)
    return [x * s + y * c, x * c - y * s, -z]


def _enu_vectors(rng: np.random.Generator) -> list[list[float]]:
    """20 component vectors: axes, signed zeros, large, small, random."""
    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 2.0, 3.0],
        [-0.0, -0.0, -0.0],
        [0.0, -0.0, 0.0],
        [1e300, -1e300, 1e-300],
        [5e-324, -5e-324, 2.2250738585072014e-308],
        [0.1, 0.2, 0.3],
        [-0.017, 0.0042, -0.0031],
        [math.inf, 1.0, -0.0],
        [math.nan, 2.0, 3.0],
    ]
    while len(vectors) < 20:
        vectors.append([float(a) for a in rng.standard_normal(3) * 0.05])
    return vectors


def _georef_section(georef: Sw4Georef, rng: np.random.Generator) -> dict[str, Any]:
    """Component rotations, and the map and CRS transforms if requested."""
    az = math.radians(georef.azimuth_deg)
    s, c = math.sin(az), math.cos(az)
    enu = []
    for v in _enu_vectors(rng):
        result = georef.to_enu(v)
        bits = [f64_bits(a) for a in result]
        expected = [f64_bits(a) for a in _enu_formula(v, s, c)]
        if bits != expected or [f64_bits(a) for a in georef.from_enu(v)] != bits:
            raise RuntimeError(  # pragma: no cover (a generator self-check)
                f"to_enu({v}) = {result} is not the documented formula."
            )
        enu.append({"v": _floats(v), "to_enu": _floats(result), "to_enu_bits": bits})
    return {
        "azimuth_deg": encode_float(georef.azimuth_deg),
        "sin_az": encode_float(s),
        "cos_az": encode_float(c),
        "component_matrix": [
            _floats(row) for row in ((s, c, 0.0), (c, -s, 0.0), (0.0, 0.0, -1.0))
        ],
        "enu": enu,
    }


def _crs_section(georef: Sw4Georef, rng: np.random.Generator) -> dict[str, Any]:
    """Map-frame and CRS transforms at 10 points each."""
    wkt = CRS.from_user_input(CRS_INPUT).to_wkt()
    e0, n0 = (float(a) for a in georef.sw4_to_crs(22000.0, 22000.0, wkt))
    east = e0 + rng.uniform(-40000.0, 40000.0, 10)
    north = n0 + rng.uniform(-40000.0, 40000.0, 10)
    x, y = georef.crs_to_sw4(east, north, wkt)
    sx = rng.uniform(-5000.0, 50000.0, 10)
    sy = rng.uniform(-5000.0, 50000.0, 10)
    me, mn = georef.sw4_to_map(sx, sy)
    ce, cn = georef.sw4_to_crs(sx, sy, wkt)
    return {
        "lon": encode_float(georef.lon),
        "lat": encode_float(georef.lat),
        "azimuth_deg": encode_float(georef.azimuth_deg),
        "projection": georef.projection,
        "map_origin_m": _floats(georef.map_origin_m),
        "crs": CRS_INPUT,
        "crs_wkt": wkt,
        "crs_to_sw4": [
            {"east_m": e, "north_m": n, "x_m": a, "y_m": b}
            for e, n, a, b in zip(
                _floats(east), _floats(north), _floats(x), _floats(y), strict=True
            )
        ],
        "sw4_to_map": [
            {"x_m": a, "y_m": b, "e_map_m": e, "n_map_m": n}
            for a, b, e, n in zip(
                _floats(sx), _floats(sy), _floats(me), _floats(mn), strict=True
            )
        ],
        "sw4_to_crs": [
            {"x_m": a, "y_m": b, "east_m": e, "north_m": n}
            for a, b, e, n in zip(
                _floats(sx), _floats(sy), _floats(ce), _floats(cn), strict=True
            )
        ],
    }


GEOMETRY_DESCRIPTION: Final = {
    "golden_version": "Version of these files' structure.",
    "generator": "The module and command that wrote this file.",
    "seed": "Seed of the random choices.",
    "conventions": "How floats, non-finite values, bit patterns and errors "
    "are encoded.",
    "grids[]": "One entry per grid: name, the level-0 grid (h_m, origin_m = SW4 "
    "(x0, y0, z0) in m, shape = (ni, nj, nk)), and levels.",
    "grids[].levels[].grid": "NodeGrid.level(L): h_L = h 2^L, origin + (2^L - "
    "1) h / 2 on all three axes, shape ceil(n / 2^L).",
    "grids[].levels[].node_world_km[]": "node_world_km(level grid, i, j, k) = "
    "((y0 + j h), (x0 + i h), -(z0 + k h)) / 1000 with the level's origin and "
    "spacing; ijk is the level-L node. Z is -0.0 where z0 + k h = 0.",
    "grids[].levels[].plane_poses[]": "plane_pose(grid, axis, index, L): width, "
    "height (image cols, rows), cell_km, origin_km (centre of pixel (0, 0)), "
    "corner_km (origin - cell/2 (lx + ly)), quaternion_xyzw, normal_km, "
    "rotation (3x3, rows; its columns are local x, y, z in world), "
    "far_pixel_world_km (pixel_world_km(height - 1, width - 1)). Axis 'x' is the "
    "east-west section (rows flip k: row 0 is k = nk - 1; normal -Y), 'y' the "
    "north-south section, 'z' the depth slice.",
    "grids[].levels[].pixels[]": "pixel_to_node(grid, axis, index, row, col, L) "
    "= node (i, j, k); node_to_pixel(node) gives back (index, row, col).",
    "grids[].levels[].pixel_errors[]": "Out-of-range arguments of "
    "pixel_to_node (index, row, col) or node_to_pixel (i, j, k) at this axis "
    "and level; both raise IndexError.",
    "grids[].levels[].plane_index[]": "plane_index(grid, axis, world_km, L). "
    "world_km and its bits are the input; only the coordinate along the axis "
    "matters (world Y for 'x', X for 'y', Z for 'z'); the others are fixed "
    "finite values. The SW4 coordinate is c = 1000 Y, 1000 X or -1000 Z "
    "(multiply by 1000 after selecting, in binary64), u = (c - c0_L) / h_L, "
    "index = floor(u + 0.5) clamped to [0, n_L - 1]; u is recorded. case: "
    "'halfway' (u is exactly m + 0.5, so the index is m + 1: round half up, not "
    "to even), 'halfway_below'/'halfway_above' (the input one ulp away on either "
    "side), 'node' (u integral), 'out_of_range' (clamped, including +-1e300), "
    "'random', 'overflow' (1e306 km gives c = inf: an error), 'non_finite' "
    "(NaN, +-inf: ValueError).",
    "grids[].levels[].user_positions[]": "user_position_km(grid, axis, index, "
    "L): depth (z0 + k h) / 1000 for 'z' (kind 'depth'), world Y (x0 + i h) / "
    "1000 for 'x' (kind 'ew'), world X (y0 + j h) / 1000 for 'y' (kind 'ns').",
    "grids[].levels[].index_from_user[]": "index_from_user(grid, kind, "
    "position_km, L): c = position_km x 1000, then as plane_index; cases as "
    "there.",
    "georefs[]": "Component rotation at each azimuth: sin_az and cos_az of "
    "radians(azimuth_deg) = azimuth_deg x (pi / 180), the symmetric "
    "self-inverse component_matrix (rows), and enu[]: v (SW4 x, y, z) and "
    "to_enu = Sw4Georef.to_enu(v) = (x sin + y cos, x cos - y sin, -z), "
    "evaluated in binary64 left to right without fused multiply-add, so a port "
    "matches it bit for bit (to_enu_bits); non-finite inputs follow IEEE rules "
    "(at azimuth 0, inf x sin = inf x 0 = NaN). from_enu of the same v is the "
    "same numbers (the matrix is its own inverse).",
    "crs[]": "Map and CRS transforms of the real case's georeference at two "
    "azimuths: projection (PROJ string), map_origin_m (grid lon, lat projected "
    "from NAD83), crs_to_sw4 (NZTM east, north m to SW4 x, y), sw4_to_map, "
    "sw4_to_crs. These depend on PROJ (pyproj's bundled build): compare within "
    "1e-6 m, not exactly.",
}
"""Field descriptions of geometry.json."""


def geometry_vectors() -> dict[str, Any]:
    """The contents of ``geometry.json``.

    Returns
    -------
    dict[str, Any]
        Golden vectors of `sim_vis_3d.geometry`, described in its
        ``description`` field.
    """
    real = Sw4Georef.from_grid_command(REAL_GRID_COMMAND)
    georefs = [
        _georef_section(
            Sw4Georef(real.lon, real.lat, azimuth, real.projection), _rng(2, n)
        )
        for n, azimuth in enumerate(ENU_AZIMUTHS)
    ]
    crs = [
        _crs_section(
            Sw4Georef(real.lon, real.lat, azimuth, real.projection), _rng(3, n)
        )
        for n, azimuth in enumerate(AZIMUTHS)
    ]
    return {
        "golden_version": GOLDEN_VERSION,
        "generator": "uv run python -m sim_vis_3d.golden --out testdata/golden",
        "seed": SEED,
        "description": GEOMETRY_DESCRIPTION,
        "conventions": CONVENTIONS,
        "grids": [
            _grid_section(name, grid, n) for n, (name, grid) in enumerate(GRIDS.items())
        ],
        "georefs": georefs,
        "crs": crs,
    }


# ==========================================================================
# colour.json
# ==========================================================================


def _s64(norm: colour.Normaliser, v: float) -> float:
    """A normaliser's binary64 result before the float32 cast, via the C library."""
    match norm.scale:
        case colour.Scale.LINEAR:
            s = v / norm.vmax
        case colour.Scale.LOG:
            if math.isnan(v):
                s = math.nan
            elif v <= 0:
                s = 0.0
            else:
                ratio = v / norm.vmax
                s = 1.0 + (math.log10(ratio) if ratio > 0 else -math.inf) / norm.decades
        case colour.Scale.ASINH:
            v0 = norm.vmin
            s = math.asinh(v / v0) / math.asinh(norm.vmax / v0)
    if norm.signed:
        s = 0.5 + 0.5 * s
    return s if math.isnan(s) else min(max(s, 0.0), 1.0)


def _special_values(norm: colour.Normaliser) -> list[tuple[str, float]]:
    """Values a port is likely to get wrong, tagged."""
    vmax, v0 = norm.vmax, norm.vmin
    biggest = sys.float_info.max
    return [
        ("zero", 0.0),
        ("negative_zero", -0.0),
        ("vmax", vmax),
        ("minus_vmax", -vmax),
        ("vmax_ulp_above", math.nextafter(vmax, math.inf)),
        ("vmax_ulp_below", math.nextafter(vmax, 0.0)),
        ("v0", v0),
        ("minus_v0", -v0),
        ("v0_ulp_above", math.nextafter(v0, math.inf)),
        ("v0_ulp_below", math.nextafter(v0, 0.0)),
        ("half_v0", v0 / 2),
        ("minus_half_v0", -v0 / 2),
        ("sub_floor", v0 / 10),
        ("far_sub_floor", v0 * 1e-3),
        ("geometric_mid", math.sqrt(vmax * v0)),
        ("tenth_vmax", vmax / 10),
        ("twice_vmax", 2 * vmax),
        ("minus_twice_vmax", -2 * vmax),
        ("smallest_subnormal", 5e-324),
        ("minus_smallest_subnormal", -5e-324),
        ("smallest_normal", sys.float_info.min),
        ("tiny", 1e-300),
        ("huge", 1e300),
        ("minus_huge", -1e300),
        ("largest", biggest),
        ("minus_largest", -biggest),
        ("f32_overflow", 3.5e38),
        ("infinity", math.inf),
        ("minus_infinity", -math.inf),
        ("nan", math.nan),
    ]


def _values(
    norm: colour.Normaliser, rng: np.random.Generator
) -> list[tuple[str, float]]:
    """`NORMALISER_VALUES` tagged values: specials, then random ones."""
    values = _special_values(norm)
    while len(values) < NORMALISER_VALUES:
        n = len(values)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        if n % 3 == 0:
            v = sign * norm.vmin * 10.0 ** rng.uniform(-3.0, norm.decades + 1.0)
        else:
            v = rng.uniform(-1.5, 1.5) * norm.vmax
        if n % 2:
            values.append(("random_f32", float(np.float32(v))))
        else:
            values.append(("random", float(v)))
    return values


def _colour_cases(
    norm: colour.Normaliser, lut: np.ndarray, values: Sequence[tuple[str, float]]
) -> list[dict[str, Any]]:
    """The full pipeline on each value, cross-checked against the C library."""
    v = np.array([value for _, value in values], dtype=np.float64)
    s32 = norm(v)
    index = colour.lut_index(s32)
    rgb = colour.to_rgb(s32, lut)
    cases = []
    for (tag, value), s, n, colour_ in zip(values, s32, index, rgb, strict=True):
        s64 = _s64(norm, value)
        if f32_bits(np.float32(s64)) != f32_bits(s):
            raise RuntimeError(  # pragma: no cover (a generator self-check)
                f"Normaliser({value!r}) = {s!r}, but the C library gives {s64!r}: "
                "this NumPy does not use the C library's log10/asinh."
            )
        cases.append(
            {
                "tag": tag,
                "v": encode_float(value),
                "v_bits": f64_bits(value),
                "s64": encode_float(s64),
                "s": encode_float(float(s)),
                "s_bits": f32_bits(s),
                "index": int(n),
                "rgb": [int(c) for c in np.asarray(colour_)],
            }
        )
    return cases


def _normaliser_dict(norm: colour.Normaliser) -> dict[str, Any]:
    """A normaliser's parameters."""
    return {
        "scale": norm.scale.value,
        "vmax": encode_float(norm.vmax),
        "decades": encode_float(norm.decades),
        "signed": norm.signed,
        "vmin": encode_float(norm.vmin),
    }


def _normalisers() -> list[dict[str, Any]]:
    """Every display kind with every scale it allows, on 500 values each."""
    blocks = []
    for n, kind in enumerate(colour.DisplayKind):
        spec = colour.DISPLAY_SPECS[kind]
        for scale in colour.Scale:
            if spec.signed and scale is colour.Scale.LOG:
                continue
            norm = colour.normaliser_for(kind, DISPLAY_ATTRS, scale=scale)
            lut = colour.LUTS[spec.lut]
            values = _values(norm, _rng(4, n, list(colour.Scale).index(scale)))
            blocks.append(
                {
                    "kind": kind.value,
                    "lut": spec.lut,
                    "default_scale": scale is spec.scale,
                    "normaliser": _normaliser_dict(norm),
                    "cases": _colour_cases(norm, lut, values),
                }
            )
    return blocks


def _normaliser_for_table() -> list[dict[str, Any]]:
    """`normaliser_for` for every kind, volume and surface, default scale."""
    rows = []
    for kind in colour.DisplayKind:
        for surface in (False, True):
            norm = colour.normaliser_for(kind, DISPLAY_ATTRS, surface)
            rows.append(
                {"kind": kind.value, "surface": surface} | _normaliser_dict(norm)
            )
    return rows


def _lut_index_cases() -> list[dict[str, Any]]:
    """`lut_index` at exact half-way points, their neighbours and odd values."""
    values: list[tuple[str, float]] = []
    for k in (0, 1, 63, 127, 128, 200, 253, 254):
        half = (k + 0.5) / 255
        values += [
            ("halfway_f64", half),
            ("halfway_f64_ulp_below", math.nextafter(half, 0.0)),
            ("halfway_f64_ulp_above", math.nextafter(half, 1.0)),
            ("halfway_f32", float(np.float32(half))),
            ("entry", k / 255),
            ("entry_f32", float(np.float32(k / 255))),
        ]
    values += [
        ("zero", 0.0),
        ("negative_zero", -0.0),
        ("one", 1.0),
        ("below_range", -0.25),
        ("above_range", 1.75),
        ("one_ulp_below_one", math.nextafter(1.0, 0.0)),
        ("last_half_step", 254.5 / 255),
        ("nan", math.nan),
        ("infinity", math.inf),
        ("minus_infinity", -math.inf),
    ]
    index = colour.lut_index([v for _, v in values])
    return [
        {
            "tag": tag,
            "s": encode_float(v),
            "s_bits": f64_bits(v),
            "product": encode_float(min(max(v, 0.0), 1.0) * 255 + 0.5)
            if not math.isnan(v)
            else "NaN",
            "index": int(n),
        }
        for (tag, v), n in zip(values, index, strict=True)
    ]


def _mask_cases() -> list[dict[str, Any]]:
    """`to_rgb` with an explicit mask and with non-finite values."""
    s = [0.0, 0.5, 1.0, math.nan, math.inf, 0.25]
    mask = [False, True, False, False, False, True]
    lut = colour.LUTS["magnitude"]
    rgb = colour.to_rgb(s, lut, mask)
    return [
        {
            "lut": "magnitude",
            "s": encode_float(a),
            "mask": m,
            "rgb": [int(c) for c in np.asarray(rgb_)],
        }
        for a, m, rgb_ in zip(s, mask, rgb, strict=True)
    ]


def _triples(rng: np.random.Generator) -> list[list[float]]:
    """100 component triples (m/s), specials first."""
    triples = [
        [0.0, 0.0, 0.0],
        [-0.0, -0.0, -0.0],
        [0.0, -0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [3e38, 3e38, 3e38],
        [1e-40, -1e-40, 1e-40],
        [1e-46, 1e-46, -1e-46],
        [1.0 + 2.0**-24, 0.0, 1.0 + 3 * 2.0**-24],
        [1e200, 1e200, 0.0],
        [math.nan, 0.01, -0.02],
        [math.inf, math.nan, 0.0],
        [-math.inf, 0.0, math.inf],
        [0.1, 0.2, 0.3],
        [-0.168, 0.0042, 0.0961],
    ]
    while len(triples) < 100:
        scale = 10.0 ** rng.uniform(-6.0, 0.0)
        triple = rng.standard_normal(3) * scale
        if len(triples) % 2:
            triple = triple.astype(np.float32).astype(np.float64)
        triples.append([float(a) for a in triple])
    return triples


def _display_scalars() -> list[dict[str, Any]]:
    """`display_scalar` of every computed kind on 100 triples at two azimuths."""
    kinds = [k for k in colour.DisplayKind if k is not colour.DisplayKind.PEAK_HMAG]
    triples = _triples(_rng(5))
    blocks = []
    for azimuth in AZIMUTHS:
        az = math.radians(azimuth)
        sin_az, cos_az = math.sin(az), math.cos(az)
        cases = []
        for triple in triples:
            x, y, z = triple
            entry: dict[str, Any] = {
                "xyz": _floats(triple),
                "xyz_bits": [f64_bits(a) for a in triple],
            }
            for kind in kinds:
                picked = [
                    triple["xyz".index(c.value)] for c in colour.components_for(kind)
                ]
                value = colour.display_scalar(kind, picked, azimuth)
                formula = {
                    colour.DisplayKind.MAG: math.sqrt(x * x + y * y + z * z),
                    colour.DisplayKind.UP: -z,
                    colour.DisplayKind.EAST: x * sin_az + y * cos_az,
                    colour.DisplayKind.NORTH: x * cos_az - y * sin_az,
                }.get(kind)
                if formula is not None and f32_bits(np.float32(formula)) != f32_bits(
                    value
                ):
                    raise RuntimeError(  # pragma: no cover (a generator self-check)
                        f"display_scalar({kind}, {triple}) = {value!r}, formula "
                        f"{formula!r}."
                    )
                entry[kind.value] = encode_float(float(value))
                entry[f"{kind.value}_bits"] = f32_bits(value)
            cases.append(entry)
        blocks.append(
            {
                "azimuth_deg": encode_float(azimuth),
                "sin_az": encode_float(sin_az),
                "cos_az": encode_float(cos_az),
                "cases": cases,
            }
        )
    return blocks


def _vs_and_slip() -> dict[str, Any]:
    """The Vs and slip normalisers on 50 values each."""
    vs = []
    for n, (p1, p99) in enumerate(VS_RANGES):
        norm = colour.vs_normaliser(p1, p99)
        values = [
            ("p1", p1),
            ("p99", p99),
            ("below_p1", p1 / 2),
            ("above_p99", 2 * p99),
            ("zero", 0.0),
            ("negative", -100.0),
            ("nan", math.nan),
            ("p1_ulp_below", math.nextafter(p1, 0.0)),
            ("p1_ulp_above", math.nextafter(p1, math.inf)),
            ("geometric_mid", math.sqrt(p1 * p99)),
        ]
        rng = _rng(6, n)
        values += [
            ("random", float(rng.uniform(0.5 * p1, 1.2 * p99))) for _ in range(40)
        ]
        vs.append(
            {
                "p1": encode_float(p1),
                "p99": encode_float(p99),
                "lut": "vs",
                "normaliser": _normaliser_dict(norm),
                "cases": _colour_cases(norm, colour.LUTS["vs"], values),
            }
        )
    norm = colour.slip_normaliser(SLIP_MAX_M)
    values = [
        ("zero", 0.0),
        ("negative_zero", -0.0),
        ("slip_max", SLIP_MAX_M),
        ("above_max", 3.0),
        ("negative", -0.1),
        ("nan", math.nan),
        ("half", SLIP_MAX_M / 2),
    ]
    rng = _rng(7)
    values += [("random", float(rng.uniform(0.0, SLIP_MAX_M))) for _ in range(43)]
    return {
        "vs": vs,
        "slip": {
            "slip_max_m": encode_float(SLIP_MAX_M),
            "lut": "slip",
            "normaliser": _normaliser_dict(norm),
            "cases": _colour_cases(norm, colour.LUTS["slip"], values),
        },
    }


COLOUR_DESCRIPTION: Final = {
    "golden_version": "Version of these files' structure.",
    "generator": "The module and command that wrote this file.",
    "seed": "Seed of the random choices.",
    "conventions": "How floats, non-finite values, bit patterns and errors "
    "are encoded.",
    "constants": "lut_size (256), masked_rgb (sRGB of masked or non-finite "
    "values), default_decades, and display_specs: per kind its components "
    "(SW4, in the order display_scalar takes them), default scale, signed, "
    "LUT name and label.",
    "display_attrs": "The /display attributes the normalisers are built from "
    "(invented values, m/s).",
    "normaliser_for[]": "normaliser_for(kind, display_attrs, surface) with the "
    "kind's default scale: scale, vmax, decades, signed, vmin = vmax x "
    "10^-decades (also the asinh v0).",
    "normalisers[]": "One block per display kind and allowed scale (log is "
    "unsigned only): kind, lut, default_scale (whether this is the kind's "
    "default), normaliser (parameters), and 500 cases.",
    "normalisers[].cases[]": "tag (why the value is there: zero, "
    "negative_zero, vmax, v0, sub_floor (below the log floor), huge, "
    "f32_overflow, infinity, nan, random, random_f32 (a float32 value)...), v "
    "and v_bits (the binary64 input), s64 (the binary64 result after the "
    "formula and the clamp to [0, 1], before the cast: linear s = v / vmax; log "
    "s = 1 + log10(v / vmax) / decades, 0 for v <= 0; asinh s = asinh(v / v0) / "
    "asinh(vmax / v0); signed s = 0.5 + 0.5 s; NaN stays NaN), s and s_bits "
    "(float32(s64): the normaliser's output), index (lut_index of s widened to "
    "binary64) and rgb (to_rgb: lut[index], or masked_rgb where s is NaN).",
    "lut_index[]": "lut_index(s) = floor(clamp(s, 0, 1) x 255 + 0.5) in "
    "binary64, NaN giving 0, +inf 255, -inf 0; product is the clamped s x 255 + "
    "0.5 before the floor. halfway_f64 is (k + 0.5) / 255 in binary64, whose "
    "product may round to exactly k + 1; halfway_f32 is the same widened from "
    "float32, as the shader and the pipeline see it.",
    "masking[]": "to_rgb(s, lut, mask): masked_rgb where mask is true or s is "
    "not finite, else lut[lut_index(s)].",
    "display_scalars[]": "display_scalar at each azimuth (sin_az, cos_az of "
    "azimuth_deg x pi / 180): per case, xyz (SW4 components, m/s) and per kind "
    "the float32 result and its bits: hmag = hypot(x, y) (C library hypot, "
    "not x^2 + y^2 under a square root), mag = sqrt(x^2 + y^2 + z^2), up = -z, "
    "east = x sin + y cos, north = x cos - y sin, each in binary64 unfused and "
    "cast to float32 (rounding to nearest even; overflow to infinity).",
    "vs[]": "vs_normaliser(p1, p99): log scale, vmax = p99, decades = log10(p99 "
    "/ p1); cases as normalisers[].cases with the vs LUT.",
    "slip": "slip_normaliser(slip_max_m): unsigned linear over [0, "
    "slip_max_m]; cases as normalisers[].cases with the slip LUT.",
}
"""Field descriptions of colour.json."""


def colour_vectors() -> dict[str, Any]:
    """The contents of ``colour.json``.

    Returns
    -------
    dict[str, Any]
        Golden vectors of `sim_vis_3d.colour`, described in its
        ``description`` field.
    """
    specs = {
        kind.value: {
            "components": [c.value for c in spec.components],
            "scale": spec.scale.value,
            "signed": spec.signed,
            "lut": spec.lut,
            "label": spec.label,
        }
        for kind, spec in colour.DISPLAY_SPECS.items()
    }
    return {
        "golden_version": GOLDEN_VERSION,
        "generator": "uv run python -m sim_vis_3d.golden --out testdata/golden",
        "seed": SEED,
        "description": COLOUR_DESCRIPTION,
        "conventions": CONVENTIONS,
        "constants": {
            "lut_size": colour.LUT_SIZE,
            "masked_rgb": list(colour.MASKED_RGB),
            "default_decades": encode_float(colour.DEFAULT_DECADES),
            "display_specs": specs,
        },
        "display_attrs": {k: encode_float(v) for k, v in DISPLAY_ATTRS.items()},
        "normaliser_for": _normaliser_for_table(),
        "normalisers": _normalisers(),
        "lut_index": _lut_index_cases(),
        "masking": _mask_cases(),
        "display_scalars": _display_scalars(),
        **_vs_and_slip(),
    }


def lut_vectors() -> dict[str, Any]:
    """The contents of ``luts.json``.

    Returns
    -------
    dict[str, Any]
        The four colour tables of `colour.LUTS`.
    """
    return {
        "golden_version": GOLDEN_VERSION,
        "generator": "uv run python -m sim_vis_3d.golden --out testdata/golden",
        "description": {
            "golden_version": "Version of these files' structure.",
            "generator": "The module and command that wrote this file.",
            "luts": "colour.LUTS by name (format.LUT_NAMES): 256 entries of "
            "sRGB (red, green, blue) u8; entry n is the colour at s = n / 255. "
            "prepare writes these to /display/lut/{name}.",
            "lut_size": "Entries per table.",
            "masked_rgb": "sRGB of masked or non-finite values.",
        },
        "lut_size": colour.LUT_SIZE,
        "masked_rgb": list(colour.MASKED_RGB),
        "luts": {
            name: [[int(c) for c in rgb] for rgb in table]
            for name, table in colour.LUTS.items()
        },
    }


# ==========================================================================
# companding.json
# ==========================================================================

COMPANDING_PARAMETERS: Final = (
    (0.2204, 0.528),
    (0.01238, 0.122),
    (1.0, 1.0),
)
"""(vref, vclip) of the companding vectors (m/s): the local and RCH cases'
hmag values of the ablation, and vclip equal to vref."""

COMPANDING_DECADES_PARAMETERS: Final = (
    (0.2204, 0.528, 2.0**-14),
    (0.01525, 0.1374, 2.0**-16),
    (0.01238, 0.122, 10.0**-2.5 * 0.01238),
)
"""(vref, vclip, input tolerance) of the non-integer-decades vectors: the
local case's ZFP 1e-4 run (tolerance 2^-14), the RCH run (2^-16), and a
tolerance of 2.5 decades below vref; decades = format.effective_decades."""

COMPANDING_DESCRIPTION: Final = {
    "golden_version": "Version of these files' structure.",
    "generator": "The module and command that wrote this file.",
    "description": "This table.",
    "conventions": "Float encoding (see colour.json).",
    "constants": "format.DECADES, format.BITS, format.COMPANDING_FORMULA.",
    "sets[]": "One parameter set: vref, vclip (m/s, with _bits), lo = log10(vref) "
    "- decades and span = decades + log10(vclip / vref) as computed in binary64 "
    "(with _bits).",
    "sets[].compand[]": "format.compand(value, vref, vclip): value (with "
    "value_bits) and its code. Covers 0, -0, negative, NaN (code 0), +-inf "
    "(+inf -> 255, -inf -> 0), the floor vref 10^-decades and its binary64 "
    "neighbours, vref, vclip and above, 60 values log-spaced over 7 decades "
    "below vclip, and values just below and above every rounding boundary "
    "x (2^bits - 2) = n + 0.5 (boundary_n = n; the floor x = 0 has boundary_n = -1): a value within a few ulps of a "
    "boundary may round either way in another libm, so readers compare those "
    "with a tolerance of one code and the rest exactly.",
    "sets[].expand[]": "format.expand(code, vref, vclip) for every code "
    "0..255: binary64 value and value_bits, and the value cast to binary32 "
    "(value_f32, value_f32_bits). Code 0 decodes to 0.",
    "decades_sets[]": "As sets[], with a non-integer decades (the store's "
    "noise-aware floor, DESIGN.md §30.3): each set has its own decades (with "
    "decades_bits; binary64 log10(vref / tolerance) from "
    "format.effective_decades) and input_tolerance, used in place of "
    "constants.decades for lo, span, the floor, compand and expand.",
}
"""Field descriptions of companding.json."""


def _companding_set(
    vref: float, vclip: float, decades: float = store_format.DECADES
) -> dict[str, Any]:
    """The vectors of one parameter set."""
    top = 2**store_format.BITS - 2
    lo = math.log10(vref) - decades
    span = decades + math.log10(vclip / vref)
    floor = vref * 10.0**-decades
    values: list[tuple[float, int | None]] = [
        (0.0, None),
        (-0.0, None),
        (-1.0, None),
        (math.nan, None),
        (math.inf, None),
        (-math.inf, None),
        (floor, -1),
        (math.nextafter(floor, 0.0), -1),
        (math.nextafter(floor, math.inf), -1),
        (1e-30, None),
        (vref, None),
        (vclip, None),
        (vclip * 1.5, None),
    ]
    values += [
        (float(v), None)
        for v in np.logspace(math.log10(vclip) - 7, math.log10(vclip), 60)
    ]
    for n in range(top):
        boundary = 10.0 ** (lo + (n + 0.5) / top * span)
        values.append((boundary * (1 - 1e-9), n))
        values.append((boundary * (1 + 1e-9), n))
    codes = store_format.compand([v for v, _ in values], vref, vclip, decades)
    compand_cases = []
    for (value, boundary), code in zip(values, codes, strict=True):
        case: dict[str, Any] = {
            "value": encode_float(value),
            "value_bits": f64_bits(value),
            "code": int(code),
        }
        if boundary is not None:
            case["boundary_n"] = boundary
        compand_cases.append(case)
    decoded = store_format.expand(np.arange(256), vref, vclip, decades)
    expand_cases = [
        {
            "code": code,
            "value": encode_float(value),
            "value_bits": f64_bits(value),
            "value_f32": encode_float(float(np.float32(value))),
            "value_f32_bits": f32_bits(np.float32(value)),
        }
        for code, value in enumerate(decoded.tolist())
    ]
    return {
        "vref": encode_float(vref),
        "vref_bits": f64_bits(vref),
        "vclip": encode_float(vclip),
        "vclip_bits": f64_bits(vclip),
        "lo": encode_float(lo),
        "lo_bits": f64_bits(lo),
        "span": encode_float(span),
        "span_bits": f64_bits(span),
        "compand": compand_cases,
        "expand": expand_cases,
    }


def companding_vectors() -> dict[str, Any]:
    """The contents of ``companding.json``.

    Returns
    -------
    dict[str, Any]
        Golden vectors of the store's companding, described in its
        ``description`` field.
    """
    return {
        "golden_version": GOLDEN_VERSION,
        "generator": "uv run python -m sim_vis_3d.golden --out testdata/golden",
        "description": COMPANDING_DESCRIPTION,
        "conventions": CONVENTIONS,
        "constants": {
            "decades": store_format.DECADES,
            "bits": store_format.BITS,
            "formula": store_format.COMPANDING_FORMULA,
        },
        "sets": [_companding_set(vref, vclip) for vref, vclip in COMPANDING_PARAMETERS],
        "decades_sets": [
            _decades_set(vref, vclip, tolerance)
            for vref, vclip, tolerance in COMPANDING_DECADES_PARAMETERS
        ],
    }


def _decades_set(vref: float, vclip: float, tolerance: float) -> dict[str, Any]:
    """A parameter set with the noise-aware (non-integer) decades."""
    decades = store_format.effective_decades(vref, tolerance)
    return {
        "decades": encode_float(decades),
        "decades_bits": f64_bits(decades),
        "input_tolerance": encode_float(tolerance),
        "input_tolerance_bits": f64_bits(tolerance),
        **_companding_set(vref, vclip, decades),
    }


# ==========================================================================
# Files and command line
# ==========================================================================


def generate() -> dict[str, str]:
    """Generate every golden file's text.

    Returns
    -------
    dict[str, str]
        File name (`FILES`) to its canonical text.
    """
    # Overflow, NaN and infinity are deliberate inputs.
    with np.errstate(all="ignore"):
        return {
            "geometry.json": render(geometry_vectors()),
            "colour.json": render(colour_vectors()),
            "luts.json": render(lut_vectors()),
            "companding.json": render(companding_vectors()),
        }


def write(out: Path = DEFAULT_OUT) -> list[Path]:
    """Write the golden files.

    Parameters
    ----------
    out : Path, optional
        Directory, created if needed; `DEFAULT_OUT` by default.

    Returns
    -------
    list[Path]
        The files written.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in generate().items():
        path = out / name
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def stale(out: Path = DEFAULT_OUT) -> list[str]:
    """The golden files that differ from a fresh generation.

    Parameters
    ----------
    out : Path, optional
        Directory of the checked-in files.

    Returns
    -------
    list[str]
        Names of missing or differing files; empty if all are current.
    """
    out = Path(out)
    return [
        name
        for name, text in generate().items()
        if not (out / name).is_file() or (out / name).read_bytes() != text.encode()
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Write (or check) the golden files.

    Parameters
    ----------
    argv : Sequence[str] or None, optional
        Command-line arguments; ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        0 on success; 1 if ``--check`` finds stale files.
    """
    parser = argparse.ArgumentParser(
        prog="python -m sim_vis_3d.golden",
        description="Write the golden vectors of geometry.py, colour.py and the companding.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory")
    parser.add_argument(
        "--check", action="store_true", help="compare instead of writing"
    )
    args = parser.parse_args(argv)
    if args.check:
        names = stale(args.out)
        for name in names:
            print(f"{args.out / name} is stale or missing.", file=sys.stderr)
        return 1 if names else 0
    for path in write(args.out):
        print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
