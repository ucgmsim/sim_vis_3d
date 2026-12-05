"""Tests of `sim_vis_3d.rupture` (DESIGN.md §6, WP5)."""

from __future__ import annotations

import dataclasses
import math
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import fake_rupture as fake
import numpy as np
import pyproj
import pytest
import scipy.signal
from numpy.typing import NDArray

from sim_vis_3d import rupture as rp
from sim_vis_3d.geometry import NodeGrid, Sw4Georef
from sim_vis_3d.store import format as fmt
from sim_vis_3d.sw4 import filter as sw4_filter
from sim_vis_3d.sw4.case import PrefilterSpec

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "sw4_case"
REAL_FIELDS = CASE / "inputs" / "rupture" / "rupture.h5"
CASE_INPUT = CASE / "sw4_case.in"
MATERIAL = CASE / "output" / "material.cycle=0000.{mode}.3Dimg"
GENERATOR = Path("/home/jake/src/rupture_generator")

SW4_LOG_M0_NM = 8.43399e17
"""``Total seismic moment (M0)`` in ``sw4_case/logs/sw4_run.log`` (T3)."""

PROJECTION = "+proj=tmerc +ellps=GRS80 +lon_0=173 +lat_0=0 +scale=0.9996"
"""A projection of the kind SW4 builds from its ``grid`` command."""

FAKE_GEOREF = Sw4Georef(lon=172.62, lat=-43.66, azimuth_deg=30.0, projection=PROJECTION)
"""A georeference with a large azimuth, so the de-rotation matters."""


@dataclass(frozen=True)
class Prefilter:
    """A stand-in for ``sw4.case.PrefilterSpec``."""

    fc2_hz: float
    """Upper corner (Hz)."""
    order: int
    """Poles."""
    passes: int
    """Passes."""
    kind: str = "lowpass"
    """Type."""
    fc1_hz: float | None = None
    """Lower corner (Hz)."""


CASE_PREFILTER = Prefilter(fc2_hz=0.558235, order=4, passes=2)
"""The test case's ``prefilter order=4 passes=2 fc2=0.558235 type=lowpass``."""


# --------------------------------------------------------------------------
# Fixtures and independent helpers
# --------------------------------------------------------------------------


@pytest.fixture
def fields(tmp_path: Path) -> fake.FakeFields:
    """The fake two-segment fields file."""
    return fake.write_fake_fields(tmp_path / "fields.h5")


@pytest.fixture
def rupture(fields: fake.FakeFields) -> rp.Rupture:
    """The fake rupture, read."""
    return rp.read_rupture(fields.path)


def expected_world_km(points_km: NDArray, crs_wkt: str, georef: Sw4Georef) -> NDArray:
    """DESIGN.md §3's chain, written out independently of the module under test.

    File CRS -> SW4 projection (pyproj), de-rotated about the grid origin by
    x = de sin(az) + dn cos(az), y = de cos(az) - dn sin(az), then world
    (y, x, -z) / 1000.
    """
    to_map = pyproj.Transformer.from_crs(
        pyproj.CRS.from_wkt(crs_wkt),
        pyproj.CRS.from_proj4(georef.projection),
        always_xy=True,
    )
    origin = pyproj.Transformer.from_crs(
        pyproj.CRS.from_proj4("+proj=latlong +datum=NAD83"),
        pyproj.CRS.from_proj4(georef.projection),
        always_xy=True,
    )
    e0, n0 = origin.transform(georef.lon, georef.lat)
    flat = np.asarray(points_km, float).reshape(-1, 3)
    e, n = to_map.transform(flat[:, 0] * 1e3, flat[:, 1] * 1e3)
    de, dn = np.asarray(e) - e0, np.asarray(n) - n0
    az = math.radians(georef.azimuth_deg)
    x = de * math.sin(az) + dn * math.cos(az)
    y = de * math.cos(az) - dn * math.sin(az)
    z = flat[:, 2] * 1e3
    return (np.stack([y, x, -z], axis=-1) / 1e3).reshape(np.shape(points_km))


def pulse_moment(fields: fake.FakeFields, mu: float = fake.RIGIDITY_PA) -> float:
    """Sum over cells of mu A dt sum(pulse), from what the fake wrote."""
    return sum(
        mu
        * seg.area_km2[cell]
        * 1e6
        * fake.DT_S
        * float(np.sum(pulse, dtype=np.float64))
        for seg in fields.segments
        for cell, pulse in seg.pulses.items()
    )


def slip_moment(fields: fake.FakeFields, mu: float = fake.RIGIDITY_PA) -> float:
    """Sum over occupied cells of mu A slip, from what the fake wrote."""
    return sum(
        float(np.sum((mu * seg.area_km2 * 1e6 * seg.slip_m)[seg.occupied]))
        for seg in fields.segments
    )


def distance_to_mesh(point: NDArray, vertices: NDArray, triangles: NDArray) -> float:
    """Distance from a point to the nearest triangle it projects inside."""
    a, b, c = (vertices[triangles[:, k]].astype(np.float64) for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    height = np.einsum("ij,ij->i", point - a, normal)
    foot = point - height[:, None] * normal
    v0, v1, v2 = c - a, b - a, foot - a
    d00, d01, d11 = (
        np.einsum("ij,ij->i", p, q) for p, q in ((v0, v0), (v0, v1), (v1, v1))
    )
    d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
    denominator = d00 * d11 - d01 * d01
    u = (d11 * d20 - d01 * d21) / denominator
    v = (d00 * d21 - d01 * d20) / denominator
    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return float(np.abs(height[inside]).min()) if inside.any() else math.inf


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def test_read_matches_what_was_written(
    fields: fake.FakeFields, rupture: rp.Rupture
) -> None:
    """The reader returns the documented layout's values, in segment order."""
    assert [seg.name for seg in rupture.segments] == ["alpha", "beta"]
    assert rupture.dt_s == fake.DT_S
    assert rupture.hypocentre == fields.hypocentre
    assert pyproj.CRS.from_wkt(rupture.crs_wkt) == pyproj.CRS.from_epsg(2193)
    assert rupture.format_version == 1
    assert rupture.recorded_magnitude() == fake.MAGNITUDE
    for seg, written in zip(rupture.segments, fields.segments, strict=True):
        np.testing.assert_array_equal(seg.nodes_km, written.nodes_km)
        np.testing.assert_array_equal(seg.occupied, written.occupied)
        assert seg.occupied.dtype == np.bool_
        np.testing.assert_array_equal(
            seg.slip_m[seg.occupied], written.slip_m[written.occupied]
        )
        np.testing.assert_array_equal(
            seg.onset_s[seg.occupied], written.onset_s[written.occupied]
        )
        np.testing.assert_allclose(seg.area_km2, written.area_km2)
        for (a, b), pulse in written.pulses.items():
            got = seg.slip_rate_m_s[seg.pulse_offset[a, b] :][: seg.pulse_samples[a, b]]
            np.testing.assert_array_equal(got, pulse)
        np.testing.assert_array_equal(seg.cell_ij, np.argwhere(written.occupied))
        assert seg.shape == written.occupied.shape
    assert not rupture.segment("alpha").occupied[1, 3]
    with pytest.raises(KeyError):
        rupture.segment("gamma")


def test_onsets_are_off_the_pulse_grid(rupture: rp.Rupture) -> None:
    """The fixture's onsets do not fall on multiples of dt."""
    onsets = np.concatenate([seg.onset_s[seg.occupied] for seg in rupture.segments])
    fraction = onsets / rupture.dt_s - np.floor(onsets / rupture.dt_s)
    assert np.all((fraction > 1e-3) & (fraction < 1 - 1e-3))


def test_refuses_other_format_versions(tmp_path: Path) -> None:
    """A version other than 1 is refused."""
    fields = fake.write_fake_fields(tmp_path / "v2.h5", format_version=2)
    with pytest.raises(rp.FieldsFileError, match="version 2"):
        rp.read_rupture(fields.path)


def test_refuses_mismatched_pulse_intervals(tmp_path: Path) -> None:
    """Segments must share one pulse interval."""
    fields = fake.write_fake_fields(tmp_path / "dt.h5", second_dt_s=0.01)
    with pytest.raises(rp.FieldsFileError, match="different pulse intervals"):
        rp.read_rupture(fields.path)


def test_refuses_a_file_without_format_version(tmp_path: Path) -> None:
    """A netCDF file that is not a fields file is refused."""
    import xarray as xr

    path = tmp_path / "other.h5"
    xr.Dataset({"x": ("a", [1, 2])}).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(rp.FieldsFileError, match="no format_version"):
        rp.read_rupture(path)


def test_refuses_a_missing_variable(tmp_path: Path) -> None:
    """A segment group without a needed variable is refused."""
    import xarray as xr

    path = tmp_path / "broken.h5"
    root = xr.Dataset(
        {"segment": ("segment", ["only"])}, attrs={"format_version": 1, "crs": "x"}
    )
    group = xr.Dataset(
        {"slip_m": (("dip", "strike"), np.zeros((1, 1)))}, attrs={"dt_s": 0.1}
    )
    xr.DataTree.from_dict({"/": root, "only": group}).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(rp.FieldsFileError, match="not a fields file"):
        rp.read_rupture(path)


def test_refuses_a_file_without_segments(tmp_path: Path) -> None:
    """A fields file must have at least one segment."""
    import xarray as xr

    path = tmp_path / "empty.h5"
    root = xr.Dataset(
        {"segment": ("segment", np.array([], dtype=str))},
        attrs={"format_version": 1, "crs": "x"},
    )
    root.to_netcdf(path, engine="h5netcdf")
    with pytest.raises(rp.FieldsFileError, match="no segments"):
        rp.read_rupture(path)


# --------------------------------------------------------------------------
# Quads
# --------------------------------------------------------------------------


def test_quads_sit_on_the_true_nodes(
    fields: fake.FakeFields, rupture: rp.Rupture
) -> None:
    """4 vertices per occupied cell at its nodes, via the §3 chain; none for holes."""
    for seg, written in zip(rupture.segments, fields.segments, strict=True):
        vertices, triangles, cell_ij = rp.segment_quads(
            seg, FAKE_GEOREF, rupture.crs_wkt
        )
        count = int(written.occupied.sum())
        assert vertices.shape == (4 * count, 3) and vertices.dtype == np.float32
        assert triangles.shape == (2 * count, 3) and triangles.dtype == np.uint32
        assert cell_ij.shape == (count, 2) and cell_ij.dtype == np.uint32
        np.testing.assert_array_equal(cell_ij, np.argwhere(written.occupied))
        world = expected_world_km(written.nodes_km, fields.crs_wkt, FAKE_GEOREF)
        a, b = cell_ij[:, 0].astype(int), cell_ij[:, 1].astype(int)
        corners = np.stack(
            [world[a, b], world[a, b + 1], world[a + 1, b + 1], world[a + 1, b]], axis=1
        )
        np.testing.assert_allclose(vertices.reshape(-1, 4, 3), corners, atol=1e-5)
        # Depth sign: world Z is minus the depth below the surface.
        np.testing.assert_allclose(
            vertices[0::4, 2], -written.nodes_km[a, b, 2], rtol=0, atol=1e-6
        )
        assert np.all(vertices[:, 2] < 0)
        if seg.name == "alpha":
            assert [1, 3] not in cell_ij.tolist()


def test_quads_wind_consistently_and_tile_each_cell(rupture: rp.Rupture) -> None:
    """Every triangle faces the same way, and two per cell cover its quad."""
    for seg in rupture.segments:
        vertices, triangles, _ = rp.segment_quads(seg, FAKE_GEOREF, rupture.crs_wkt)
        v = vertices.astype(np.float64)
        a, b, c = (v[triangles[:, k]] for k in range(3))
        normals = np.cross(b - a, c - a)
        mean = normals.sum(axis=0)
        assert np.all(normals @ mean > 0)
        # Each cell's two triangles use exactly its own four vertices.
        cells = triangles.reshape(-1, 2, 3) // 4
        assert np.all(cells == np.arange(len(cells))[:, None, None])
        quad = v.reshape(-1, 4, 3)
        area = 0.5 * np.linalg.norm(
            np.cross(quad[:, 2] - quad[:, 0], quad[:, 3] - quad[:, 1]), axis=-1
        )
        triangle_area = 0.5 * np.linalg.norm(normals, axis=-1).reshape(-1, 2).sum(
            axis=1
        )
        np.testing.assert_allclose(triangle_area, area, rtol=1e-5)


# --------------------------------------------------------------------------
# Slip history
# --------------------------------------------------------------------------


def test_slip_so_far(fields: fake.FakeFields, rupture: rp.Rupture) -> None:
    """Slip so far is the pulse integrated to each time, monotone, final = slip."""
    times = rp.slip_times(rupture, 0.1)
    for seg, written in zip(rupture.segments, fields.segments, strict=True):
        slip = rp.slip_so_far(seg, times)
        assert slip.shape == (times.size, int(written.occupied.sum()))
        assert slip.dtype == np.float32
        assert np.all(np.diff(slip, axis=0) >= 0)
        final = written.slip_m[written.occupied]
        np.testing.assert_allclose(slip[-1], final, rtol=1e-3, atol=1e-6)
        # Direct sum at an arbitrary time, per cell, from what was written.
        time_s = 0.437
        expected = [
            fake.DT_S
            * float(
                np.sum(
                    pulse[
                        : max(
                            0,
                            math.floor((time_s - written.onset_s[cell]) / fake.DT_S)
                            + 1,
                        )
                    ],
                    dtype=np.float64,
                )
            )
            for cell, pulse in written.pulses.items()
        ]
        np.testing.assert_allclose(
            rp.slip_so_far(seg, np.array([time_s]))[0], expected, atol=1e-6
        )
        before = rp.slip_so_far(seg, np.array([-1.0]))[0]
        assert np.all(before == 0)
    no_pulse = fields.segments[0].no_pulse_cell
    assert no_pulse is not None
    index = np.argwhere(fields.segments[0].occupied).tolist().index(list(no_pulse))
    assert np.all(rp.slip_so_far(rupture.segments[0], times)[:, index] == 0)


def test_slip_times(rupture: rp.Rupture) -> None:
    """0, frame_dt, ... to the last pulse end, rounded up to a frame."""
    times = rp.slip_times(rupture, 0.1)
    end = rp.pulse_end_s(rupture)
    assert times[0] == 0.0
    np.testing.assert_allclose(np.diff(times), 0.1)
    assert end <= times[-1] < end + 0.1
    ends = [
        written_onset + n * rupture.dt_s
        for seg in rupture.segments
        for written_onset, n in zip(
            seg.onset_s[seg.occupied], seg.pulse_samples[seg.occupied], strict=True
        )
        if n > 0
    ]
    assert end == pytest.approx(max(ends))


# --------------------------------------------------------------------------
# Rigidity and moment
# --------------------------------------------------------------------------


def generator_rigidity(rupture: rp.Rupture) -> dict[str, NDArray]:
    """The generator rigidity of every segment."""
    return {seg.name: rp.rigidity_generator(seg) for seg in rupture.segments}


def test_generator_rigidity(rupture: rp.Rupture) -> None:
    """rho Vs^2 in pascals: 2.7 g/cm^3 and 3 km/s give 2.43e10 Pa."""
    for seg in rupture.segments:
        np.testing.assert_allclose(rp.rigidity_generator(seg), fake.RIGIDITY_PA)


def test_moment_rate_conserves_moment(
    fields: fake.FakeFields, rupture: rp.Rupture
) -> None:
    """sum(rate) dt equals the pulses' moment to 1e-9 and mu A slip to 1e-3."""
    time_s, rate = rp.moment_rate(rupture, generator_rigidity(rupture))
    integral = float(rate.sum()) * rupture.dt_s
    assert integral == pytest.approx(pulse_moment(fields), rel=1e-9)
    assert integral == pytest.approx(slip_moment(fields), rel=1e-3)
    assert rp.seismic_moment(rupture, generator_rigidity(rupture)) == pytest.approx(
        slip_moment(fields), rel=1e-12
    )
    # The grid starts on a multiple of dt at or before the first onset.
    first = min(float(np.nanmin(seg.onset_s)) for seg in fields.segments)
    assert time_s[0] <= first < time_s[0] + rupture.dt_s
    assert time_s[0] / rupture.dt_s == pytest.approx(round(time_s[0] / rupture.dt_s))
    np.testing.assert_allclose(np.diff(time_s), rupture.dt_s)
    assert np.all(rate >= 0)


def test_moment_rate_is_the_exact_rate_through_a_triangle(
    fields: fake.FakeFields, rupture: rp.Rupture
) -> None:
    """Each sample mu A sdot at tau contributes mu A sdot (1 - |t - tau| / dt)+."""
    time_s, rate = rp.moment_rate(rupture, generator_rigidity(rupture))
    expected = np.zeros_like(rate)
    for seg in fields.segments:
        for cell, pulse in seg.pulses.items():
            tau = seg.onset_s[cell] + np.arange(pulse.size) * fake.DT_S
            weight = np.clip(
                1 - np.abs(time_s[:, None] - tau[None, :]) / fake.DT_S, 0, None
            )
            expected += weight @ (
                fake.RIGIDITY_PA * seg.area_km2[cell] * 1e6 * pulse.astype(float)
            )
    np.testing.assert_allclose(rate, expected, rtol=1e-9, atol=1e-9 * rate.max())


def test_moment_rate_takes_any_rigidity_arrays(rupture: rp.Rupture) -> None:
    """A rigidity map passed in scales each segment's contribution."""
    base = generator_rigidity(rupture)
    alpha_only = {"alpha": base["alpha"], "beta": np.zeros_like(base["beta"])}
    doubled = {name: 2 * mu for name, mu in base.items()}
    _, rate = rp.moment_rate(rupture, base)
    _, rate_alpha = rp.moment_rate(rupture, alpha_only)
    _, rate_doubled = rp.moment_rate(rupture, doubled)
    np.testing.assert_allclose(rate_doubled, 2 * rate)
    assert 0 < rate_alpha.sum() < rate.sum()


def test_moment_rate_bounds_memory_in_blocks(
    rupture: rp.Rupture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Binning cells in small blocks gives the same curve."""
    _, whole = rp.moment_rate(rupture, generator_rigidity(rupture))
    monkeypatch.setattr(rp, "_SAMPLES_PER_BLOCK", 37)
    _, blocked = rp.moment_rate(rupture, generator_rigidity(rupture))
    np.testing.assert_allclose(blocked, whole, rtol=1e-12, atol=1e-12 * whole.max())


def test_moment_rate_without_pulses(rupture: rp.Rupture) -> None:
    """No pulses, no curve."""
    quiet = rp.Rupture(
        segments=tuple(
            dataclasses.replace(seg, pulse_samples=np.zeros_like(seg.pulse_samples))
            for seg in rupture.segments
        ),
        crs_wkt=rupture.crs_wkt,
        hypocentre=rupture.hypocentre,
    )
    time_s, rate = rp.moment_rate(quiet, generator_rigidity(quiet))
    assert time_s.size == 0 and rate.size == 0
    assert rp.pulse_end_s(quiet) == 0.0
    np.testing.assert_array_equal(rp.slip_times(quiet, 0.1), [0.0])


def test_moment_magnitude() -> None:
    """Mw from M0 as rupture_generator converts it."""
    assert rp.moment_magnitude(10 ** (1.5 * 6.0 + 16.05) / 1e7) == pytest.approx(6.0)


def test_sw4_rigidity_is_the_nearest_node(
    fields: fake.FakeFields, rupture: rp.Rupture
) -> None:
    """Each cell takes rho Vs^2 at the node nearest its centre."""
    grid = NodeGrid(h_m=150.0, origin_m=(-2000.0, -2000.0, 0.0), shape=(60, 60, 40))
    i, j, k = np.meshgrid(*(np.arange(n) for n in grid.shape), indexing="ij")
    vs = 1000.0 + i + 100.0 * j + 10000.0 * k
    rho = np.full(grid.shape, 2.0)
    # Place the grid so it covers the fault: shift its origin under the fault.
    centres_world = np.concatenate(
        [
            expected_world_km(
                0.25
                * (
                    s.nodes_km[:-1, :-1]
                    + s.nodes_km[:-1, 1:]
                    + s.nodes_km[1:, 1:]
                    + s.nodes_km[1:, :-1]
                ),
                fields.crs_wkt,
                FAKE_GEOREF,
            ).reshape(-1, 3)
            for s in fields.segments
        ]
    )
    sw4_min = np.array([centres_world[:, 1].min(), centres_world[:, 0].min()]) * 1e3
    grid = NodeGrid(
        h_m=150.0,
        origin_m=(sw4_min[0] - 1000.0, sw4_min[1] - 1000.0, 0.0),
        shape=grid.shape,
    )
    for seg, written in zip(rupture.segments, fields.segments, strict=True):
        mu = rp.rigidity_sw4(seg, vs, rho, grid, FAKE_GEOREF, rupture.crs_wkt)
        assert np.all(np.isnan(mu[~written.occupied]))
        decoded = np.sqrt(mu[written.occupied] / 2.0)
        node = np.stack(
            [
                (decoded - 1000.0) % 100.0,
                ((decoded - 1000.0) // 100.0) % 100.0,
                (decoded - 1000.0) // 10000.0,
            ],
            axis=-1,
        )
        node_sw4 = np.asarray(grid.origin_m) + node * grid.h_m
        centres = expected_world_km(
            0.25
            * (
                written.nodes_km[:-1, :-1]
                + written.nodes_km[:-1, 1:]
                + written.nodes_km[1:, 1:]
                + written.nodes_km[1:, :-1]
            ),
            fields.crs_wkt,
            FAKE_GEOREF,
        )[written.occupied]
        centre_sw4 = (
            np.stack([centres[:, 1], centres[:, 0], -centres[:, 2]], axis=-1) * 1e3
        )
        assert np.all(np.abs(node_sw4 - centre_sw4) <= grid.h_m / 2 + 1e-6)


def test_sw4_rigidity_refuses_bad_material(rupture: rp.Rupture) -> None:
    """Wrong shapes, or a fault outside the grid, are errors."""
    grid = NodeGrid(h_m=100.0, origin_m=(0.0, 0.0, 0.0), shape=(3, 3, 3))
    seg = rupture.segments[0]
    with pytest.raises(ValueError, match="not the grid"):
        rp.rigidity_sw4(
            seg,
            np.ones((2, 2, 2)),
            np.ones((3, 3, 3)),
            grid,
            FAKE_GEOREF,
            rupture.crs_wkt,
        )
    with pytest.raises(ValueError, match="outside the material grid"):
        rp.rigidity_sw4(
            seg,
            np.ones((3, 3, 3)),
            np.ones((3, 3, 3)),
            grid,
            FAKE_GEOREF,
            rupture.crs_wkt,
        )


# --------------------------------------------------------------------------
# Prefilter
# --------------------------------------------------------------------------


@pytest.fixture
def smooth_rate() -> tuple[NDArray, NDArray]:
    """A moment-rate-like signal on a 5 ms grid starting off zero."""
    time_s = 0.4 + np.arange(1400) * 0.005
    rate = np.exp(-(((time_s - 2.5) / 0.6) ** 2)) * 1e17 + np.where(
        (time_s > 4.0) & (time_s < 4.3), 3e16, 0.0
    )
    return time_s, rate


def test_prefilter_precursor_matches_sw4() -> None:
    """SW4 logged ``Filter precursor = 8.934418e+00`` for this case's filter."""
    assert rp.prefilter_precursor_s(0.558235, 4, 0.025) == pytest.approx(
        8.934418, rel=1e-6
    )
    # Odd orders include the real pole, which decays fastest.
    assert rp.prefilter_precursor_s(1.0, 3, 0.01) > 0


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("passes", [1, 2])
def test_prefilter_is_sw4s_filter(
    smooth_rate: tuple[NDArray, NDArray], order: int, passes: int
) -> None:
    """The wrapper is `sw4.filter`'s replica of SW4 (tested there against a
    transcription of Filter.C), padded only for two passes."""
    time_s, rate = smooth_rate
    filtered_time, filtered = rp.prefilter_moment_rate(
        time_s, rate, fc_hz=0.558235, order=order, passes=passes
    )
    spec = PrefilterSpec(None, 0.558235, order, passes, "lowpass")
    expected_time, expected = sw4_filter.prefilter_moment_rate(time_s, rate, spec)
    np.testing.assert_array_equal(filtered, expected)
    np.testing.assert_array_equal(filtered_time, expected_time)
    pad = (
        math.ceil(rp.prefilter_precursor_s(0.558235, order, 0.005) / 0.005)
        if passes == 2
        else 0
    )
    assert filtered.size == rate.size + 2 * pad
    np.testing.assert_allclose(filtered_time[pad : pad + time_s.size], time_s)
    np.testing.assert_allclose(np.diff(filtered_time), 0.005)
    # A zero-phase two-pass filter keeps the integral, and so the moment.
    if passes == 2:
        assert filtered.sum() == pytest.approx(rate.sum(), rel=1e-3)


def test_prefilter_is_not_sosfiltfilts_default(
    smooth_rate: tuple[NDArray, NDArray],
) -> None:
    """Odd-extension padding (sosfiltfilt's default) gives another answer at the start."""
    time_s, rate = smooth_rate
    _, filtered = rp.prefilter_moment_rate(time_s, rate, fc_hz=0.558235, order=4)
    pad = (filtered.size - rate.size) // 2
    sos = scipy.signal.butter(4, 0.558235, fs=200.0, output="sos")
    default = scipy.signal.sosfiltfilt(sos, rate)
    assert np.abs(filtered[pad : pad + rate.size] - default).max() > 1e-3 * rate.max()


def test_prefilter_at_the_solver_step(smooth_rate: tuple[NDArray, NDArray]) -> None:
    """Filtering at the solver's 25 ms keeps the moment and agrees with 5 ms."""
    time_s, rate = smooth_rate
    fine_time, fine = rp.prefilter_moment_rate(time_s, rate, fc_hz=0.558235, order=4)
    coarse_time, coarse = rp.prefilter_moment_rate(
        time_s, rate, fc_hz=0.558235, order=4, filter_dt_s=0.025
    )
    np.testing.assert_allclose(np.diff(coarse_time), 0.005)
    assert coarse_time[0] / 0.005 == pytest.approx(round(coarse_time[0] / 0.005))
    assert coarse.sum() == pytest.approx(rate.sum(), rel=1e-3)
    on_fine = np.interp(fine_time, coarse_time, coarse, left=0.0, right=0.0)
    assert np.abs(on_fine - fine).max() < 2e-3 * fine.max()


def test_prefilter_refuses_bad_input() -> None:
    """Too short a signal, or passes other than 1 and 2."""
    with pytest.raises(ValueError, match="two samples"):
        rp.prefilter_moment_rate(np.array([0.0]), np.array([1.0]), fc_hz=1.0, order=2)
    with pytest.raises(ValueError, match="passes"):
        rp.prefilter_moment_rate(
            np.arange(4.0), np.ones(4), fc_hz=0.1, order=2, passes=3
        )


# --------------------------------------------------------------------------
# Hypocentre
# --------------------------------------------------------------------------


def test_hypocentre_methods_agree(fields: fake.FakeFields, rupture: rp.Rupture) -> None:
    """The recorded point and the earliest cell agree within one cell."""
    chart = rp.hypocentre_world_km(rupture, FAKE_GEOREF, method="chart")
    onset = rp.hypocentre_world_km(rupture, FAKE_GEOREF, method="onset")
    np.testing.assert_allclose(
        chart,
        expected_world_km(fields.hypocentre_km, fields.crs_wkt, FAKE_GEOREF),
        atol=1e-9,
    )
    nodes = fields.segments[0].nodes_km
    cell_diagonal = float(np.linalg.norm(nodes[1, 1] - nodes[0, 0]))
    assert np.linalg.norm(chart - onset) <= cell_diagonal
    np.testing.assert_array_equal(rp.hypocentre_world_km(rupture, FAKE_GEOREF), chart)
    assert rp.first_cell(rupture) == ("alpha", (2, 1))
    assert rp.hypocentre_segment(rupture) == "alpha"
    vertices, triangles, _ = rp.segment_quads(
        rupture.segments[0], FAKE_GEOREF, rupture.crs_wkt
    )
    assert distance_to_mesh(chart, vertices, triangles) < 1e-5


def test_hypocentre_without_a_record(tmp_path: Path) -> None:
    """Without a recorded hypocentre, auto takes the earliest cell."""
    fields = fake.write_fake_fields(tmp_path / "nohyp.h5", hypocentre=False)
    rupture = rp.read_rupture(fields.path)
    assert rupture.hypocentre is None
    np.testing.assert_array_equal(
        rp.hypocentre_world_km(rupture, FAKE_GEOREF),
        rp.hypocentre_world_km(rupture, FAKE_GEOREF, method="onset"),
    )
    assert rp.hypocentre_segment(rupture) == "alpha"
    with pytest.raises(ValueError, match="no hypocentre"):
        rp.hypocentre_world_km(rupture, FAKE_GEOREF, method="chart")


# --------------------------------------------------------------------------
# Isochrones
# --------------------------------------------------------------------------


def flat_quads(shape: tuple[int, int]) -> tuple[NDArray, NDArray]:
    """Unit quads on z = -1, cell (a, b) centred at (b + 0.5, -(a + 0.5))."""
    cell_ij = np.argwhere(np.ones(shape, dtype=bool))
    a, b = cell_ij[:, 0], cell_ij[:, 1]
    corners = np.stack(
        [
            np.stack([b, -a, -np.ones_like(a)], -1),
            np.stack([b + 1, -a, -np.ones_like(a)], -1),
            np.stack([b + 1, -a - 1, -np.ones_like(a)], -1),
            np.stack([b, -a - 1, -np.ones_like(a)], -1),
        ],
        axis=1,
    ).astype(np.float32)
    return corners.reshape(-1, 3), cell_ij


def test_contour_levels() -> None:
    """Round levels as rupture_generator chooses them."""
    np.testing.assert_allclose(rp.contour_levels(0.0, 6.933), [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(
        rp.contour_levels(0.3, 2.0), [0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
    )
    np.testing.assert_allclose(rp.contour_levels(1.0, 3.5, target=3), [2.0, 3.0])
    assert rp.contour_levels(1.0, 1.0).size == 0
    assert rp.contour_levels(0.0, math.nan).size == 0
    assert rp.contour_levels(0.0, 1e6).size > 0


def test_isochrones_of_a_linear_field() -> None:
    """A field linear along strike contours to straight lines down dip."""
    shape = (5, 8)
    vertices, cell_ij = flat_quads(shape)
    onset = 0.3 * cell_ij[:, 1] + 0.01
    levels, lines = rp.isochrones(vertices, cell_ij, onset, shape, np.array([1.0, 1.5]))
    np.testing.assert_array_equal(levels, [1.0, 1.5])
    for level, line in zip(levels, lines, strict=True):
        assert line.dtype == np.float32 and line.shape == (shape[0], 3)
        np.testing.assert_allclose(line[:, 0], (level - 0.01) / 0.3 + 0.5, atol=1e-5)
        np.testing.assert_allclose(
            np.sort(line[:, 1]), -(np.arange(shape[0]) + 0.5)[::-1]
        )
        np.testing.assert_allclose(line[:, 2], -1.0)


def test_isochrones_break_at_holes_and_close_loops() -> None:
    """An unoccupied cell splits a line; a radial field gives a closed loop."""
    shape = (5, 8)
    vertices, cell_ij = flat_quads(shape)
    keep = ~((cell_ij[:, 0] == 2) & (cell_ij[:, 1] == 3))
    onset = 0.3 * cell_ij[:, 1]
    levels, lines = rp.isochrones(
        vertices.reshape(-1, 4, 3)[keep].reshape(-1, 3),
        cell_ij[keep],
        onset[keep],
        shape,
        np.array([1.0]),
    )
    assert levels.tolist() == [1.0, 1.0]
    assert sorted(len(line) for line in lines) == [2, 2]

    shape = (9, 9)
    vertices, cell_ij = flat_quads(shape)
    onset = np.hypot(cell_ij[:, 0] - 4.0, cell_ij[:, 1] - 4.0)
    levels, lines = rp.isochrones(vertices, cell_ij, onset, shape, np.array([2.5]))
    assert len(lines) == 1
    np.testing.assert_array_equal(lines[0][0], lines[0][-1])
    radius = np.hypot(lines[0][:, 0] - 4.5, lines[0][:, 1] + 4.5)
    assert np.all((radius > 2.0) & (radius < 2.6))


def test_isochrones_of_a_single_row() -> None:
    """A segment one cell deep has no square to contour."""
    vertices, cell_ij = flat_quads((1, 4))
    levels, lines = rp.isochrones(
        vertices, cell_ij, np.arange(4.0), (1, 4), np.array([1.5])
    )
    assert levels.size == 0 and lines == []


def test_isochrones_lie_on_the_fault(rupture: rp.Rupture) -> None:
    """On the fake fault, isochrone vertices lie on the (planar) segment."""
    seg = rupture.segment("alpha")
    vertices, triangles, cell_ij = rp.segment_quads(seg, FAKE_GEOREF, rupture.crs_wkt)
    onset = seg.onset_s[seg.occupied]
    levels, lines = rp.isochrones(
        vertices,
        cell_ij,
        onset,
        seg.shape,
        rp.contour_levels(float(onset.min()), float(onset.max())),
    )
    assert levels.size and len(lines) == levels.size
    for line in lines:
        for point in line.astype(np.float64):
            assert distance_to_mesh(point, vertices, triangles) < 1e-4


# --------------------------------------------------------------------------
# Products
# --------------------------------------------------------------------------


def test_rupture_products(fields: fake.FakeFields, rupture: rp.Rupture) -> None:
    """Everything the store's /rupture holds, with format.py's dtypes and keys."""
    sw4_mu = {name: 1.1 * mu for name, mu in generator_rigidity(rupture).items()}
    products = rp.rupture_products(
        rupture,
        FAKE_GEOREF,
        frame_dt_s=0.1,
        sw4_rigidity=sw4_mu,
        prefilter=CASE_PREFILTER,
    )
    assert list(products.segments) == ["alpha", "beta"]
    assert set(products.moment_rate) == set(fmt.MOMENT_RATE_CURVES)
    assert set(products.m0_nm) == {"generator", "sw4"}
    assert products.m0_nm["sw4"] == pytest.approx(1.1 * products.m0_nm["generator"])
    assert products.m0_nm["generator"] == pytest.approx(slip_moment(fields), rel=1e-12)
    nm = products.moment_time_s.size
    assert all(curve.shape == (nm,) for curve in products.moment_rate.values())
    np.testing.assert_allclose(np.diff(products.moment_time_s), rupture.dt_s)
    dt = rupture.dt_s
    for key, m0 in (
        ("generator", pulse_moment(fields)),
        ("sw4_mu", 1.1 * pulse_moment(fields)),
    ):
        assert products.moment_rate[key].sum() * dt == pytest.approx(m0, rel=1e-9)
    assert products.moment_rate["sw4_mu_prefiltered"].sum() * dt == pytest.approx(
        products.m0_nm["sw4"], rel=1e-3
    )
    # The unfiltered curves sit where moment_rate put them, zero-padded.
    time_s, rate = rp.moment_rate(rupture, generator_rigidity(rupture))
    start = round((time_s[0] - products.moment_time_s[0]) / dt)
    np.testing.assert_array_equal(
        products.moment_rate["generator"][start : start + rate.size], rate
    )
    assert products.moment_time_s[0] < -8.0  # the prefilter's precursor
    np.testing.assert_allclose(products.slip_time_s, rp.slip_times(rupture, 0.1))
    slip_max = max(float(np.nanmax(seg.slip_m)) for seg in fields.segments)
    assert products.slip_max_m == slip_max
    np.testing.assert_array_equal(
        products.hypocentre_km, rp.hypocentre_world_km(rupture, FAKE_GEOREF)
    )
    for name, quads in products.segments.items():
        written = next(seg for seg in fields.segments if seg.name == name)
        count = int(written.occupied.sum())
        assert quads.slip_m.shape == (products.slip_time_s.size, count)
        assert quads.slip_m.dtype == np.float32
        assert quads.final_slip_m.dtype == np.float32
        assert quads.onset_s.dtype == np.float32
        np.testing.assert_allclose(
            quads.final_slip_m, written.slip_m[written.occupied], rtol=1e-6
        )
        np.testing.assert_allclose(
            quads.onset_s, written.onset_s[written.occupied], rtol=1e-6
        )
        assert quads.slip_m.max() <= products.slip_max_m * (1 + 1e-3)
        levels, lines = products.isochrones[name]
        assert levels.dtype == np.float64 and len(lines) == levels.size


def test_rupture_products_without_sw4(rupture: rp.Rupture) -> None:
    """Without SW4's material there is only the generator curve and moment."""
    products = rp.rupture_products(
        rupture, FAKE_GEOREF, frame_dt_s=0.1, prefilter=CASE_PREFILTER
    )
    assert set(products.moment_rate) == {"generator"}
    assert set(products.m0_nm) == {"generator"}


def test_rupture_products_with_a_bandpass(rupture: rp.Rupture) -> None:
    """A bandpass prefilter is SW4's, on the shared grid; it removes the DC
    part, so the prefiltered curve carries next to no net moment."""
    bandpass = Prefilter(fc2_hz=1.0, order=2, passes=2, kind="bandpass", fc1_hz=0.1)
    rigidity = generator_rigidity(rupture)
    products = rp.rupture_products(
        rupture,
        FAKE_GEOREF,
        frame_dt_s=0.1,
        sw4_rigidity=rigidity,
        prefilter=bandpass,
    )
    time_s, rate = rp.moment_rate(rupture, rigidity)
    spec = PrefilterSpec(0.1, 1.0, 2, 2, "bandpass")
    expected_time, expected = sw4_filter.prefilter_moment_rate(time_s, rate, spec)
    dt = rupture.dt_s
    start = round((expected_time[0] - products.moment_time_s[0]) / dt)
    curve = products.moment_rate["sw4_mu_prefiltered"]
    np.testing.assert_array_equal(curve[start : start + expected.size], expected)
    assert abs(curve.sum()) < 1e-3 * rate.sum()


def test_rupture_products_refuse_an_unknown_prefilter(rupture: rp.Rupture) -> None:
    """A prefilter type SW4 does not have is refused."""
    highpass = Prefilter(fc2_hz=1.0, order=2, passes=2, kind="highpass")
    with pytest.raises(ValueError, match="lowpass or bandpass"):
        rp.rupture_products(
            rupture,
            FAKE_GEOREF,
            frame_dt_s=0.1,
            sw4_rigidity=generator_rigidity(rupture),
            prefilter=highpass,
        )


def test_recorded_magnitude_absent(rupture: rp.Rupture) -> None:
    """No record, or no single magnitude, reads as None."""
    assert (
        rp.Rupture(rupture.segments, rupture.crs_wkt, None).recorded_magnitude() is None
    )
    per_fault = rp.Rupture(
        rupture.segments, rupture.crs_wkt, None, run_record="[source]\n"
    )
    assert per_fault.recorded_magnitude() is None


# --------------------------------------------------------------------------
# The real case (skips without sw4_case)
# --------------------------------------------------------------------------


def case_georef() -> Sw4Georef:
    """The georeference from the case's ``grid`` command."""
    for line in CASE_INPUT.read_text().splitlines():
        words = line.split("#")[0].split()
        if words and words[0] == "grid":
            return Sw4Georef.from_grid_command(
                dict(word.split("=", 1) for word in words[1:])
            )
    raise AssertionError("no grid command")


def read_volimage_top_patch(path: Path) -> tuple[float, float, NDArray]:
    """The last (top) patch of an SW4 ``.3Dimg`` (sw4_case/README.md A.2)."""
    data = path.read_bytes()
    precision, patches = struct.unpack_from("<ii", data, 0)
    offset, headers = 61, []
    for _ in range(patches):
        h, zmin = struct.unpack_from("<dd", data, offset)
        dims = struct.unpack_from("<6i", data, offset + 16)
        headers.append((h, zmin, dims[1], dims[3], dims[5]))
        offset += 40
    dtype = np.dtype(np.float32 if precision == 4 else np.float64)
    for h, zmin, ni, nj, nk in headers:
        values = np.frombuffer(data, dtype, ni * nj * nk, offset)
        offset += values.nbytes
    return h, zmin, values.reshape(nk, nj, ni).transpose(2, 1, 0)


needs_case = pytest.mark.skipif(
    not (REAL_FIELDS.exists() and CASE_INPUT.exists()), reason="sw4_case inputs absent"
)


@pytest.fixture(scope="module")
def real() -> rp.Rupture:
    """The case's fields file."""
    return rp.read_rupture(REAL_FIELDS)


@needs_case
def test_real_file(real: rp.Rupture) -> None:
    """Cells, onset range, moment and magnitude of the case's rupture."""
    (seg,) = real.segments
    assert seg.shape == (77, 100) and int(seg.occupied.sum()) == 7700
    onset = seg.onset_s[seg.occupied]
    assert float(onset.min()) == pytest.approx(0.0, abs=1e-9)
    assert float(onset.max()) == pytest.approx(6.933, abs=1e-3)
    rigidity = generator_rigidity(real)
    m0 = rp.seismic_moment(real, rigidity)
    recorded = real.recorded_magnitude()
    assert recorded is not None
    assert rp.moment_magnitude(m0) == pytest.approx(recorded, abs=0.005)
    _, rate = rp.moment_rate(real, rigidity)
    pulses = sum(
        float(
            np.sum(
                (rigidity[s.name] * s.area_km2 * 1e6)[s.occupied]
                * np.array(
                    [
                        np.sum(s.slip_rate_m_s[o : o + n], dtype=np.float64)
                        for o, n in zip(
                            s.pulse_offset[s.occupied],
                            s.pulse_samples[s.occupied],
                            strict=True,
                        )
                    ]
                )
                * real.dt_s
            )
        )
        for s in real.segments
    )
    assert rate.sum() * real.dt_s == pytest.approx(pulses, rel=1e-9)
    assert rate.sum() * real.dt_s == pytest.approx(m0, rel=1e-3)


@needs_case
def test_real_slip_history(real: rp.Rupture) -> None:
    """Final frame equals slip_m, history monotone."""
    (seg,) = real.segments
    slip = rp.slip_so_far(seg, rp.slip_times(real, 0.1))
    assert np.all(np.diff(slip, axis=0) >= 0)
    np.testing.assert_allclose(slip[-1], seg.slip_m[seg.occupied], rtol=1e-3, atol=1e-6)


@needs_case
def test_real_hypocentre_on_mesh(real: rp.Rupture) -> None:
    """Both hypocentres agree within a cell, and the recorded one is on the mesh."""
    georef = case_georef()
    chart = rp.hypocentre_world_km(real, georef, method="chart")
    onset = rp.hypocentre_world_km(real, georef, method="onset")
    (seg,) = real.segments
    nodes = rp.segment_nodes_world_km(seg, georef, real.crs_wkt)
    diagonal = float(np.linalg.norm(nodes[1:, 1:] - nodes[:-1, :-1], axis=-1).max())
    assert np.linalg.norm(chart - onset) <= diagonal
    vertices, triangles, _ = rp.segment_quads(seg, georef, real.crs_wkt)
    assert distance_to_mesh(chart, vertices, triangles) < 1e-3
    assert chart[2] < 0


@needs_case
@pytest.mark.skipif(
    not Path(str(MATERIAL).format(mode="s")).exists(), reason="sw4_case material absent"
)
def test_real_sw4_moment_against_the_log(real: rp.Rupture) -> None:
    """T3: M0 with SW4's nearest-node rigidity is within 2% of SW4's log."""
    h, zmin, vs = read_volimage_top_patch(Path(str(MATERIAL).format(mode="s")))
    _, _, rho = read_volimage_top_patch(Path(str(MATERIAL).format(mode="rho")))
    grid = NodeGrid(h_m=h, origin_m=(0.0, 0.0, zmin), shape=vs.shape)
    georef = case_georef()
    sw4 = {
        seg.name: rp.rigidity_sw4(seg, vs, rho, grid, georef, real.crs_wkt)
        for seg in real.segments
    }
    assert rp.seismic_moment(real, sw4) == pytest.approx(SW4_LOG_M0_NM, rel=0.02)
    products = rp.rupture_products(
        real, georef, frame_dt_s=0.1, sw4_rigidity=sw4, prefilter=CASE_PREFILTER
    )
    for key in ("sw4_mu", "sw4_mu_prefiltered"):
        integral = products.moment_rate[key].sum() * real.dt_s
        assert integral == pytest.approx(products.m0_nm["sw4"], rel=1e-3)


# --------------------------------------------------------------------------
# Against rupture_generator itself (skips without it)
# --------------------------------------------------------------------------

GENERATOR_SCRIPT = """
import sys
import numpy as np
from rupture_generator.cli import main
from rupture_generator.formats.fields import read_fields, read_points

config, fields, summary = sys.argv[1:4]
assert main([config, fields]) == 0
points = read_points(fields)
drawn = read_fields(fields)
integral = np.concatenate([[0.0], np.cumsum(points.pulses_m_s, dtype=np.float64)])
offsets = points.pulse_offsets
pulse_slip = (integral[offsets[1:]] - integral[offsets[:-1]]) * points.dt_s
np.savez(
    summary,
    names=np.array(list(drawn)),
    occupied=np.array([drawn[name].geometry.occupied.sum() for name in drawn]),
    moment_slip=np.sum(points.rigidity_pa * points.area_m2 * points.slip_m),
    moment_pulses=np.sum(points.rigidity_pa * points.area_m2 * pulse_slip),
    onset=np.sort(points.onset_s),
    slip=np.sort(points.slip_m),
    hypocentre=np.array(points.hypocentre),
)
"""


@pytest.fixture(scope="session")
def generated(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, NDArray]]:
    """A two-fault rupture drawn by rupture_generator in its own environment."""
    uv = shutil.which("uv")
    example = GENERATOR / "examples" / "two_faults.toml"
    if uv is None or not example.exists():
        pytest.skip("rupture_generator or uv unavailable")
    directory = tmp_path_factory.mktemp("generator")
    config = directory / "two_faults.toml"
    config.write_text(
        example.read_text()
        .replace(
            '"two_faults.geojson"', f'"{GENERATOR / "examples" / "two_faults.geojson"}"'
        )
        .replace("spacing_km = 0.1", "spacing_km = 1.0")
    )
    fields, summary = directory / "two_faults.h5", directory / "summary.npz"
    environment = {
        key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"
    }
    try:
        subprocess.run(
            [
                uv,
                "run",
                "--no-sync",
                "python",
                "-c",
                GENERATOR_SCRIPT,
                str(config),
                str(fields),
                str(summary),
            ],
            cwd=GENERATOR,
            env=environment,
            check=True,
            capture_output=True,
            timeout=600,
        )
    except (OSError, subprocess.SubprocessError) as error:
        pytest.skip(f"rupture_generator could not draw a rupture: {error}")
    with np.load(summary) as data:
        return fields, {key: data[key] for key in data.files}


def test_reads_what_the_generator_writes(
    generated: tuple[Path, dict[str, NDArray]],
) -> None:
    """The reader agrees with rupture_generator's own reader on a fresh draw."""
    path, expected = generated
    rupture = rp.read_rupture(path)
    assert [seg.name for seg in rupture.segments] == expected["names"].tolist()
    assert [int(seg.occupied.sum()) for seg in rupture.segments] == expected[
        "occupied"
    ].tolist()
    onset = np.sort(
        np.concatenate([seg.onset_s[seg.occupied] for seg in rupture.segments])
    )
    slip = np.sort(
        np.concatenate([seg.slip_m[seg.occupied] for seg in rupture.segments])
    )
    # read_points gives the SRF's values, which an SRF holds in single precision.
    np.testing.assert_allclose(onset, expected["onset"], rtol=1e-6, atol=1e-6)
    # A cell slipping too little for a pulse keeps its slip in the fields file but
    # records none in the SRF (this draw has one, of 7e-5 m).
    np.testing.assert_allclose(slip, expected["slip"], rtol=1e-6, atol=1e-4)
    rigidity = generator_rigidity(rupture)
    assert rp.seismic_moment(rupture, rigidity) == pytest.approx(
        float(expected["moment_slip"]), rel=1e-6
    )
    _, rate = rp.moment_rate(rupture, rigidity)
    assert rate.sum() * rupture.dt_s == pytest.approx(
        float(expected["moment_pulses"]), rel=1e-6
    )
    east, north, depth = rp.hypocentre_on_chart_km(rupture)
    to_lon_lat = pyproj.Transformer.from_crs(
        pyproj.CRS.from_wkt(rupture.crs_wkt), "EPSG:4326", always_xy=True
    )
    lon, lat = to_lon_lat.transform(east * 1e3, north * 1e3)
    np.testing.assert_allclose([lon, lat], expected["hypocentre"][:2], atol=1e-9)
    assert depth == pytest.approx(float(expected["hypocentre"][2]), abs=1e-9)
    # Quads and slip history work on a multi-plane segment with a cell that has no pulse.
    for seg in rupture.segments:
        vertices, triangles, cell_ij = rp.segment_quads(
            seg, FAKE_GEOREF, rupture.crs_wkt
        )
        assert vertices.shape[0] == 4 * cell_ij.shape[0] == 2 * triangles.shape[0]
        slip_history = rp.slip_so_far(seg, rp.slip_times(rupture, 0.1))
        assert np.all(np.diff(slip_history, axis=0) >= 0)
        np.testing.assert_allclose(
            slip_history[-1],
            seg.slip_m[seg.occupied],
            rtol=1e-3,
            atol=1e-3 * seg.slip_m.max(),
        )
