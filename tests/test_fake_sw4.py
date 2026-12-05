"""The fake SW4 case has SW4's on-disk layout and holds the analytic fields.

These tests read the fake files with raw h5py, struct and numpy only, never
with `sim_vis_3d.sw4`, so the fixtures stay an independent oracle for the
readers. The expected layout is SW4's (``ESSI3D.C``, ``ESSI3DHDF5.C``,
``Image3D.C``, ``TimeSeries.C``) as checked against the real run in
``sw4_case/output``.
"""

import math
import shlex
import struct
from collections.abc import Callable

import analytic
import fake_sw4
import h5py
import hdf5plugin  # noqa: F401  (registers the ZFP filter)
import numpy as np
import pytest

HEADER = {
    "ESSI xyz grid spacing": [analytic.H_M],
    "ESSI xyz origin": list(analytic.ORIGIN_M),
    "Grid azimuth": [analytic.AZIMUTH_DEG],
    "Grid lon-lat origin": list(analytic.LON_LAT),
    "time start": [analytic.SOLVER_DT_S],
    "timestep": [analytic.SOLVER_DT_S],
}
"""The six header datasets SW4 writes, with the fake case's values."""

SAMPLE_NODES = [(0, 0, 0), (39, 35, 19), (10, 25, 0), (31, 7, 12), (5, 30, 17)]
"""Nodes (i, j, k) at which values are checked, including opposite corners."""

FakeFactory = Callable[..., fake_sw4.FakeCase]


def test_dimensions_are_distinct() -> None:
    """Every axis has its own length and the azimuth is not a symmetry."""
    lengths = [analytic.NT, analytic.NI, analytic.NJ, analytic.NK]
    assert len(set(lengths)) == 4
    assert analytic.AZIMUTH_DEG % 90 != 0
    assert analytic.T_END_S == pytest.approx(analytic.frame_times()[-1])
    assert analytic.N_STEPS % analytic.DUMP_INTERVAL == 0


@pytest.mark.parametrize("zfp", [None, "accuracy", "reversible"])
def test_ssi_layout(make_fake_case: FakeFactory, zfp: str | None) -> None:
    """Root datasets, names, dtypes, shapes, chunks and filters are SW4's."""
    case = make_fake_case(zfp=zfp)
    with h5py.File(case.ssi_path, "r") as handle:
        assert dict(handle.attrs) == {}
        assert set(handle) == set(HEADER) | set(fake_sw4.VEL_DATASETS)
        for name, value in HEADER.items():
            dataset = handle[name]
            assert dataset.dtype == np.dtype("<f8")
            np.testing.assert_array_equal(dataset[()], value)
        for name in fake_sw4.VEL_DATASETS:
            dataset = handle[name]
            assert dict(dataset.attrs) == {}
            assert dataset.dtype == np.dtype("<f4")
            assert dataset.shape == (analytic.NT, analytic.NI, analytic.NJ, analytic.NK)
            plist = dataset.id.get_create_plist()
            filters = [plist.get_filter(n)[0] for n in range(plist.get_nfilters())]
            if zfp is None:
                assert dataset.chunks is None
                assert plist.get_layout() == h5py.h5d.CONTIGUOUS
                assert filters == []
            else:
                # 101 nodes split over 2 ranks along x: 1-50 and 51-101, so the
                # box 31-70 gives windows of 20 and 20 -> 20. Along y over 3
                # ranks: 1-34, 35-67, 68-101, windows 4, 32, 0 -> 32. All of k,
                # and bufferInterval = 10 frames.
                assert dataset.chunks == (10, 20, 32, 20)
                assert filters == [32013]


def test_ssi_double_precision_and_topography(make_fake_case: FakeFactory) -> None:
    """precision=8 writes float64, and topography adds ``z coordinates``."""
    case = make_fake_case(zfp="reversible", topography=True, precision=8)
    with h5py.File(case.ssi_path, "r") as handle:
        assert handle["vel_0 ijk layout"].dtype == np.dtype("<f8")
        z = handle["z coordinates"]
        assert z.shape == (analytic.NI, analytic.NJ, analytic.NK)
        assert z.dtype == np.dtype("<f8")
        x, y, _ = analytic.node_xyz(*np.indices(z.shape))
        k = np.indices(z.shape)[2]
        nk_top = round(analytic.REFINEMENT_Z_M / analytic.H_M) + 1
        np.testing.assert_allclose(z[()], analytic.curvilinear_z(x, y, k, nk_top))
        assert z[()].min() < -250  # the hill rises above sea level
        # The field is evaluated at the curvilinear nodes.
        i, j, kk = 20, 15, 3
        expected = analytic.velocity(
            analytic.frame_times(), x[i, j, kk], y[i, j, kk], z[i, j, kk]
        )
        np.testing.assert_array_equal(
            handle["vel_2 ijk layout"][:, i, j, kk], expected[:, 2]
        )


@pytest.mark.parametrize(("zfp", "atol"), [(None, 0.0), ("accuracy", 1e-6)])
def test_ssi_values_are_analytic(
    make_fake_case: FakeFactory, zfp: str | None, atol: float
) -> None:
    """Frame n of ``vel_c`` at node (i, j, k) is the velocity at t_n, x_i, y_j, z_k."""
    case = make_fake_case(zfp=zfp)
    times = (np.arange(analytic.NT) + 1) * 4 * 0.025
    with h5py.File(case.ssi_path, "r") as handle:
        for i, j, k in SAMPLE_NODES:
            x, y, z = 6000.0 + 200.0 * i, 6000.0 + 200.0 * j, 200.0 * k
            expected = analytic.velocity(times, x, y, z)
            for c, name in enumerate(fake_sw4.VEL_DATASETS):
                np.testing.assert_allclose(
                    handle[name][:, i, j, k],
                    expected[:, c],
                    rtol=1e-6,
                    atol=atol + 1e-9,
                )


def test_step_case_holds_displacement(make_fake_case: FakeFactory) -> None:
    """A step-like point source writes the step field, which keeps its offset."""
    case = make_fake_case(source="point_step")
    with h5py.File(case.ssi_path, "r") as handle:
        surface = handle["vel_0 ijk layout"][:, :, :, 0]
    final = surface[-1]
    np.testing.assert_allclose(final, analytic.AMPLITUDE_M_S[0], rtol=1e-4)
    assert np.abs(surface[0]).max() < 0.01 * analytic.AMPLITUDE_M_S[0]


def test_velocity_field_has_the_v1_pattern(fake_case: fake_sw4.FakeCase) -> None:
    """The plane wave dies out but its integral keeps an offset (DESIGN.md §5.1 V1)."""
    with h5py.File(fake_case.ssi_path, "r") as handle:
        u = handle["vel_0 ijk layout"][:, :, :, 0].astype(np.float64)
    integral = np.cumsum(u, axis=0) * analytic.FRAME_DT_S
    r_end = np.abs(u[-1]) / np.abs(u).max(axis=0)
    r_int = np.abs(integral[-1]) / np.abs(integral).max(axis=0)
    assert np.median(r_end) < 0.1
    assert np.median(r_int) > 0.2


def test_displacement_is_the_integral_of_velocity() -> None:
    """`analytic.displacement` is the exact integral of `analytic.velocity`."""
    t = np.linspace(0.0, analytic.T_END_S, 60001)
    v = analytic.velocity(t, 7000.0, 9000.0, 500.0)
    trapezoid = np.concatenate(
        [
            np.zeros((1, 3)),
            np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t)[:, None], axis=0),
        ]
    )
    np.testing.assert_allclose(
        analytic.displacement(t, 7000.0, 9000.0, 500.0), trapezoid, atol=1e-11
    )


def _read_volimage_raw(path: str) -> tuple[tuple, list[tuple], bytes, int]:
    """Parse a volimage header by hand, per README A.2."""
    with open(path, "rb") as handle:
        raw = handle.read()
    header = struct.unpack("<iidid ii25s", raw[:61])
    patches = []
    offset = 61
    for _ in range(header[1]):
        patches.append(struct.unpack("<dd6i", raw[offset : offset + 40]))
        offset += 40
    return header, patches, raw, offset


@pytest.mark.parametrize(
    ("options", "shapes"),
    [
        ({}, [(200.0, 0.0, 101, 101, 51)]),
        ({"patches": 2}, [(400.0, 4000.0, 51, 51, 16), (200.0, 0.0, 101, 101, 21)]),
        (
            {"topography": True, "zfp": "reversible"},
            [(400.0, 4000.0, 51, 51, 16), (200.0, None, 101, 101, 21)],
        ),
    ],
)
def test_volimage_layout(
    make_fake_case: FakeFactory, options: dict, shapes: list[tuple]
) -> None:
    """Header, patch records, i-fastest data and curvilinear z are SW4's."""
    case = make_fake_case(**options)
    path = case.volimages["s"]
    assert path.name == "material.cycle=000.s.3Dimg"
    header, patches, raw, offset = _read_volimage_raw(str(path))
    prec, npatch, time, plane, coord, mode, gridinfo, _ = header
    assert (prec, npatch, time, plane, coord, mode) == (
        4,
        len(shapes),
        0.0,
        -1,
        -1.0,
        8,
    )
    assert gridinfo == int(options.get("topography", False))
    for (h, zmin, *dims), (eh, ezmin, ni, nj, nk) in zip(patches, shapes, strict=True):
        assert h == eh
        if ezmin is not None:
            assert zmin == ezmin
        assert dims == [1, ni, 1, nj, 1, nk]
    sizes = [ni * nj * nk for _, _, ni, nj, nk in shapes]
    z_size = sizes[-1] if gridinfo else 0
    assert len(raw) == offset + 4 * (sum(sizes) + z_size)
    # The top (last) patch: values with i fastest.
    start = offset + 4 * sum(sizes[:-1])
    _, _, ni, nj, nk = shapes[-1]
    top = (
        np.frombuffer(raw, "<f4", sizes[-1], start)
        .reshape(nk, nj, ni)
        .transpose(2, 1, 0)
    )
    i, j, k = 7, 60, 9
    if gridinfo:
        z_all = np.frombuffer(raw, "<f4", z_size, start + 4 * sizes[-1])
        z = z_all.reshape(nk, nj, ni).transpose(2, 1, 0)[i, j, k]
        assert z == pytest.approx(
            analytic.curvilinear_z(200.0 * i, 200.0 * j, k, nk), abs=1e-3
        )
    else:
        z = 200.0 * k
    assert top[i, j, k] == pytest.approx(analytic.vs(200.0 * i, 200.0 * j, z), rel=1e-6)
    if len(shapes) == 2:
        coarse = (
            np.frombuffer(raw, "<f4", sizes[0], offset)
            .reshape(16, 51, 51)
            .transpose(2, 1, 0)
        )
        assert coarse[3, 40, 5] == pytest.approx(
            analytic.vs(400.0 * 3, 400.0 * 40, 4000.0 + 400.0 * 5), rel=1e-6
        )


def test_volimage_modes(fake_case: fake_sw4.FakeCase) -> None:
    """Each mode file carries SW4's mode code and its own material."""
    for name, code in fake_sw4.VOLIMAGE_MODES.items():
        header, _, raw, offset = _read_volimage_raw(str(fake_case.volimages[name]))
        assert header[5] == code
        first = struct.unpack("<f", raw[offset : offset + 4])[0]
        expected = fake_sw4.analytic_material()[name](0.0, 0.0, 0.0)
        assert first == pytest.approx(float(expected), rel=1e-6)


def test_receivers_sample_the_ssi_field(fake_case: fake_sw4.FakeCase) -> None:
    """Receivers record every solver step from t = 0, in x, y, z, and agree with
    the ``.ssi`` at frame n when the step is (n + 1) x dumpInterval."""
    with h5py.File(fake_case.ssi_path, "r") as handle:
        for name, (i, j, k) in fake_sw4.RECEIVER_NODES.items():
            text = fake_case.receivers[name].read_text().splitlines()
            assert text[0] == "# Author: SW4"
            assert "# Column 2: X displacement (m)" in text
            data = np.loadtxt(fake_case.receivers[name], comments="#")
            assert data.shape == (analytic.N_STEPS + 1, 4)
            np.testing.assert_allclose(data[:, 0], np.arange(data.shape[0]) * 0.025)
            steps = (np.arange(analytic.NT) + 1) * analytic.DUMP_INTERVAL
            for c, dataset in enumerate(fake_sw4.VEL_DATASETS):
                np.testing.assert_allclose(
                    handle[dataset][:, i, j, k],
                    data[steps, c + 1],
                    rtol=1e-6,
                    atol=1e-12,
                )


def test_input_file_describes_the_ssi(fake_case: fake_sw4.FakeCase) -> None:
    """The ``ssioutput`` box, by SW4's node rule, gives the ``.ssi`` shape."""
    commands: dict[str, list[dict[str, str]]] = {}
    for line in fake_case.input_path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, *rest = shlex.split(line)
            commands.setdefault(name, []).append(dict(p.split("=", 1) for p in rest))
    grid = commands["grid"][0]
    h = float(grid["h"])
    (ssi,) = commands["ssioutput"]
    counts = []
    for lo, hi in (("xmin", "xmax"), ("ymin", "ymax")):
        start = math.floor(float(ssi[lo]) / h) + 1
        end = math.ceil(float(ssi[hi]) / h) + 1
        counts.append(end - start + 1)
    counts.append(math.ceil(float(ssi["depth"]) / h) + 1)
    assert counts == [analytic.NI, analytic.NJ, analytic.NK]
    assert float(grid["az"]) == analytic.AZIMUTH_DEG
    assert int(ssi["dumpInterval"]) == analytic.DUMP_INTERVAL
    assert float(commands["time"][0]["t"]) == analytic.T_END_S
    assert commands["fileio"][0]["path"] == "output"
    assert "rupturehdf5" in commands
    assert len(commands["rec"]) == len(fake_sw4.RECEIVER_NODES)


def test_sw4_index_rules() -> None:
    """The box snaps outwards to nodes and clamps; the chunk's t edge is the buffer."""
    assert fake_sw4.sw4_chunk_shape([(31, 70), (31, 66)], [101, 101], 20, 100)[0] == 100
    assert fake_sw4.sw4_box_indices(6000.0, 13800.0, 200.0, 101) == (31, 70)
    assert fake_sw4.sw4_box_indices(-5.0, 1e9, 200.0, 101) == (1, 101)
