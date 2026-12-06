"""The fake SW4 case has SW4's on-disk layout and holds the analytic fields.

Read with raw h5py, struct and numpy only, never `sim_vis_3d.sw4`, so the
fake stays an independent oracle for the readers.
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


def test_sw4_index_rules() -> None:
    """The box snaps outwards to nodes and clamps; the chunk's t edge is the buffer."""
    assert fake_sw4.sw4_chunk_shape([(31, 70), (31, 66)], [101, 101], 20, 100)[0] == 100
    assert fake_sw4.sw4_box_indices(6000.0, 13800.0, 200.0, 101) == (31, 70)
    assert fake_sw4.sw4_box_indices(-5.0, 1e9, 200.0, 101) == (1, 101)
