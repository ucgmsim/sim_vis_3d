"""`sim_vis_3d.sw4.volimage` reads SW4 volume images: fake ones and the real run."""

import struct
from collections.abc import Callable
from pathlib import Path

import analytic
import fake_sw4
import h5py
import numpy as np
import pytest

from sim_vis_3d.sw4.volimage import read_volimage

FakeFactory = Callable[..., fake_sw4.FakeCase]


def _grid(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index arrays of a patch."""
    i, j, k = np.indices(shape)
    return i, j, k


def test_one_patch(fake_case: fake_sw4.FakeCase) -> None:
    """A single Cartesian grid: header, patch and values [i, j, k]."""
    header, patches, z = read_volimage(fake_case.volimages["s"])
    assert z is None
    assert header == {
        "precision": 4,
        "time_s": 0.0,
        "mode": 8,
        "mode_name": "s",
        "gridinfo": 0,
        "created": "Sat Dec  5 08:32:31 2026",
        "plane": -1,
        "coordinate": -1.0,
    }
    (patch,) = patches
    assert (patch.h_m, patch.zmin_m, patch.z_m) == (200.0, 0.0, None)
    assert patch.data.shape == (101, 101, 51)
    assert patch.data.dtype == np.dtype("<f4")
    i, j, k = _grid(patch.data.shape)
    np.testing.assert_allclose(
        patch.data, analytic.vs(200.0 * i, 200.0 * j, 200.0 * k), rtol=1e-6
    )


@pytest.mark.parametrize(("mode", "code"), [("p", 7), ("rho", 4)])
def test_modes(fake_case: fake_sw4.FakeCase, mode: str, code: int) -> None:
    """Each mode file names its mode and holds its material."""
    header, (patch,), _ = read_volimage(fake_case.volimages[mode])
    assert (header["mode"], header["mode_name"]) == (code, mode)
    material = fake_sw4.analytic_material()[mode]
    assert patch.data[12, 34, 5] == pytest.approx(
        float(material(2400.0, 6800.0, 1000.0)), rel=1e-6
    )


def test_two_patches(make_fake_case: FakeFactory) -> None:
    """Mesh refinement: the coarse deep grid first, the top grid last."""
    _, patches, z = read_volimage(make_fake_case(patches=2).volimages["s"])
    assert z is None
    coarse, top = patches
    assert (coarse.h_m, coarse.zmin_m, coarse.data.shape) == (
        400.0,
        4000.0,
        (51, 51, 16),
    )
    assert (top.h_m, top.zmin_m, top.data.shape) == (200.0, 0.0, (101, 101, 21))
    i, j, k = _grid(coarse.data.shape)
    np.testing.assert_allclose(
        coarse.data, analytic.vs(400.0 * i, 400.0 * j, 4000.0 + 400.0 * k), rtol=1e-6
    )
    i, j, k = _grid(top.data.shape)
    np.testing.assert_allclose(
        top.data, analytic.vs(200.0 * i, 200.0 * j, 200.0 * k), rtol=1e-6
    )


def test_curvilinear_top_grid(make_fake_case: FakeFactory) -> None:
    """With topography the top patch carries its node depths."""
    case = make_fake_case(topography=True, zfp="reversible", precision=8)
    header, (coarse, top), z = read_volimage(case.volimages["s"])
    assert header["gridinfo"] == 1
    assert header["precision"] == 8
    assert coarse.z_m is None
    assert z is top.z_m
    assert top.z_m is not None
    i, j, k = _grid(top.data.shape)
    expected_z = analytic.curvilinear_z(200.0 * i, 200.0 * j, k, 21)
    np.testing.assert_allclose(top.z_m, expected_z)
    np.testing.assert_allclose(
        top.data, analytic.vs(200.0 * i, 200.0 * j, expected_z), rtol=1e-12
    )


def test_big_endian(tmp_path: Path) -> None:
    """A file written on a big-endian machine is read in its own byte order."""
    data = np.arange(24, dtype=">f4").reshape(2, 3, 4, order="F")
    raw = struct.pack(">iidid ii25s", 4, 1, 1.5, -1, -1.0, 8, 0, b"x" * 25)
    raw += struct.pack(">dd6i", 100.0, 0.0, 1, 2, 1, 3, 1, 4)
    raw += data.tobytes(order="F")
    path = tmp_path / "be.3Dimg"
    path.write_bytes(raw)
    header, (patch,), _ = read_volimage(path)
    assert header["time_s"] == 1.5
    np.testing.assert_array_equal(patch.data, data)


@pytest.mark.parametrize(
    ("tail", "message"), [(b"\0\0\0\0", "does not match"), (None, "too short")]
)
def test_bad_size(
    fake_case: fake_sw4.FakeCase, tmp_path: Path, tail: bytes | None, message: str
) -> None:
    """A truncated or padded file is refused."""
    raw = fake_case.volimages["s"].read_bytes()
    path = tmp_path / "bad.3Dimg"
    path.write_bytes(raw[:20] if tail is None else raw + tail)
    with pytest.raises(ValueError, match=message):
        read_volimage(path)


def test_bad_precision(tmp_path: Path) -> None:
    """A file whose first integer is not 4 or 8 is not a volimage."""
    path = tmp_path / "x.3Dimg"
    path.write_bytes(struct.pack("<i", 3) + bytes(80))
    with pytest.raises(ValueError, match="neither 4 nor 8"):
        read_volimage(path)


def test_real_material(real_output: Path) -> None:
    """The real Vs: one 200 m patch over the whole 221 x 221 x 101 domain,
    plausible values, and the .ssi window is nodes 30..190 of it."""
    header, patches, z = read_volimage(real_output / "material.cycle=0000.s.3Dimg")
    assert (header["precision"], header["mode_name"], header["gridinfo"]) == (4, "s", 0)
    assert z is None
    (patch,) = patches
    assert (patch.h_m, patch.zmin_m, patch.data.shape) == (200.0, 0.0, (221, 221, 101))
    vs = patch.data
    assert 500.0 <= vs.min() < 600.0
    assert 3500.0 < vs.max() < 4500.0
    # Vs grows with depth on average.
    assert vs[:, :, -1].mean() > 2 * vs[:, :, 0].mean()
    ssigrid = real_output / "material_ssigrid.h5"
    if ssigrid.exists():
        with h5py.File(ssigrid, "r") as handle:
            internal = handle["vs_sw4_internal"][()]
        np.testing.assert_array_equal(vs[30:191, 30:191, :71], internal)
