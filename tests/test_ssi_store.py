"""`SsiStore` serves the `VolumeStore` reads over a raw ``.ssi``.

Planes are checked against the analytic field at each pixel's node, with the
pixel-to-node rule of DESIGN.md §3 written out here and cross-checked with
`sim_vis_3d.geometry.pixel_to_node`.
"""

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

import analytic
import fake_sw4
import numpy as np
import pytest

from sim_vis_3d.geometry import Axis, NodeGrid, pixel_to_node
from sim_vis_3d.store.api import Component, Quantity
from sim_vis_3d.store.ssi_store import SsiStore, block_mean, pyramid_levels
from sim_vis_3d.sw4.case import read_case
from sim_vis_3d.sw4.receivers import read_usgs

FakeFactory = Callable[..., fake_sw4.FakeCase]

XYZ = (Component.X, Component.Y, Component.Z)
"""All components, in SW4 order."""


def _store(case: fake_sw4.FakeCase, quantity: Quantity | None = None) -> SsiStore:
    """Open a fake case's .ssi as a store."""
    return SsiStore(read_case(case.input_path), case.ssi_path, quantity=quantity)


def _node_of_pixel(
    axis: Axis, index: int, row: np.ndarray, col: np.ndarray, nk: int
) -> tuple[np.ndarray | int, np.ndarray | int, np.ndarray | int]:
    """DESIGN.md §3's image[row, col] = node table, for arrays of pixels."""
    if axis is Axis.Z:
        return row, col, index
    if axis is Axis.X:
        return index, col, nk - 1 - row
    return col, index, nk - 1 - row


def _analytic_level0() -> np.ndarray:
    """The analytic velocity on every node and frame, (nt, 3, ni, nj, nk)."""
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, z = analytic.node_xyz(i, j, k)
    t = analytic.frame_times()[:, None, None, None]
    return np.moveaxis(analytic.velocity(t, x, y, z), -1, 1)


def test_meta(fake_case: fake_sw4.FakeCase) -> None:
    """The metadata describe the fake grid, its frames and its quantity."""
    store = _store(fake_case)
    meta = store.meta
    assert meta.grid == NodeGrid(
        analytic.H_M, analytic.ORIGIN_M, (analytic.NI, analytic.NJ, analytic.NK)
    )
    assert meta.georef.azimuth_deg == analytic.AZIMUTH_DEG
    np.testing.assert_allclose(meta.frame_times_s, analytic.frame_times())
    assert meta.quantities == (Quantity.VELOCITY,)
    assert meta.levels == 2
    assert not meta.curvilinear
    assert meta.f_max_hz == 0.558235
    assert (meta.stats, meta.display) == ({}, {})
    assert store.material_plane("vs", Axis.Z, 0) is None
    assert store.rupture() is None
    assert store.ssi.header.shape[0] == analytic.NT
    store.close()


@pytest.mark.parametrize(
    ("axis", "index"),
    [(Axis.Z, 0), (Axis.Z, 13), (Axis.X, 0), (Axis.X, 27), (Axis.Y, 35), (Axis.Y, 4)],
)
def test_plane_is_analytic_at_each_pixel(
    fake_case: fake_sw4.FakeCase, axis: Axis, index: int
) -> None:
    """Every pixel of a level-0 plane holds its node's analytic value."""
    store = _store(fake_case)
    frames = slice(10, 30, 5)
    components = (Component.Z, Component.X)
    image = store.plane(Quantity.VELOCITY, components, axis, index, frames)
    nf = len(range(*frames.indices(analytic.NT)))
    rows, cols = {
        Axis.Z: (analytic.NI, analytic.NJ),
        Axis.X: (analytic.NK, analytic.NJ),
        Axis.Y: (analytic.NK, analytic.NI),
    }[axis]
    assert image.shape == (nf, 2, rows, cols)
    assert image.dtype == np.float32
    row, col = np.indices((rows, cols))
    i, j, k = _node_of_pixel(axis, index, row, col, analytic.NK)
    for r, c in [(0, 0), (rows - 1, cols - 1), (rows // 3, cols // 2)]:
        assert pixel_to_node(store.meta.grid, axis, index, r, c) == (
            int(np.broadcast_to(i, row.shape)[r, c]),
            int(np.broadcast_to(j, row.shape)[r, c]),
            int(np.broadcast_to(k, row.shape)[r, c]),
        )
    x, y, z = analytic.node_xyz(i, j, k)
    t = analytic.frame_times()[frames][:, None, None]
    expected = analytic.velocity(t, x, y, z)[..., [2, 0]]
    np.testing.assert_allclose(
        image, np.moveaxis(expected, -1, 1), rtol=1e-6, atol=1e-9
    )
    store.close()


@pytest.mark.parametrize("axis", list(Axis))
def test_level_one(make_fake_case: FakeFactory, axis: Axis) -> None:
    """A level-1 plane is the 2 x 2 x 2 mean of its eight level-0 nodes."""
    store = _store(make_fake_case(zfp="reversible"))
    level0 = _analytic_level0()[5:7]
    i0, j0, k0 = np.indices((20, 18, 10)) * 2
    level1 = np.zeros((2, 3, 20, 18, 10))
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                level1 += level0[:, :, i0 + di, j0 + dj, k0 + dk] / 8
    index = 7
    image = store.plane(Quantity.VELOCITY, XYZ, axis, index, slice(5, 7), level=1)
    rows, cols = image.shape[-2:]
    expected = np.empty_like(image, dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            node = pixel_to_node(store.meta.grid, axis, index, r, c, level=1)
            expected[..., r, c] = level1[(slice(None), slice(None), *node)]
    np.testing.assert_allclose(image, expected, rtol=1e-6, atol=1e-9)
    volume = store.volume(Quantity.VELOCITY, XYZ, 6, 1)
    assert volume.shape == (3, 20, 18, 10)
    np.testing.assert_allclose(volume, level1[1], rtol=1e-6, atol=1e-9)
    store.close()


def test_block_mean_repeats_the_last_odd_layer() -> None:
    """Odd axes repeat their last layer at each level (DESIGN.md §4.2)."""
    x = np.arange(7, dtype=np.float64) ** 2
    values = x[:, None, None] * np.ones((1, 2, 1))
    level2 = block_mean(values, 2)
    assert level2.shape == (2, 1, 1)
    np.testing.assert_allclose(
        level2[:, 0, 0], [x[:4].mean(), (x[4] + x[5]) / 4 + x[6] / 2]
    )
    np.testing.assert_allclose(
        block_mean(values, 3)[0, 0, 0],
        (x[:4].mean() + (x[4] + x[5]) / 4 + x[6] / 2) / 2,
    )


def test_slab_planes_match_whole_volume_at_odd_edges(tmp_path: Path) -> None:
    """A plane reduced from its slab equals the plane of the reduced volume,
    including the last, replicated, block of an odd axis."""
    rng = np.random.default_rng(1)
    values = rng.standard_normal((2, 33, 35, 7, 3)).astype(np.float32)
    ssi = fake_sw4.write_ssi(
        tmp_path / "odd.ssi",
        values,
        h_m=100.0,
        origin_m=(0.0, 0.0, 0.0),
        azimuth_deg=analytic.AZIMUTH_DEG,
        lon_lat=analytic.LON_LAT,
        dt_s=0.1,
    )
    case_in = tmp_path / "odd.in"
    case_in.write_text(
        "grid proj=tmerc lon=172 lat=-43.5 h=100 x=2000 y=2000 z=1000 az=30\n"
        "time t=0.2\nrupturehdf5 file=r.h5\nssioutput file=odd dumpInterval=1\n"
    )
    store = SsiStore(read_case(case_in), ssi)
    assert store.meta.levels == 2  # 35 -> 18 nodes, below the 32-node rule
    for level in (0, 1):
        volume = block_mean(np.moveaxis(values, -1, 1), level)
        for axis, extent in zip(Axis, volume.shape[2:], strict=True):
            for index in (0, extent - 1):
                image = store.plane(
                    Quantity.VELOCITY, XYZ, axis, index, slice(None), level
                )
                node = {Axis.X: 0, Axis.Y: 1, Axis.Z: 2}[axis]
                plane = np.take(volume, index, axis=2 + node)
                if axis is not Axis.Z:
                    plane = np.swapaxes(plane, -1, -2)[..., ::-1, :]
                np.testing.assert_allclose(image, plane, rtol=1e-6, atol=1e-6)
    store.close()


def test_surface_series_volume(fake_case: fake_sw4.FakeCase) -> None:
    """The surface is k = 0; a series is one node's three components."""
    store = _store(fake_case)
    full = _analytic_level0()
    surface = store.surface(Quantity.VELOCITY, (Component.Y,), slice(0, 4))
    assert surface.shape == (4, 1, analytic.NI, analytic.NJ)
    np.testing.assert_allclose(
        surface[:, 0], full[:4, 1, :, :, 0], rtol=1e-6, atol=1e-9
    )
    series = store.series(Quantity.VELOCITY, 31, 7, 12)
    assert series.shape == (analytic.NT, 3)
    np.testing.assert_allclose(series, full[:, :, 31, 7, 12], rtol=1e-6, atol=1e-9)
    volume = store.volume(Quantity.VELOCITY, (Component.Z,), -1, 0)
    np.testing.assert_allclose(volume[0], full[-1, 2], atol=1e-9)
    store.close()


@pytest.mark.parametrize("measure", ["hmag", "mag"])
def test_peak_plane(
    fake_case: fake_sw4.FakeCase, measure: Literal["hmag", "mag"]
) -> None:
    """Peaks are the per-node maximum over frames of the horizontal or full norm."""
    store = _store(fake_case)
    full = _analytic_level0()
    parts = full[:, :2] if measure == "hmag" else full
    norm = np.sqrt((parts**2).sum(axis=1)).max(axis=0)
    peak = store.peak_plane(Quantity.VELOCITY, measure, Axis.Z, 3)
    np.testing.assert_allclose(peak, norm[:, :, 3], rtol=1e-6)
    with pytest.raises(ValueError, match="hmag or mag"):
        store.peak_plane(Quantity.VELOCITY, cast(Any, "max"), Axis.Z, 3)
    store.close()


def test_errors(fake_case: fake_sw4.FakeCase) -> None:
    """Wrong quantities, levels and indices are refused."""
    store = _store(fake_case)
    with pytest.raises(ValueError, match="not displacement"):
        store.series(Quantity.DISPLACEMENT, 0, 0, 0)
    with pytest.raises(ValueError, match="Level 2"):
        store.plane(Quantity.VELOCITY, XYZ, Axis.Z, 0, slice(None), level=2)
    with pytest.raises(IndexError):
        store.plane(Quantity.VELOCITY, XYZ, Axis.X, analytic.NI, slice(None))
    with pytest.raises(IndexError):
        store.series(Quantity.VELOCITY, 0, analytic.NJ, 0)
    with pytest.raises(IndexError):
        store.volume(Quantity.VELOCITY, XYZ, analytic.NT, 0)
    store.close()


def test_quantity_follows_the_source(make_fake_case: FakeFactory) -> None:
    """A step-like point source's .ssi is displacement; an override is honoured."""
    case = make_fake_case(source="point_step")
    store = _store(case)
    assert store.meta.quantities == (Quantity.DISPLACEMENT,)
    assert np.isnan(store.meta.f_max_hz)
    series = store.series(Quantity.DISPLACEMENT, 0, 0, 0)
    assert series[-1, 0] == pytest.approx(analytic.AMPLITUDE_M_S[0], rel=1e-4)
    store.close()
    forced = _store(case, quantity=Quantity.VELOCITY)
    assert forced.meta.quantities == (Quantity.VELOCITY,)
    forced.close()


def test_unknown_quantity_and_azimuth_mismatch(fake_case: fake_sw4.FakeCase) -> None:
    """An unknown source needs quantity=; a different azimuth is refused."""
    case = read_case(fake_case.input_path)
    unknown = dataclasses.replace(case, source_kind=case.source_kind.UNKNOWN)
    with pytest.raises(ValueError, match="quantity="):
        SsiStore(unknown, fake_case.ssi_path)
    rotated = dataclasses.replace(
        case, georef=dataclasses.replace(case.georef, azimuth_deg=0.0)
    )
    with pytest.raises(ValueError, match="azimuth"):
        SsiStore(rotated, fake_case.ssi_path)


def test_curvilinear(make_fake_case: FakeFactory) -> None:
    """A topographic .ssi is reported as curvilinear."""
    store = _store(make_fake_case(topography=True, zfp="reversible"))
    assert store.meta.curvilinear
    store.close()


def test_pyramid_levels() -> None:
    """Levels continue while the coarser level is at least 32 nodes across."""
    assert pyramid_levels(161, 161) == 4
    assert pyramid_levels(40, 36) == 2
    assert pyramid_levels(31, 31) == 1
    assert pyramid_levels(2000, 10) == 8  # ..., 63, 32 (L6), 16 (L7)


def test_real_plane_agrees_with_receiver(real_case: Path, real_output: Path) -> None:
    """T1 through the store: an east-west section's pixel at GRIDC_disp's node
    (80, 80, 0) is the receiver at step (n + 1) x 4 (DESIGN.md §5.2)."""
    store = SsiStore(read_case(real_case), real_output / "vol_zfp_acc1e-4.ssi")
    meta = store.meta
    assert meta.grid.shape == (161, 161, 71)
    assert meta.levels == 4
    assert meta.frame_times_s[0] == pytest.approx(0.1)
    assert meta.frame_times_s[-1] == pytest.approx(25.0)
    section = store.plane(Quantity.VELOCITY, XYZ, Axis.X, 80, slice(None))
    assert section.shape == (250, 3, 71, 161)
    row, col = 70, 80  # k = nk - 1 - row = 0, j = col = 80
    assert pixel_to_node(meta.grid, Axis.X, 80, row, col) == (80, 80, 0)
    record = read_usgs(real_output / "GRIDC_disp.txt")
    steps = (np.arange(250) + 1) * 4
    np.testing.assert_allclose(record[steps, 0], meta.frame_times_s, atol=1e-9)
    np.testing.assert_allclose(
        section[:, :, row, col], record[steps, 1:], rtol=0, atol=1e-4 + 1e-6
    )
    store.close()
