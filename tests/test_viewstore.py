"""`ViewStore` reads format-2 stores through the inverse companding.

The store is written from the fake case by ``prepare``; exact codes are
checked in ``test_prepare``, so here reads are checked against each other
(planes against whole frames, decoded values against ``expand`` of the raw
codes) and against the analytic magnitude within one code step.
"""

import multiprocessing
import pickle
from collections.abc import Iterator
from pathlib import Path

import analytic
import fake_sw4
import h5py
import numpy as np
import pytest

from sim_vis_3d.geometry import Axis
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store import viewstore as vs
from sim_vis_3d.store.api import Quantity
from sim_vis_3d.store.viewstore import ViewStore

VOL0 = fmt.VOLUME.format(level=0, field="mag")
VOL1 = fmt.VOLUME.format(level=1, field="mag")


@pytest.fixture(scope="module")
def store_path(
    fake_case: fake_sw4.FakeCase, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The fake case with two levels, without rupture."""
    out = tmp_path_factory.mktemp("view") / "case.svs.h5"
    pp.prepare(
        fake_case.input_path,
        fake_case.ssi_path,
        out,
        options=pp.PrepareOptions(
            workers=1,
            quantity_check_tail_s=0.0,
            pyramid_max_values=8000,
            volume_finest_level=0,
            code_step=1,
        ),
    )
    return out


@pytest.fixture
def store(store_path: Path) -> Iterator[ViewStore]:
    """A fresh reader of `store_path`."""
    with ViewStore(store_path) as reader:
        yield reader


@pytest.fixture(scope="module")
def magnitude() -> np.ndarray:
    """The analytic (nt, ni, nj, nk) magnitude."""
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, z = analytic.node_xyz(i, j, k)
    t = analytic.frame_times()[:, None, None, None]
    v = analytic.velocity(t, x, y, z).astype(np.float32)
    return np.sqrt((v * v).sum(axis=-1))


def expected_plane(volume: np.ndarray, axis: Axis, index: int) -> np.ndarray:
    """DESIGN.md §3's image of a (..., ni, nj, nk) volume, written out by hand."""
    match axis:
        case Axis.Z:
            return volume[..., index]
        case Axis.X:
            return np.swapaxes(volume[..., index, :, :], -1, -2)[..., ::-1, :]
        case _:
            return np.swapaxes(volume[..., :, index, :], -1, -2)[..., ::-1, :]


def test_meta(store: ViewStore) -> None:
    """Metadata, layout and companding from the root and the coded datasets."""
    meta = store.meta
    assert meta.grid.shape == (analytic.NI, analytic.NJ, analytic.NK)
    assert meta.grid.h_m == analytic.H_M
    assert meta.georef.azimuth_deg == pytest.approx(analytic.AZIMUTH_DEG)
    assert meta.quantities == (Quantity.VELOCITY,)
    assert meta.levels == store.layout.levels == 2
    assert not meta.curvilinear
    np.testing.assert_allclose(meta.frame_times_s, analytic.frame_times())
    assert store.quantity_check["verdict"] == "velocity"
    assert 0 < store.vref <= store.vclip
    assert store.level_shape(0) == meta.grid.shape
    assert store.level_shape(1) == (20, 18, 20)  # nk = 20 stops halving
    assert store.level_factors(1) == (2, 2, 1)
    assert VOL0 in store.coded_paths() and VOL1 in store.coded_paths()
    assert store.k_edge(VOL0) == 20
    assert store.grid_surface() is None
    assert store.rupture() is None
    assert store.frame_max().shape == (meta.frame_times_s.size,)


def test_decoded_within_one_code_step(store: ViewStore, magnitude: np.ndarray) -> None:
    """Level-0 values decode to the analytic magnitude within one code step."""
    got = store.volume(33, 0).astype(np.float64)
    truth = magnitude[33].astype(np.float64)
    floor = store.vref * 10.0**-fmt.DECADES
    step = 10.0 ** ((fmt.DECADES + np.log10(store.vclip / store.vref)) / 254)
    above = (truth > floor * step) & (truth < store.vclip)
    assert above.mean() > 0.5
    ratio = got[above] / truth[above]
    assert np.all((ratio <= step * (1 + 1e-6)) & (ratio >= 1 / step / (1 + 1e-6)))


@pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
@pytest.mark.parametrize("level", [0, 1])
def test_planes_match_volumes(store: ViewStore, axis: Axis, level: int) -> None:
    """A plane over frames is the hand-oriented section of whole frames."""
    frames = range(10, 40, 7)
    volumes = np.stack([store.volume(f, level) for f in frames])
    position = {Axis.X: 0, Axis.Y: 1, Axis.Z: 2}[axis]
    extent = volumes.shape[1 + position]
    for index in (0, extent // 2, extent - 1):
        got = store.plane(axis, index, slice(10, 40, 7), level)
        np.testing.assert_array_equal(got, expected_plane(volumes, axis, index))


def test_plane_errors(store: ViewStore) -> None:
    """Indices outside the level and missing levels fail; empty ranges are empty."""
    with pytest.raises(IndexError):
        store.plane(Axis.Z, analytic.NK, slice(0, 1))
    with pytest.raises(KeyError):
        store.plane(Axis.Z, 0, slice(0, 1), level=5)
    assert store.plane(Axis.Z, 0, slice(5, 5)).shape[0] == 0


def test_codes_and_read(store: ViewStore) -> None:
    """``read`` is ``expand`` of ``codes``; partial k ranges undo the predictor."""
    selection = [4, slice(0, 16), slice(16, 32), slice(None)]
    codes = store.codes(VOL0, selection)
    assert codes.dtype == np.uint8 and codes.shape == (16, 16, 20)
    np.testing.assert_array_equal(
        store.read(VOL0, selection),
        fmt.expand(codes, store.vref, store.vclip).astype(np.float32),
    )
    np.testing.assert_array_equal(store.volume_codes(4, 0)[0:16, 16:32], codes)
    np.testing.assert_array_equal(
        store.codes(VOL0, [4, slice(0, 16), slice(16, 32), slice(5, 9)]),
        codes[..., 5:9],
    )
    with h5py.File(store.path, "r") as file:
        stored = file[VOL0][4, 0:16, 16:32, :]
    assert not np.array_equal(stored, codes)  # the predictor is on disk
    surface = store.surface_codes(slice(0, 3))
    np.testing.assert_array_equal(
        store.surface_codes(slice(0, 3), 1).shape, (3, 20, 18)
    )
    np.testing.assert_array_equal(
        store.surface(slice(0, 3)),
        fmt.expand(surface, store.vref, store.vclip).astype(np.float32),
    )
    with pytest.raises(KeyError):
        store.codes("/vol9/mag", [0])


def test_surface_is_top_of_volume(store: ViewStore) -> None:
    """The free surface is k = 0 of level 0."""
    np.testing.assert_array_equal(
        store.surface(slice(7, 8))[0], store.volume(7, 0)[..., 0]
    )


def test_peaks(store: ViewStore) -> None:
    """Peak planes are oriented; the surface peak is k = 0 of the peak volume."""
    plane = store.peak_plane(Axis.Z, 0)
    assert plane.shape == (analytic.NI, analytic.NJ)
    np.testing.assert_array_equal(plane, store.surface_peak())
    assert store.peak_plane(Axis.X, 3).shape == (analytic.NK, analytic.NJ)


def test_material_planes(store: ViewStore) -> None:
    """Material sections are oriented too; absent levels are None."""
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, z = analytic.node_xyz(i, j, k)
    got = store.material_plane("vp", Axis.Y, 9)
    assert got is not None
    np.testing.assert_allclose(
        got, expected_plane(analytic.vp(x, y, z), Axis.Y, 9), rtol=1e-6
    )
    assert store.material_plane("vs", Axis.Z, 0, level=7) is None
    assert store.material_plane("vp", Axis.Z, 0, level=1) is None


def test_chunk_tables(store: ViewStore) -> None:
    """Sampled and full checks agree with libhdf5."""
    assert store.check_chunk_tables() == []
    assert store.check_chunk_tables(samples=None) == []
    table = store.chunk_table(VOL1)
    assert table.dtype == np.uint64 and table.shape[0] == analytic.frame_times().size


def test_corrupt_chunk_table_is_reported(store_path: Path, tmp_path: Path) -> None:
    """A wrong offset or a wrong-shaped table is reported."""
    copy = tmp_path / "c.svs.h5"
    copy.write_bytes(store_path.read_bytes())
    surface = fmt.SURFACE.format(level=0, field="mag")
    with h5py.File(copy, "r+") as handle:
        table = handle[fmt.CHUNK_TABLE_PREFIX + VOL1]
        values = table[()]
        values[3, 0, 0] += 8
        table[...] = values
        del handle[fmt.CHUNK_TABLE_PREFIX + surface]
        handle[fmt.CHUNK_TABLE_PREFIX + surface] = np.zeros((2, 1, 2), "<u8")
    with ViewStore(copy) as store:
        problems = store.check_chunk_tables(samples=None)
    assert any(VOL1 in p and "differs" in p for p in problems)
    assert any(surface in p and "does not fit" in p for p in problems)


def test_unreadable_version(store_path: Path, tmp_path: Path) -> None:
    """A store of another format version is refused."""
    copy = tmp_path / "v.svs.h5"
    copy.write_bytes(store_path.read_bytes())
    with h5py.File(copy, "r+") as handle:
        handle.attrs[fmt.ATTR_FORMAT_VERSION] = 1
    with pytest.raises(ValueError, match="format_version 1"):
        ViewStore(copy)


def test_open_datasets_are_bounded(store: ViewStore) -> None:
    """At most MAX_OPEN_DATASETS datasets stay open; the cache is split among them."""
    for path in store.coded_paths():
        store.codes(path, [0] * len(store._dataset(path)[0].shape))
    for name in ("vs", "vp", "rho"):
        store.material_plane(name, Axis.Z, 0)  # type: ignore[arg-type]
    assert len(store._open) == vs.MAX_OPEN_DATASETS
    cache = store._file().id.get_access_plist().get_cache()
    assert cache[2] == 256 * 2**20 // vs.MAX_OPEN_DATASETS


def test_pickles_without_handles(store: ViewStore) -> None:
    """A pickled store carries its path, and reopens on use."""
    clone = pickle.loads(pickle.dumps(store))
    np.testing.assert_array_equal(clone.volume(5, 1), store.volume(5, 1))
    clone.close()
    clone.close()


def _child_volume(store: ViewStore) -> np.ndarray:
    """Read a frame in a forked child, through the parent's object."""
    return store.volume(5, 1)


def test_fork_safe(store: ViewStore) -> None:
    """A forked child opens its own handle rather than using the parent's."""
    expected = store.volume(5, 1)
    parent_handle = store._handle
    with multiprocessing.get_context("fork").Pool(1) as pool:
        got = pool.apply(_child_volume, (store,))
    np.testing.assert_array_equal(got, expected)
    assert store._handle is parent_handle


def test_child_after_fork_reopens(store: ViewStore) -> None:
    """With the object inherited (not pickled), the pid check reopens."""
    store.volume(1, 1)
    store._pid = -2  # as a forked child sees its parent's pid
    old = store._handle
    store.volume(1, 1)
    assert store._handle is not old
    assert old is not None
    old.close()
