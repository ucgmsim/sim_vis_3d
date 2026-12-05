"""`sim_vis_3d.sw4.ssi` reads SW4 ``.ssi`` files: fake ones and the real run."""

from collections.abc import Callable
from pathlib import Path

import analytic
import fake_sw4
import h5py
import numpy as np
import pytest

from sim_vis_3d.sw4 import ssi as ssi_module
from sim_vis_3d.sw4.receivers import read_usgs
from sim_vis_3d.sw4.ssi import SsiFile, SsiHeader, frame_times

FakeFactory = Callable[..., fake_sw4.FakeCase]


def _expected(
    box: tuple[slice, slice, slice], frames: slice, component: int
) -> np.ndarray:
    """The analytic velocity on a box of flat-grid nodes, (nf, ni', nj', nk')."""
    i, j, k = (np.arange(n)[s] for n, s in zip((40, 36, 20), box, strict=True))
    x, y, z = analytic.node_xyz(*np.meshgrid(i, j, k, indexing="ij"))
    t = analytic.frame_times()[frames][:, None, None, None]
    return analytic.velocity(t, x, y, z)[..., component]


def test_header(fake_case: fake_sw4.FakeCase) -> None:
    """The header holds the fake case's grid, georeference and time step."""
    with SsiFile(fake_case.ssi_path) as ssi:
        assert ssi.header == SsiHeader(
            h_m=analytic.H_M,
            origin_m=analytic.ORIGIN_M,
            azimuth_deg=analytic.AZIMUTH_DEG,
            lon_lat_origin=analytic.LON_LAT,
            solver_dt_s=analytic.SOLVER_DT_S,
            time_start_s=analytic.SOLVER_DT_S,
            shape=(analytic.NT, analytic.NI, analytic.NJ, analytic.NK),
            chunks=None,
            filters=(),
            has_z_coordinates=False,
        )
        np.testing.assert_allclose(
            frame_times(ssi.header, analytic.DUMP_INTERVAL), analytic.frame_times()
        )
        assert ssi.z_coordinates() is None


def test_frame_times_follow_time_start() -> None:
    """A run that starts at t0 shifts every frame by t0 (time start = t0 + dt)."""
    header = SsiHeader(
        h_m=1.0,
        origin_m=(0.0, 0.0, 0.0),
        azimuth_deg=0.0,
        lon_lat_origin=(0.0, 0.0),
        solver_dt_s=0.5,
        time_start_s=10.5,
        shape=(3, 1, 1, 1),
        chunks=None,
        filters=(),
        has_z_coordinates=False,
    )
    np.testing.assert_allclose(frame_times(header, 2), [11.0, 12.0, 13.0])


@pytest.mark.parametrize(
    ("options", "atol"),
    [({}, 0.0), ({"zfp": "reversible"}, 0.0), ({"zfp": "accuracy"}, 1e-6)],
)
def test_read_matches_analytic(
    make_fake_case: FakeFactory, options: dict, atol: float
) -> None:
    """Boxes read back the analytic field on [t, i, j, k] for every component."""
    case = make_fake_case(**options)
    frames = slice(3, 41)
    box = (slice(2, 30), slice(5, 36), slice(0, 20, 3))
    with SsiFile(case.ssi_path, chunk_cache_mb=16) as ssi:
        if options:
            assert ssi.header.chunks == (10, 20, 32, 20)
            assert ssi.header.filters == (32013,)
        for component in range(3):
            values = ssi.read(component, frames, *box)
            assert values.dtype == np.float32
            expected = _expected(box, frames, component).astype(np.float32)
            np.testing.assert_allclose(values, expected, rtol=0, atol=atol + 1e-12)


def test_double_precision_and_topography(make_fake_case: FakeFactory) -> None:
    """float64 files read as float32, and curvilinear depths are returned."""
    case = make_fake_case(zfp="reversible", topography=True, precision=8)
    with SsiFile(case.ssi_path) as ssi:
        assert ssi.header.has_z_coordinates
        z = ssi.z_coordinates()
        assert z is not None and z.dtype == np.float64
        i, j, k = np.indices(z.shape)
        x, y, _ = analytic.node_xyz(i, j, k)
        np.testing.assert_allclose(z, analytic.curvilinear_z(x, y, k, 21))
        values = ssi.read(1, slice(None), slice(4, 5), slice(9, 10), slice(None))
        assert values.dtype == np.float32
        expected = analytic.velocity(
            analytic.frame_times()[:, None], x[4, 9], y[4, 9], z[4, 9]
        )
        np.testing.assert_allclose(values[:, 0, 0], expected[..., 1], rtol=1e-6)


def test_chunk_cache_can_evict(fake_case: fake_sw4.FakeCase) -> None:
    """The cache has the requested size and a preemption weight below 1: with
    w0 = 1, HDF5 2.0 keeps every partly read chunk and ignores the size."""
    with SsiFile(fake_case.ssi_path, chunk_cache_mb=8) as ssi:
        _, _, nbytes, w0 = ssi._handle.id.get_access_plist().get_cache()
    assert nbytes == 8 * 2**20
    assert w0 < 1.0


def test_bad_component(fake_case: fake_sw4.FakeCase) -> None:
    """Components are 0, 1 and 2."""
    with SsiFile(fake_case.ssi_path) as ssi, pytest.raises(IndexError):
        ssi.read(3, slice(None))


def test_not_an_ssi(tmp_path: Path) -> None:
    """A file without SW4's datasets is refused, naming what is missing."""
    path = tmp_path / "other.ssi"
    with h5py.File(path, "w") as handle:
        handle["timestep"] = [0.1]
    with pytest.raises(ValueError, match="vel_0 ijk layout"):
        SsiFile(path)


def test_components_must_agree(tmp_path: Path) -> None:
    """Components of different shapes are refused."""
    values = np.zeros((2, 3, 4, 5, 3), dtype=np.float32)
    path = fake_sw4.write_ssi(
        tmp_path / "x.ssi",
        values,
        h_m=1.0,
        origin_m=(0, 0, 0),
        azimuth_deg=0.0,
        lon_lat=(0, 0),
        dt_s=0.1,
    )
    with h5py.File(path, "a") as handle:
        del handle["vel_2 ijk layout"]
        handle["vel_2 ijk layout"] = np.zeros((2, 3, 4, 6), dtype=np.float32)
    with pytest.raises(ValueError, match="one shape"):
        SsiFile(path)


def test_missing_filter_is_explained(
    make_fake_case: FakeFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without H5Z-ZFP the error says how to get it."""
    case = make_fake_case(zfp="accuracy")
    monkeypatch.setattr(ssi_module.h5py.h5z, "filter_avail", lambda code: False)
    with pytest.raises(OSError, match=r"H5Z-ZFP \(filter id 32013\).*hdf5plugin"):
        SsiFile(case.ssi_path)


def test_undecodable_filter_is_explained(
    make_fake_case: FakeFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filter that is present but fails to decode (e.g. the wrong ZFP word
    size) fails at open with a message about the word size."""
    case = make_fake_case(zfp="accuracy")

    original = h5py.Dataset.__getitem__

    def broken(self: h5py.Dataset, key: object) -> object:
        """Fail as HDF5 does when a filter cannot decode a wavefield chunk."""
        if isinstance(key, tuple) and len(key) == 4:
            raise OSError("Can't read data (filter returned failure during read)")
        return original(self, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", broken)
    with pytest.raises(OSError, match="8-bit words"):
        SsiFile(case.ssi_path)


# --- The real run (skipped without sw4_case/output) -------------------------


@pytest.mark.parametrize(
    ("name", "chunks", "filters"),
    [
        ("vol_ref.ssi", None, ()),
        ("vol_zfp_acc1e-4.ssi", (10, 80, 52, 71), (32013,)),
        ("vol_zfp_acc1e-3.ssi", (10, 80, 52, 71), (32013,)),
    ],
)
def test_real_header(
    real_output: Path, name: str, chunks: tuple | None, filters: tuple
) -> None:
    """The real files' headers match README A.1 and the input file."""
    with SsiFile(real_output / name) as ssi:
        assert ssi.header == SsiHeader(
            h_m=200.0,
            origin_m=(6000.0, 6000.0, 0.0),
            azimuth_deg=359.76569985,
            lon_lat_origin=(172.38546185, -43.75865283),
            solver_dt_s=0.025,
            time_start_s=0.025,
            shape=(250, 161, 161, 71),
            chunks=chunks,
            filters=filters,
            has_z_coordinates=False,
        )
        times = frame_times(ssi.header, 4)
        assert times[0] == pytest.approx(0.1)
        assert times[-1] == pytest.approx(25.0)


@pytest.mark.parametrize(
    ("name", "tolerance"),
    [("vol_zfp_acc1e-4.ssi", 1e-4), ("vol_zfp_acc1e-3.ssi", 1e-3)],
)
def test_real_zfp_decodes_within_tolerance(
    real_output: Path, name: str, tolerance: float
) -> None:
    """hdf5plugin decodes SW4's ZFP streams to within the accuracy SW4 asked for,
    on mid-rupture frames (DESIGN.md §4.3) across a chunk boundary."""
    frames = slice(50, 60)
    box = (slice(60, 100), slice(40, 64), slice(None))
    with (
        SsiFile(real_output / "vol_ref.ssi") as ref,
        SsiFile(real_output / name) as zfp,
    ):
        for component in range(3):
            exact = ref.read(component, frames, *box)
            error = np.abs(zfp.read(component, frames, *box) - exact)
            assert np.abs(exact).max() > 10 * tolerance
            assert error.max() <= tolerance


@pytest.mark.parametrize(
    ("receiver", "node", "name"),
    [
        ("GRIDC_disp.txt", (80, 80, 0), "vol_ref.ssi"),
        ("GRIDC4km_disp.txt", (80, 80, 20), "vol_ref.ssi"),
        ("GRIDC_disp.txt", (80, 80, 0), "vol_zfp_acc1e-4.ssi"),
    ],
)
def test_real_t1_frame_timing(
    real_output: Path, receiver: str, node: tuple[int, int, int], name: str
) -> None:
    """T1 (DESIGN.md §5.2): frame n is receiver step (n + 1) x 4, at lag 0.

    The ``displacement`` receiver and the ``.ssi`` record the same solution, so
    they agree to float32 rounding (plus the ZFP tolerance), and any other lag
    is far worse.
    """
    record = read_usgs(real_output / receiver)
    with SsiFile(real_output / name) as ssi:
        series = np.stack(
            [
                ssi.read(c, slice(None), *(slice(n, n + 1) for n in node))[:, 0, 0, 0]
                for c in range(3)
            ],
            axis=1,
        ).astype(np.float64)
        times = frame_times(ssi.header, 4)
    steps = (np.arange(series.shape[0]) + 1) * 4
    np.testing.assert_allclose(record[steps, 0], times, atol=1e-9)
    tolerance = 1e-6 + (1e-4 if "zfp" in name else 0.0)
    errors = {
        lag: np.abs(record[steps[2:-2] + lag, 1:] - series[2:-2]).max()
        for lag in range(-2, 3)
    }
    assert errors[0] <= tolerance
    assert all(errors[lag] > 10 * errors[0] for lag in (-2, -1, 1, 2))
