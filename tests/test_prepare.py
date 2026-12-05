"""``prepare`` writes stores from the fake SW4 case; the layout's pieces.

The fake ``.ssi`` holds `analytic`'s velocity, so the stored codes are checked
exactly against `format.compand` of the magnitude computed here (float32, in
the same order as the writer), and statistics, peaks, material, rupture and
chunk tables against independent recomputations.
"""

import dataclasses
import json
import math
import os
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import analytic
import fake_rupture
import fake_sw4
import h5py
import numpy as np
import pytest

from sim_vis_3d import colour
from sim_vis_3d import rupture as rp
from sim_vis_3d.geometry import Axis
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.schema import validate_store
from sim_vis_3d.store.viewstore import ViewStore
from sim_vis_3d.sw4.case import read_case

FakeFactory = Callable[..., fake_sw4.FakeCase]

QUICK = pp.PrepareOptions(
    workers=1, pyramid_max_values=8000, slab_depth_m=1e9, code_step=1
)
"""Options for the fake case: in-process, a pyramid bound that gives the
40 x 36 x 20 grid two levels, level 0 over the whole depth (a slab of every
layer) and lossless codes."""

VOL0 = fmt.GRIDS_VOLUME.format(grid=0, level=0, field="mag")
VOL1 = fmt.GRIDS_VOLUME.format(grid=0, level=1, field="mag")
PEAK = fmt.GRIDS_PEAK.format(grid=0, field="mag")
PEAK0 = fmt.GRIDS_PEAK_LEVEL0.format(grid=0, field="mag")
SURFACE_PEAK = fmt.SURFACE_PEAK.format(field="mag")


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A store written from a fake case."""

    case: fake_sw4.FakeCase
    """The fake case."""
    fields: fake_rupture.FakeFields | None
    """The fields file given, if any."""
    report: pp.PrepareReport
    """What prepare reported."""

    @property
    def path(self) -> Path:
        """The store."""
        return self.report.output


def run_prepare(
    case: fake_sw4.FakeCase,
    out: Path,
    *,
    fields: fake_rupture.FakeFields | None = None,
    **options: Any,
) -> Prepared:
    """Prepare a fake case with `QUICK` options plus `options`."""
    report = pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        rupture_fields=None if fields is None else fields.path,
        options=dataclasses.replace(QUICK, **options),
    )
    return Prepared(case, fields, report)


@pytest.fixture(scope="session")
def fields(tmp_path_factory: pytest.TempPathFactory) -> fake_rupture.FakeFields:
    """The fake two-segment fields file."""
    return fake_rupture.write_fake_fields(tmp_path_factory.mktemp("fields") / "f.h5")


@pytest.fixture(scope="session")
def store(
    fake_case: fake_sw4.FakeCase,
    fields: fake_rupture.FakeFields,
    tmp_path_factory: pytest.TempPathFactory,
) -> Prepared:
    """The default fake case, default preset, with its rupture."""
    out = tmp_path_factory.mktemp("store") / "case.svs.h5"
    return run_prepare(fake_case, out, fields=fields)


@pytest.fixture(scope="session")
def magnitude() -> np.ndarray:
    """What the fake .ssi gives: (nt, ni, nj, nk) float32 magnitude, as the writer computes it."""
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, z = analytic.node_xyz(i, j, k)
    t = analytic.frame_times()[:, None, None, None]
    v = analytic.velocity(t, x, y, z).astype(np.float32)
    squares = v[..., 0] * v[..., 0]
    squares += v[..., 1] * v[..., 1]
    squares += v[..., 2] * v[..., 2]
    return np.sqrt(squares)


def _centred2(a: np.ndarray, axis: int) -> np.ndarray:
    """Every second node along one axis, ``[1, 2, 1] / 4`` around it, clamped."""
    n = a.shape[axis]
    c = np.arange(0, n, 2)
    lo = np.take(a, np.maximum(c - 1, 0), axis=axis)
    hi = np.take(a, np.minimum(c + 1, n - 1), axis=axis)
    return (lo + hi) * np.float32(0.25) + np.take(a, c, axis=axis) * np.float32(0.5)


def _mean2(a: np.ndarray, axis: int) -> np.ndarray:
    """2-node block mean along one axis, the last node repeated if odd."""
    if a.shape[axis] % 2:
        a = np.concatenate([a, np.take(a, [-1], axis=axis)], axis=axis)
    even = np.take(a, np.arange(0, a.shape[axis], 2), axis=axis)
    odd = np.take(a, np.arange(1, a.shape[axis], 2), axis=axis)
    return (even + odd) * np.float32(0.5)


# ==========================================================================
# The report and the file
# ==========================================================================


def test_report(store: Prepared) -> None:
    """The report has sizes, timings, memory and the companding."""
    report = store.report
    assert report.bytes_written == report.output.stat().st_size
    assert report.preset == "default" and report.levels == 2
    assert report.compression_ratio > 1
    assert report.raw_input_bytes == 60 * 3 * 40 * 36 * 20 * 4
    assert report.peak_rss_bytes > 0 and report.mb_raw_per_cpu_s > 0
    assert set(report.cpu_seconds) == {"range_workers", "main_pass_workers", "main"}
    assert {"/grids", "/surface0", "/surface1", "/peak", "/index"} <= set(
        report.bytes_by_group
    )
    assert 0 < report.vref <= report.vclip
    assert report.m0_sw4_nm is not None  # the rupture lies inside the grid
    assert json.loads(pp.report_json(report))["output"] == str(report.output)


def test_root_attributes_and_layout(store: Prepared) -> None:
    """Root attributes describe the run, the layout JSON round-trips."""
    with h5py.File(store.path) as handle:
        attrs = handle.attrs
        assert attrs[fmt.ATTR_FORMAT_VERSION] == fmt.FORMAT_VERSION
        assert attrs[fmt.ATTR_GRID_COUNT] == 1
        assert tuple(attrs[fmt.ATTR_SHAPE]) == (analytic.NI, analytic.NJ, analytic.NK)
        assert attrs[fmt.ATTR_LEVELS] == 2
        assert attrs[fmt.ATTR_TIME_STRIDE] == 1
        assert attrs[fmt.ATTR_FRAME_DT_S] == pytest.approx(analytic.FRAME_DT_S)
        assert not attrs[fmt.ATTR_CURVILINEAR]
        layout = lay.Layout.from_json(attrs[fmt.ATTR_LAYOUT])
        assert layout.factors == ((1, 1, 1), (2, 2, 1))
        assert layout.level0_nk == analytic.NK
        assert "codec" in json.loads(attrs[fmt.ATTR_LAYOUT])
        for name in fmt.ROOT_ATTRS:
            assert name in attrs
        assert handle[VOL1].shape == (60, 20, 18, 20)
        assert handle["/surface1/mag"].shape == (60, 20, 18)
        assert attrs[fmt.ATTR_SOURCE_H_M] == attrs[fmt.ATTR_H_M] == analytic.H_M
        assert list(attrs[fmt.ATTR_SOURCE_FACTORS]) == [1, 1, 1]
        vol0 = handle[VOL0].attrs
        assert vol0[fmt.ATTR_CODEC] == fmt.CODEC_IDIFF_JDIFF_ZSTD
        assert vol0[fmt.ATTR_CODE_STEP] == 1
        assert handle[PEAK].attrs[fmt.ATTR_CODEC] == fmt.CODEC_IDIFF_JDIFF_ZSTD
        assert handle["/surface0/mag"].attrs[fmt.ATTR_CODEC] == fmt.CODEC_LORENZO2_ZSTD
        assert (
            handle["/peak/surface_mag"].attrs[fmt.ATTR_CODEC] == fmt.CODEC_LORENZO2_ZSTD
        )


def test_store_validates_and_chunk_tables_match(store: Prepared) -> None:
    """The store passes the schema; every chunk-table row matches libhdf5."""
    assert validate_store(store.path) == []
    with ViewStore(store.path) as view:
        assert view.check_chunk_tables(samples=None) == []


def test_codes_equal_the_companded_magnitude(
    store: Prepared, magnitude: np.ndarray
) -> None:
    """Level 0, level 1 and the surfaces hold exactly the codes of the magnitude."""
    with ViewStore(store.path) as view:
        vref, vclip = view.vref, view.vclip
        assert vref == store.report.vref
        for frame in (0, 17, 59):
            expected = fmt.compand(magnitude[frame], vref, vclip)
            np.testing.assert_array_equal(view.volume_codes(frame, 0), expected)
            np.testing.assert_array_equal(
                view.surface_codes(slice(frame, frame + 1))[0], expected[..., 0]
            )
            coarse = _mean2(_mean2(magnitude[frame], 0), 1)
            np.testing.assert_array_equal(
                view.volume_codes(frame, 1), fmt.compand(coarse, vref, vclip)
            )
            surface = _mean2(_mean2(magnitude[frame][..., 0], 0), 1)
            np.testing.assert_array_equal(
                view.surface_codes(slice(frame, frame + 1), 1)[0],
                fmt.compand(surface, vref, vclip),
            )


def test_pool_writes_the_same_codes(
    store: Prepared, fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """Two workers (and single-row blocks) write the same coded datasets."""
    pooled = run_prepare(
        fake_case, tmp_path / "pool.svs.h5", workers=2, frames_per_block=7
    )
    with h5py.File(store.path) as a, h5py.File(pooled.path) as b:
        for path in (VOL0, VOL1, "/surface0/mag", "/surface1/mag", PEAK, PEAK0):
            np.testing.assert_array_equal(a[path][()], b[path][()])


def test_statistics_and_companding(store: Prepared, magnitude: np.ndarray) -> None:
    """Statistics, vref and vclip follow from the per-node peaks."""
    peak = magnitude.max(axis=0).astype(np.float64)
    p50, p99, p999 = np.percentile(peak, [50, 99, 99.9])
    with ViewStore(store.path) as view:
        stats = view.meta.stats
        np.testing.assert_allclose(
            view.frame_max(), magnitude.max(axis=(1, 2, 3)), rtol=1e-7
        )
        assert view.vref == pytest.approx(p999, rel=1e-12)
        assert view.vclip == pytest.approx(fmt.VCLIP_FACTOR * peak.max(), rel=1e-7)
        np.testing.assert_array_equal(
            view.codes(PEAK0, (slice(None),) * 3),
            fmt.compand(peak, view.vref, view.vclip),
        )
        np.testing.assert_array_equal(
            view.codes(SURFACE_PEAK, (slice(None),) * 2),
            fmt.compand(peak[..., 0], view.vref, view.vclip),
        )
        plane = view.peak_plane(Axis.Z, 3)
        assert plane.shape == (20, 18)
    expected = {"p50": p50, "p99": p99, "p99.9": p999, "max": peak.max()}
    for statistic, value in expected.items():
        assert stats[f"mag_{statistic}"] == pytest.approx(value, rel=1e-6)
    surface = peak[..., 0]
    assert stats["surface_mag_max"] == pytest.approx(surface.max(), rel=1e-6)


def test_display_attributes(store: Prepared) -> None:
    """The stored display kinds have vmax = p99.9 and build the magnitude normaliser."""
    with ViewStore(store.path) as view:
        display, stats = view.meta.display, view.meta.stats
    assert display["mag_vmax"] == display["peak_mag_vmax"] == stats["mag_p99.9"]
    assert display["surface_mag_vmax"] == stats["surface_mag_p99.9"]
    assert colour.normaliser_for(colour.DisplayKind.MAG, display, False).vmax > 0


def test_material(store: Prepared) -> None:
    """Vs codes decode to the analytic model within half a code; the Vs pyramid
    is the log-mean; Vp is kept as its maximum."""
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, z = analytic.node_xyz(i, j, k)
    vs = analytic.vs(x, y, z)
    with ViewStore(store.path) as view:
        attrs = view.vs_attrs()
        assert attrs is not None
        assert attrs["min"] < attrs["p1"] < attrs["p99"] < attrs["max"]
        assert attrs["min"] == pytest.approx(vs.min(), rel=1e-6)
        assert attrs["vp_max"] == pytest.approx(analytic.vp(x, y, z).max(), rel=1e-6)
        half = 0.5 * math.log10(attrs["max"] / attrs["min"]) / 255 * (1 + 1e-6)
        plane = view.vs_plane(Axis.Z, 5)
        assert plane is not None
        assert np.abs(np.log10(plane / vs[..., 5])).max() <= half
        surface = view.surface_vs()
        assert surface is not None
        assert np.abs(np.log10(surface / vs[..., 0])).max() <= half
        vs1 = view.vs_plane(Axis.Z, 2, level=1)
        log_vs = np.log10(vs.astype(np.float32)).astype(np.float32)
        assert vs1 is not None
        expected = 10 ** _mean2(_mean2(log_vs, 0), 1)[..., 2]
        assert np.abs(np.log10(vs1 / expected)).max() <= half + 1e-6


def test_rupture_round_trips(store: Prepared) -> None:
    """The rupture products read back as `rupture_products` computes them."""
    assert store.fields is not None
    with ViewStore(store.path) as view:
        got = view.rupture()
        assert view.rupture() is got  # cached
    assert got is not None
    expected = rp.rupture_products(
        rp.read_rupture(store.fields.path),
        read_case(store.case.input_path).georef,
        frame_dt_s=analytic.FRAME_DT_S,
        prefilter=read_case(store.case.input_path).prefilter,
    )
    assert list(got.segments) == ["alpha", "beta"]
    for name, seg in expected.segments.items():
        for field in dataclasses.fields(seg):
            np.testing.assert_array_equal(
                getattr(got.segments[name], field.name), getattr(seg, field.name)
            )
    assert got.moment_rate.shape == got.moment_time_s.shape
    assert got.moment_rate.sum() * rp.read_rupture(
        store.fields.path
    ).dt_s == pytest.approx(got.m0_nm["sw4"], rel=1e-3)
    assert got.m0_nm["generator"] == pytest.approx(expected.m0_nm["generator"])
    assert "sw4" in got.m0_nm


# ==========================================================================
# Presets and inputs
# ==========================================================================


def test_small_preset(
    fake_case: fake_sw4.FakeCase, magnitude: np.ndarray, tmp_path: Path
) -> None:
    """small: per-node max of mag over 0.5 s windows, full depth, peaks unchanged."""
    # frames_per_block 7 is rounded up to whole 5-frame windows.
    prepared = run_prepare(
        fake_case, tmp_path / "s.svs.h5", preset="small", frames_per_block=7
    )
    stride = round(0.5 / analytic.FRAME_DT_S)
    with ViewStore(prepared.path) as view:
        assert view.layout.time_stride == stride == 5
        assert view.layout.time_aggregate == view.time_aggregate == "max"
        assert view.level_shape(0) == (analytic.NI, analytic.NJ, analytic.NK)
        np.testing.assert_allclose(
            view.meta.frame_times_s, analytic.frame_times()[stride - 1 :: stride]
        )
        envelope = magnitude.reshape(-1, stride, *magnitude.shape[1:]).max(axis=1)
        for n in (0, 3, len(envelope) - 1):
            expected = fmt.compand(envelope[n], view.vref, view.vclip, view.decades)
            np.testing.assert_array_equal(view.volume_codes(n, 0), expected)
        np.testing.assert_allclose(
            view.frame_max(), envelope.reshape(len(envelope), -1).max(axis=1), rtol=1e-6
        )
        peak = fmt.compand(magnitude.max(axis=0), view.vref, view.vclip, view.decades)
        got = view.codes(PEAK0, (slice(None),) * 3)
        np.testing.assert_array_equal(got, peak)
    with h5py.File(prepared.path) as file:
        assert file.attrs[fmt.ATTR_TIME_STRIDE] == stride
        assert file.attrs[fmt.ATTR_TIME_AGGREGATE] == "max"
    assert validate_store(prepared.path) == []


def test_small_layout_partial_window() -> None:
    """The last window may be partial; its stored time is its last frame's."""
    layout = lay.Layout.create("small", (4, 4, 4), 0.1)
    assert (layout.time_stride, layout.time_aggregate) == (5, "max")
    np.testing.assert_array_equal(layout.window_starts(12), [0, 5, 10])
    np.testing.assert_array_equal(layout.stored_frames(12), [4, 9, 11])
    mag = np.arange(12, dtype=np.float32)[:, None]
    np.testing.assert_array_equal(lay.window_max(mag, [0, 5, 10])[:, 0], [4, 9, 11])
    default = lay.Layout.create("default", (4, 4, 4), 0.1)
    np.testing.assert_array_equal(default.stored_frames(3), [0, 1, 2])
    assert default.time_aggregate == "none"
    assert lay.Layout.create("small", (4, 4, 4), 0.3).time_stride == 2
    with pytest.raises(ValueError, match="frame_dt_s"):
        lay.Layout.create("small", (4, 4, 4), 0.0)


def test_noise_aware_floor(make_fake_case: FakeFactory, tmp_path: Path) -> None:
    """The floor is max(vref 10^-4, the ZFP tolerance)."""
    case = make_fake_case(zfp="accuracy")
    prepared = run_prepare(case, tmp_path / "z.svs.h5")
    tolerance = 2.0 ** math.floor(math.log2(fake_sw4.ZFP_ACCURACY_M_S))
    report = prepared.report
    assert report.input_tolerance == tolerance
    assert report.decades == fmt.effective_decades(report.vref, tolerance)
    assert report.floor == pytest.approx(max(report.vref * 1e-4, tolerance), rel=1e-12)
    with h5py.File(prepared.path) as file:
        assert file.attrs[fmt.ATTR_INPUT_TOLERANCE] == tolerance
        assert file[VOL0].attrs[fmt.ATTR_DECADES] == report.decades
    with ViewStore(prepared.path) as view:
        assert view.input_tolerance == tolerance
        expanded = view.read(PEAK0, (slice(None),) * 3)
        floor = view.vref * 10**-report.decades
        assert expanded[expanded > 0].min() >= floor * (1 - 1e-6)


def test_finer_input_is_decimated(
    make_fake_case: FakeFactory, magnitude: np.ndarray, tmp_path: Path
) -> None:
    """An input finer than finest_spacing_m is decimated to level 0.

    The fake grid is at 200 m, so asking for 400 m makes it the finer input:
    level 0 keeps every second node of the magnitude low-passed by
    ``[1, 2, 1] / 4`` around it (so stored node m sits on source node 2m), the
    surface the same in i and j, material follows, the pyramid builds on it.
    """
    case = make_fake_case()
    prepared = run_prepare(case, tmp_path / "d.svs.h5", finest_spacing_m=400.0)
    assert validate_store(prepared.path) == []
    assert any("decimated by 2" in w for w in prepared.report.warnings)
    with h5py.File(prepared.path) as handle:
        attrs = handle.attrs
        assert attrs[fmt.ATTR_H_M] == 400.0 and attrs[fmt.ATTR_SOURCE_H_M] == 200.0
        assert list(attrs[fmt.ATTR_SOURCE_FACTORS]) == [2, 2, 2]
        assert tuple(attrs[fmt.ATTR_SHAPE]) == (20, 18, 10)
        vs0 = fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=0)
        assert handle[vs0].shape == (20, 18, 10)
        assert handle["/peak/surface_mag"].shape == (20, 18)
    with ViewStore(prepared.path) as view:
        assert view.source_factors == (2, 2, 2)
        vref, vclip = view.vref, view.vclip
        for frame in (0, 31):
            level0 = _centred2(_centred2(_centred2(magnitude[frame], 0), 1), 2)
            np.testing.assert_array_equal(
                view.volume_codes(frame, 0), fmt.compand(level0, vref, vclip)
            )
            top = _centred2(_centred2(magnitude[frame][..., 0], 0), 1)
            np.testing.assert_array_equal(
                view.surface_codes(slice(frame, frame + 1))[0],
                fmt.compand(top, vref, vclip),
            )
    # A coarser input keeps its spacing.
    assert lay.source_factor(200.0, 200.0) == 1
    assert lay.source_factor(50.0, 200.0) == 4
    assert lay.source_factor(60.0, 200.0) == 4
    assert lay.source_factor(25.0, 0.0) == 1


def test_curvilinear_input_in_index_space(
    make_fake_case: FakeFactory, tmp_path: Path
) -> None:
    """A curvilinear .ssi is stored in index space with the /grid datasets."""
    case = make_fake_case(topography=True)
    prepared = run_prepare(case, tmp_path / "t.svs.h5")
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, _ = analytic.node_xyz(i, j, k)
    nk_top = round(analytic.REFINEMENT_Z_M / analytic.H_M) + 1
    z = analytic.curvilinear_z(x, y, k, nk_top)
    with ViewStore(prepared.path) as view:
        assert view.meta.curvilinear
        np.testing.assert_allclose(
            view.layer_depths(), z.reshape(-1, analytic.NK).mean(axis=0), rtol=1e-5
        )
        assert view.meta.grid.h_m == analytic.H_M
        assert view.vs_plane(Axis.Z, 3) is not None
    with h5py.File(prepared.path, "r") as file:
        np.testing.assert_allclose(
            file[fmt.GRID_SURFACE_ELEVATION_M][()], -z[..., 0], rtol=1e-6
        )
        assert file["/grids/0"].attrs[fmt.ATTR_SURFACE_ELEVATION] == (
            fmt.GRID_SURFACE_ELEVATION_M
        )
        weight = file[fmt.GRID_LAYER_WEIGHT][()]
        depth = file[fmt.GRID_LAYER_DEPTH_M][()]
    # The fake grid is linear in k, so z = depth - (e - mean e) w rebuilds it.
    np.testing.assert_allclose(weight, 1.0 - k[0, 0] / (nk_top - 1), atol=1e-5)
    e = -z[..., 0]
    rebuilt = depth - (e - e.mean())[..., None] * weight
    np.testing.assert_allclose(rebuilt, z, atol=0.05)
    assert validate_store(prepared.path) == []


def test_truncated_inputs_fail_cleanly(
    make_fake_case: FakeFactory, tmp_path: Path
) -> None:
    """Missing chunks, missing frames or a cut file fail without leaving output."""
    case = make_fake_case()
    directory = tmp_path / "run"
    directory.mkdir()
    for path in (case.input_path, *case.volimages.values()):
        target = directory / path.relative_to(case.input_path.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    ssi = directory / "output" / "vol.ssi"
    with h5py.File(case.ssi_path) as source, h5py.File(ssi, "w") as target:
        for name in source:
            data = source[name]
            if name.startswith("vel_"):
                out = target.create_dataset(
                    name, shape=data.shape, dtype=data.dtype, chunks=(10, 20, 18, 20)
                )
                out[:30] = data[:30]
            else:
                target.create_dataset(name, data=data[()])
    copy = dataclasses.replace(case, input_path=directory / "case.in", ssi_path=ssi)
    out = tmp_path / "out" / "x.svs.h5"
    out.parent.mkdir()
    with pytest.raises(pp.PrepareError, match="truncated"):
        run_prepare(copy, out)
    assert list(out.parent.iterdir()) == []
    with h5py.File(case.ssi_path) as source, h5py.File(ssi, "w") as target:
        for name in source:
            data = source[name][()]
            target.create_dataset(
                name, data=data[:50] if name.startswith("vel_") else data
            )
    with pytest.raises(pp.PrepareError, match="50 frames"):
        run_prepare(copy, out)
    ssi.write_bytes(case.ssi_path.read_bytes()[:5000])
    with pytest.raises(pp.PrepareError, match="Cannot read"):
        run_prepare(copy, out)
    assert list(out.parent.iterdir()) == []


def test_refuses_to_overwrite_and_overwrites(store: Prepared, tmp_path: Path) -> None:
    """An existing output is kept unless overwrite is set, then replaced atomically."""
    before = store.path.stat().st_mtime_ns
    with pytest.raises(FileExistsError):
        run_prepare(store.case, store.path)
    assert store.path.stat().st_mtime_ns == before
    out = tmp_path / "o.svs.h5"
    out.write_bytes(b"old")
    run_prepare(store.case, out, overwrite=True)
    assert h5py.is_hdf5(out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["o.svs.h5"]


@pytest.mark.parametrize(
    ("options", "message"),
    [({"preset": "huge"}, "huge"), ({"memory_gb": 0.01}, "memory_gb")],
)
def test_unsupported_options(
    fake_case: fake_sw4.FakeCase, tmp_path: Path, options: dict[str, Any], message: str
) -> None:
    """Options the writer does not support fail before anything is written."""
    with pytest.raises(pp.PrepareError, match=message):
        run_prepare(fake_case, tmp_path / "x.svs.h5", **options)
    assert list(tmp_path.iterdir()) == []


def test_displacement_ssi_is_refused(
    make_fake_case: FakeFactory, tmp_path: Path
) -> None:
    """A .ssi of displacement (step-like point source) cannot give velocity."""
    with pytest.raises(pp.PrepareError, match="displacement"):
        run_prepare(make_fake_case(source="point_step"), tmp_path / "x.svs.h5")


def test_sigterm_becomes_an_exception() -> None:
    """SIGTERM inside prepare raises, so the temporary file is removed."""
    with pytest.raises(pp.PrepareInterruptedError), pp._terminate_cleanly():
        os.kill(os.getpid(), signal.SIGTERM)


def test_spectral_f_max_without_a_prefilter(
    make_fake_case: FakeFactory, tmp_path: Path
) -> None:
    """A point source has no prefilter: f_max comes from the spectrum."""
    prepared = run_prepare(make_fake_case(source="point_pulse"), tmp_path / "p.svs.h5")
    assert 0 < prepared.report.f_max_hz < 0.5 / analytic.FRAME_DT_S
    with h5py.File(prepared.path) as handle:
        assert handle.attrs[fmt.ATTR_F_MAX_SOURCE] == "spectrum"


# ==========================================================================
# The companding and the layout's pieces
# ==========================================================================


def test_compand_special_values() -> None:
    """Floor, zero, negative, NaN and infinities get the documented codes."""
    vref, vclip = 0.2, 0.5
    floor = vref * 10.0**-fmt.DECADES
    codes = fmt.compand(
        [
            0.0,
            -0.0,
            -1.0,
            math.nan,
            math.inf,
            -math.inf,
            floor * 0.999,
            vclip,
            2 * vclip,
        ],
        vref,
        vclip,
    )
    assert codes.tolist() == [0, 0, 0, 0, 255, 0, 0, 255, 255]
    assert fmt.compand(floor * 1.001, vref, vclip) == 1
    assert fmt.expand(0, vref, vclip) == 0.0
    assert fmt.expand(1, vref, vclip) == pytest.approx(floor)
    assert fmt.expand(255, vref, vclip) == pytest.approx(vclip)


def test_compand_round_trip_within_one_code() -> None:
    """Codes are monotonic in the value and the inverse lands within half a step."""
    vref, vclip = 0.01238, 0.122
    values = np.logspace(math.log10(vref) - 3.9999, math.log10(vclip), 20000)
    codes = fmt.compand(values, vref, vclip)
    assert np.all(np.diff(codes.astype(int)) >= 0)
    assert set(range(2, 255)) <= set(codes.tolist())
    span = fmt.DECADES + math.log10(vclip / vref)
    error = np.abs(np.log10(fmt.expand(codes, vref, vclip)) - np.log10(values))
    assert error.max() <= 0.5 * span / 254 + 1e-12


@pytest.mark.parametrize(
    ("shape", "factors"),
    [
        ((161, 161, 71), [(1, 1, 1)]),
        ((401, 451, 77), [(1, 1, 1), (2, 2, 2)]),
        ((2000, 2000, 100), [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 4)]),
        ((40, 36, 20), [(1, 1, 1), (2, 2, 1)]),
    ],
)
def test_pyramid_factors(shape: tuple[int, int, int], factors: list) -> None:
    """The rule halves axes that keep 16 nodes, up to 2 M values (8000 for the fake grid)."""
    bound = 8000 if shape == (40, 36, 20) else fmt.PYRAMID_MAX_VALUES
    assert lay.pyramid_factors(shape, bound) == factors


def test_halve_and_clipped() -> None:
    """halve is a 2-node mean per halving axis with the last node repeated."""
    a = np.arange(5 * 4 * 3, dtype=np.float32).reshape(5, 4, 3)
    out = lay.halve(a, (2, 1, 2))
    assert out.shape == (3, 4, 2)
    assert out[2, 0, 1] == a[4, 0, 2]
    assert out[0, 1, 0] == pytest.approx(a[0:2, 1, 0:2].mean())
    assert lay.clipped((1, 64, 64, 32), (9, 40, 100, 20)) == (1, 40, 64, 20)


def test_layout_json_round_trips() -> None:
    """Layout.to_json and from_json agree; small windows 0.5 s at full depth."""
    layout = lay.Layout.create("small", (401, 451, 77), 0.05)
    assert layout.level0_nk == 77 and layout.time_stride == 10
    assert lay.Layout.from_json(layout.to_json()) == layout
    with pytest.raises(ValueError, match="nope"):
        lay.Layout.create("nope", (1, 1, 1), 1.0)


# --- The volume from level 1, without a slab ------------------------------------


@pytest.fixture(scope="session")
def coded_store(
    fake_case: fake_sw4.FakeCase,
    fields: fake_rupture.FakeFields,
    tmp_path_factory: pytest.TempPathFactory,
) -> Prepared:
    """The default fake case without a slab (volume and Vs from level 1)."""
    out = tmp_path_factory.mktemp("coded") / "case.svs.h5"
    return run_prepare(fake_case, out, fields=fields, slab_depth_m=0.0)


def test_volume_finest_level_layout(coded_store: Prepared, store: Prepared) -> None:
    """Level 0 is gone but for the surface; the store validates."""
    assert pp.VOLUME_FINEST_LEVEL == 1
    report = coded_store.report
    assert report.levels == 2 and report.volume_finest_level == 1
    assert validate_store(coded_store.path) == []
    with h5py.File(coded_store.path, "r") as file:
        assert int(file.attrs[fmt.ATTR_VOLUME_FINEST_LEVEL]) == 1
        assert VOL0 not in file and PEAK0 not in file
        assert fmt.ATTR_LEVEL0_NK not in file["/grids/0"].attrs
        assert file[VOL1].shape[1:] == (20, 18, 20)
        assert file[fmt.SURFACE.format(level=0, field="mag")].shape[1:] == (40, 36)
        peak = file[PEAK]
        assert peak.shape == (20, 18, 20)
        assert list(peak.attrs[fmt.ATTR_FACTORS]) == [2, 2, 1]
        assert file[SURFACE_PEAK].shape == (40, 36)
        assert fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=0) not in file
        codes = file[fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=1)]
        assert codes.dtype == np.uint8 and codes.shape == (20, 18, 20)
        assert file[fmt.MATERIAL_VS_SURFACE_CODE].shape == (40, 36)
    # The rigidity moment is computed from the volimages, unchanged by the slab.
    assert report.m0_sw4_nm == store.report.m0_sw4_nm
    assert report.bytes_by_group["/grids"] < store.report.bytes_by_group["/grids"]
    with ViewStore(coded_store.path) as view:
        assert view.volume_finest_level == 1 and view.level0_layers() == 0
        assert VOL0 not in view.coded_paths()


def test_volume_codes_match_full_store(coded_store: Prepared, store: Prepared) -> None:
    """Level 1 and every surface level are the same codes as the slab store's."""
    with ViewStore(coded_store.path) as new, ViewStore(store.path) as old:
        np.testing.assert_array_equal(new.volume_codes(7, 1), old.volume_codes(7, 1))
        for level in range(2):
            np.testing.assert_array_equal(
                new.surface_codes(slice(0, 5), level),
                old.surface_codes(slice(0, 5), level),
            )
        # The level-1 peak is the block mean of the level-0 peaks.
        full = old.read(PEAK0, [slice(None)] * 3)
        expected = _mean2(_mean2(full, 0), 1)
        got = new.read(PEAK, [slice(None)] * 3)
        np.testing.assert_allclose(got, expected, rtol=0.05)


def test_vs_codes_round_trip(coded_store: Prepared, store: Prepared) -> None:
    """Vs codes are the same with or without a slab, which only adds level 0."""
    with ViewStore(coded_store.path) as new, ViewStore(store.path) as old:
        assert new.vs_attrs() == old.vs_attrs()
        for axis, index in ((Axis.Z, 2), (Axis.X, 7)):
            got = new.vs_plane(axis, index, level=1)
            want = old.vs_plane(axis, index, level=1)
            assert got is not None and want is not None
            np.testing.assert_array_equal(got, want)
        surface, want = new.surface_vs(), old.surface_vs()
        assert surface is not None and want is not None and surface.shape == (40, 36)
        np.testing.assert_array_equal(surface, want)
        assert new.vs_plane(Axis.Z, 2, level=0) is None
        assert old.vs_plane(Axis.Z, 2, level=0) is not None


def test_volume_finest_level_falls_back_on_one_level(
    fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """A single-level grid stores the volume at level 0, with a warning, and Vs codes."""
    got = run_prepare(
        fake_case, tmp_path / "one.svs.h5", pyramid_max_values=fmt.PYRAMID_MAX_VALUES
    )
    assert got.report.levels == 1 and got.report.volume_finest_level == 0
    assert any("volume starts at level 0" in w for w in got.report.warnings)
    assert validate_store(got.path) == []
    with h5py.File(got.path, "r") as file:
        assert int(file.attrs[fmt.ATTR_VOLUME_FINEST_LEVEL]) == 0
        assert file[VOL0].shape[1:] == (analytic.NI, analytic.NJ, analytic.NK)
        assert fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=0) in file


def test_volume_finest_level_rejects_negative() -> None:
    """A negative level is an error."""
    with pytest.raises(ValueError, match="volume_finest_level"):
        lay.Layout.create("default", (40, 36, 20), volume_finest_level=-1)


def test_validator_volume_finest_level(coded_store: Prepared, tmp_path: Path) -> None:
    """The validator follows the attribute: a missing level or a bad value is reported."""
    path = tmp_path / "bad.svs.h5"
    path.write_bytes(coded_store.path.read_bytes())
    with h5py.File(path, "r+") as file:
        file["/grids/0"].attrs[fmt.ATTR_VOLUME_FINEST_LEVEL] = 0
    assert any(f"{VOL0} is missing" in p for p in validate_store(path))
    with h5py.File(path, "r+") as file:
        file.attrs[fmt.ATTR_VOLUME_FINEST_LEVEL] = 2
    assert any("volume_finest_level" in p for p in validate_store(path))
