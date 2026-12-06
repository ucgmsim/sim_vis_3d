"""``prepare`` on the fake SW4 case, checked exactly against `analytic`; the layout's pieces."""

import dataclasses
import json
import math
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import analytic
import fake_rupture
import fake_sw4
import h5py
import numpy as np
import pytest
from conftest import QUICK, prepare_fake

from sim_vis_3d import rupture as rp
from sim_vis_3d.geometry import Axis
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.verify import verify_store
from sim_vis_3d.store.viewstore import ViewStore
from sim_vis_3d.sw4.case import read_case
from sim_vis_3d.sw4.ssi import SsiFile

FakeFactory = Callable[..., fake_sw4.FakeCase]
StoreFactory = Callable[..., pp.PrepareReport]

VOL0 = fmt.GRIDS_VOLUME.format(grid=0, level=0)
VOL1 = fmt.GRIDS_VOLUME.format(grid=0, level=1)
PEAK = fmt.GRIDS_PEAK.format(grid=0)
PEAK0 = fmt.GRIDS_PEAK_LEVEL0.format(grid=0)
SURFACE_PEAK = fmt.SURFACE_PEAK
MAGNITUDE = analytic.magnitude()


@pytest.fixture(scope="session")
def store(make_store: StoreFactory) -> pp.PrepareReport:
    """The default fake case, default preset, with its rupture."""
    return make_store(rupture=True)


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


def test_report(store: pp.PrepareReport) -> None:
    """The JSON report names the output and its size."""
    record = json.loads(pp.report_json(store))
    assert record["output"] == str(store.output)
    assert record["bytes_written"] == store.output.stat().st_size


def test_root_attributes_and_layout(store: pp.PrepareReport) -> None:
    """Root attributes describe the run, the layout JSON round-trips."""
    with h5py.File(store.output) as handle:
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


def test_store_validates_and_chunk_tables_match(store: pp.PrepareReport) -> None:
    """The store passes the schema; every chunk-table row matches libhdf5."""
    assert verify_store(store.output) == []


def test_statistics_and_companding(store: pp.PrepareReport) -> None:
    """Statistics, vref and vclip follow from the per-node peaks."""
    peak = MAGNITUDE.max(axis=0).astype(np.float64)
    p50, p99, p999 = np.percentile(peak, [50, 99, 99.9])
    with ViewStore(store.output) as view:
        stats = view.meta.stats
        np.testing.assert_allclose(
            view.frame_max(), MAGNITUDE.max(axis=(1, 2, 3)), rtol=1e-7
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


def test_display_attributes(store: pp.PrepareReport) -> None:
    """The stored display kinds have vmax = p99.9."""
    with ViewStore(store.output) as view:
        display, stats = view.meta.display, view.meta.stats
    assert display["mag_vmax"] == display["peak_mag_vmax"] == stats["mag_p99.9"]
    assert display["surface_mag_vmax"] == stats["surface_mag_p99.9"]
    assert display["mag_vmax"] > 0


def test_material(store: pp.PrepareReport) -> None:
    """Vs codes decode to the analytic model within half a code; the Vs pyramid
    is the log-mean; Vp is kept as its maximum."""
    x, y, z = analytic.grid_xyz()
    vs = analytic.vs(x, y, z)
    with ViewStore(store.output) as view:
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


def test_rupture_round_trips(
    store: pp.PrepareReport,
    fake_case: fake_sw4.FakeCase,
    fields: fake_rupture.FakeFields,
) -> None:
    """The rupture products read back as `rupture_products` computes them."""
    rupture = rp.read_rupture(fields.path)
    case = read_case(fake_case.input_path)
    with ViewStore(store.output) as view:
        got = view.rupture()
        assert view.rupture() is got  # cached
    assert got is not None
    expected = rp.rupture_products(
        rupture,
        case.georef,
        frame_dt_s=analytic.FRAME_DT_S,
        prefilter=case.prefilter,
    )
    assert list(got.segments) == ["alpha", "beta"]
    for name, seg in expected.segments.items():
        for field in dataclasses.fields(seg):
            np.testing.assert_array_equal(
                getattr(got.segments[name], field.name), getattr(seg, field.name)
            )
    assert got.moment_rate.shape == got.moment_time_s.shape
    assert got.moment_rate.sum() * rupture.dt_s == pytest.approx(
        got.m0_nm["sw4"], rel=1e-3
    )
    assert got.m0_nm["generator"] == pytest.approx(expected.m0_nm["generator"])
    assert set(got.m0_nm) == {"generator", "sw4"}
    # Against what the fake fields file holds, with format.py's dtypes.
    slip_moment = sum(
        float(
            np.sum((fake_rupture.RIGIDITY_PA * s.area_km2 * 1e6 * s.slip_m)[s.occupied])
        )
        for s in fields.segments
    )
    assert got.m0_nm["generator"] == pytest.approx(slip_moment, rel=1e-12)
    np.testing.assert_allclose(np.diff(got.moment_time_s), rupture.dt_s)
    assert got.slip_max_m == max(float(np.nanmax(s.slip_m)) for s in fields.segments)
    for written in fields.segments:
        quads = got.segments[written.name]
        assert quads.slip_m.shape == (got.slip_time_s.size, int(written.occupied.sum()))
        for array in (quads.slip_m, quads.final_slip_m, quads.onset_s):
            assert array.dtype == np.float32
        np.testing.assert_allclose(
            quads.final_slip_m, written.slip_m[written.occupied], rtol=1e-6
        )
        np.testing.assert_allclose(
            quads.onset_s, written.onset_s[written.occupied], rtol=1e-6
        )
        assert quads.slip_m.max() <= got.slip_max_m * (1 + 1e-3)
        levels, lines = got.isochrones[written.name]
        assert levels.dtype == np.float64 and len(lines) == levels.size


# ==========================================================================
# Presets and inputs
# ==========================================================================


def test_small_preset(make_store: StoreFactory) -> None:
    """small: per-node max of mag over 0.5 s windows, full depth, peaks unchanged."""
    # frames_per_block 7 is rounded up to whole 5-frame windows.
    prepared = make_store(preset="small", frames_per_block=7)
    stride = round(0.5 / analytic.FRAME_DT_S)
    with ViewStore(prepared.output) as view:
        assert view.layout.time_stride == stride == 5
        assert view.layout.time_aggregate == view.time_aggregate == "max"
        assert view.level_shape(0) == (analytic.NI, analytic.NJ, analytic.NK)
        np.testing.assert_allclose(
            view.meta.frame_times_s, analytic.frame_times()[stride - 1 :: stride]
        )
        envelope = MAGNITUDE.reshape(-1, stride, *MAGNITUDE.shape[1:]).max(axis=1)
        for n in (0, 3, len(envelope) - 1):
            expected = fmt.compand(envelope[n], view.vref, view.vclip, view.decades)
            np.testing.assert_array_equal(view.volume_codes(n, 0), expected)
        np.testing.assert_allclose(
            view.frame_max(), envelope.reshape(len(envelope), -1).max(axis=1), rtol=1e-6
        )
        peak = fmt.compand(MAGNITUDE.max(axis=0), view.vref, view.vclip, view.decades)
        got = view.codes(PEAK0, (slice(None),) * 3)
        np.testing.assert_array_equal(got, peak)
    with h5py.File(prepared.output) as file:
        assert file.attrs[fmt.ATTR_TIME_STRIDE] == stride
        assert file.attrs[fmt.ATTR_TIME_AGGREGATE] == "max"
    assert verify_store(prepared.output) == []


def test_small_layout_partial_window(tmp_path: Path) -> None:
    """12 frames in 5-frame windows: the last window is partial, its stored
    time is its last frame's and it holds the max over its two frames."""
    case = fake_sw4.write_fake_allgrids_case(
        tmp_path / "case",
        stack=(fake_sw4.GridSpec(400.0, 2000.0),),
        topography=False,
        nt=12,
    )
    out = tmp_path / "small.svs.h5"
    pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        options=dataclasses.replace(QUICK, preset="small"),
    )
    with ViewStore(out) as view, SsiFile(case.ssi_path) as ssi:
        np.testing.assert_allclose(
            view.meta.frame_times_s, case.times_s[[4, 9, 11]], rtol=1e-12
        )
        last = fake_sw4.read_magnitude(ssi, slice(10, 12)).max(axis=0)
        expected = fmt.compand(last, view.vref, view.vclip, view.decades)
        assert np.abs(view.volume_codes(2, 0).astype(int) - expected).max() <= 1
    # A zero frame interval has no windows.
    with pytest.raises(ValueError, match="frame_dt_s"):
        lay.Layout.create("small", (4, 4, 4), 0.0)


def test_noise_aware_floor(make_fake_case: FakeFactory, tmp_path: Path) -> None:
    """The floor is max(vref 10^-4, the ZFP tolerance)."""
    case = make_fake_case(zfp="accuracy")
    report = prepare_fake(case, tmp_path / "z.svs.h5")
    tolerance = 2.0 ** math.floor(math.log2(fake_sw4.ZFP_ACCURACY_M_S))
    assert report.input_tolerance == tolerance
    assert report.decades == fmt.effective_decades(report.vref, tolerance)
    assert report.floor == pytest.approx(max(report.vref * 1e-4, tolerance), rel=1e-12)
    with h5py.File(report.output) as file:
        assert file.attrs[fmt.ATTR_INPUT_TOLERANCE] == tolerance
        assert file[VOL0].attrs[fmt.ATTR_DECADES] == report.decades
    with ViewStore(report.output) as view:
        assert view.input_tolerance == tolerance
        expanded = view.read(PEAK0, (slice(None),) * 3)
        floor = view.vref * 10**-report.decades
        assert expanded[expanded > 0].min() >= floor * (1 - 1e-6)


def test_curvilinear_input_in_index_space(make_store: StoreFactory) -> None:
    """A curvilinear .ssi is stored in index space with the /grid datasets."""
    prepared = make_store({"topography": True})
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, _ = analytic.node_xyz(i, j, k)
    nk_top = round(analytic.REFINEMENT_Z_M / analytic.H_M) + 1
    z = analytic.curvilinear_z(x, y, k, nk_top)
    with ViewStore(prepared.output) as view:
        assert view.meta.curvilinear
        np.testing.assert_allclose(
            view.layer_depths(), z.reshape(-1, analytic.NK).mean(axis=0), rtol=1e-5
        )
        assert view.meta.grid.h_m == analytic.H_M
        assert view.vs_plane(Axis.Z, 3) is not None
    with h5py.File(prepared.output, "r") as file:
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
    assert verify_store(prepared.output) == []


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
        prepare_fake(copy, out)
    assert list(out.parent.iterdir()) == []
    with h5py.File(case.ssi_path) as source, h5py.File(ssi, "w") as target:
        for name in source:
            data = source[name][()]
            target.create_dataset(
                name, data=data[:50] if name.startswith("vel_") else data
            )
    with pytest.raises(pp.PrepareError, match="50 frames"):
        prepare_fake(copy, out)
    ssi.write_bytes(case.ssi_path.read_bytes()[:5000])
    with pytest.raises(pp.PrepareError, match="Cannot read"):
        prepare_fake(copy, out)
    assert list(out.parent.iterdir()) == []


def test_refuses_to_overwrite_and_overwrites(
    store: pp.PrepareReport, fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """An existing output is kept unless overwrite is set, then replaced atomically."""
    before = store.output.stat().st_mtime_ns
    with pytest.raises(FileExistsError):
        prepare_fake(fake_case, store.output)
    assert store.output.stat().st_mtime_ns == before
    out = tmp_path / "o.svs.h5"
    out.write_bytes(b"old")
    prepare_fake(fake_case, out, overwrite=True)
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
        prepare_fake(fake_case, tmp_path / "x.svs.h5", **options)
    assert list(tmp_path.iterdir()) == []


def test_displacement_ssi_is_refused(
    make_fake_case: FakeFactory, tmp_path: Path
) -> None:
    """A .ssi of displacement (step-like point source) cannot give velocity."""
    with pytest.raises(pp.PrepareError, match="displacement"):
        prepare_fake(make_fake_case(source="point_step"), tmp_path / "x.svs.h5")


def test_sigterm_leaves_no_output(fake_case: fake_sw4.FakeCase, tmp_path: Path) -> None:
    """SIGTERM while ``sim-vis-3d prepare`` writes exits non-zero, leaving nothing."""
    out = tmp_path / "out" / "x.svs.h5"
    out.parent.mkdir()
    command = [
        str(Path(sys.executable).with_name("sim-vis-3d")),
        "prepare",
        str(fake_case.input_path),
        "--ssi",
        str(fake_case.ssi_path),
        "-o",
        str(out),
        "--workers",
        "1",
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        deadline = time.monotonic() + 60
        while not any(out.parent.iterdir()):
            assert process.poll() is None, "prepare finished before writing was seen"
            assert time.monotonic() < deadline
            time.sleep(0.005)
        process.send_signal(signal.SIGTERM)
        code = process.wait(timeout=60)
    finally:
        process.kill()
    if code == 0:
        # ~4% of runs: the signal lands in a GC callback and is lost (see
        # test_sigterm_during_garbage_collection_is_not_lost); prepare completes.
        pytest.xfail("SIGTERM lost in a GC callback; prepare finished the store")
    assert list(out.parent.iterdir()) == []


SIGTERM_IN_A_FINALIZER = """
import os, signal, sys, weakref
from pathlib import Path
from sim_vis_3d.store import prepare as pp

def arm():
    garbage = type("Cycle", (), {})()
    garbage.self = garbage  # freed only by the cyclic garbage collector
    weakref.finalize(garbage, fire)

def fire():
    if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        arm()  # prepare has not started: wait for the next collection
        return
    Path(sys.argv[3] + ".fired").touch()
    os.kill(os.getpid(), signal.SIGTERM)
    sum(range(1000))  # the Python handler runs here, inside the callback

arm()
pp.prepare(*map(Path, sys.argv[1:4]), options=pp.PrepareOptions(workers=1))
"""
"""Sends SIGTERM to itself from a garbage-collector callback during `prepare`."""


@pytest.mark.xfail(
    strict=True,
    reason="BUG: prepare's SIGTERM handler raises PrepareInterruptedError, which"
    " Python swallows ('Exception ignored') when the signal is handled inside a"
    " weakref/GC callback; prepare then completes, writes the store and exits 0."
    " Seen in ~4% of SIGTERMs to a real `sim-vis-3d prepare`.",
)
def test_sigterm_during_garbage_collection_is_not_lost(
    fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """SIGTERM handled inside a GC callback still stops prepare, leaving nothing."""
    out = tmp_path / "out" / "x.svs.h5"
    out.parent.mkdir()
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            SIGTERM_IN_A_FINALIZER,
            str(fake_case.input_path),
            str(fake_case.ssi_path),
            str(out),
        ],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert Path(f"{out}.fired").exists(), "the finalizer never ran inside prepare"
    Path(f"{out}.fired").unlink()
    assert process.returncode != 0
    assert list(out.parent.iterdir()) == []


def test_spectral_f_max_without_a_prefilter(
    make_fake_case: FakeFactory, tmp_path: Path
) -> None:
    """A point source has no prefilter: f_max comes from the spectrum."""
    prepared = prepare_fake(make_fake_case(source="point_pulse"), tmp_path / "p.svs.h5")
    assert 0 < prepared.f_max_hz < 0.5 / analytic.FRAME_DT_S
    with h5py.File(prepared.output) as handle:
        assert handle.attrs[fmt.ATTR_F_MAX_SOURCE] == "spectrum"


# ==========================================================================
# The companding and the layout's pieces
# ==========================================================================


# --- The volume from level 1, without a slab ------------------------------------


@pytest.fixture(scope="session")
def coded_store(make_store: StoreFactory) -> pp.PrepareReport:
    """The default fake case without a slab (volume and Vs from level 1)."""
    return make_store(rupture=True, slab_depth_m=0.0)


def test_volume_finest_level_layout(
    coded_store: pp.PrepareReport, store: pp.PrepareReport
) -> None:
    """Level 0 is gone but for the surface; the store validates."""
    assert pp.VOLUME_FINEST_LEVEL == 1
    report = coded_store
    assert report.levels == 2 and report.volume_finest_level == 1
    assert verify_store(coded_store.output) == []
    with h5py.File(coded_store.output, "r") as file:
        assert int(file.attrs[fmt.ATTR_VOLUME_FINEST_LEVEL]) == 1
        assert VOL0 not in file and PEAK0 not in file
        assert fmt.ATTR_LEVEL0_NK not in file["/grids/0"].attrs
        assert file[VOL1].shape[1:] == (20, 18, 20)
        assert file[fmt.SURFACE.format(level=0)].shape[1:] == (40, 36)
        peak = file[PEAK]
        assert peak.shape == (20, 18, 20)
        assert list(peak.attrs[fmt.ATTR_FACTORS]) == [2, 2, 1]
        assert file[SURFACE_PEAK].shape == (40, 36)
        assert fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=0) not in file
        codes = file[fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=1)]
        assert codes.dtype == np.uint8 and codes.shape == (20, 18, 20)
        assert file[fmt.MATERIAL_VS_SURFACE_CODE].shape == (40, 36)
    # The rigidity moment is computed from the volimages, unchanged by the slab.
    assert report.m0_sw4_nm == store.m0_sw4_nm
    assert report.bytes_by_group["/grids"] < store.bytes_by_group["/grids"]
    with ViewStore(coded_store.output) as view:
        assert view.volume_finest_level == 1 and view.level0_layers() == 0
        assert VOL0 not in view.coded_paths()


def test_volume_finest_level_falls_back_on_one_level(
    fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """A single-level grid stores the volume at level 0, with a warning, and Vs codes."""
    got = prepare_fake(
        fake_case, tmp_path / "one.svs.h5", pyramid_max_values=fmt.PYRAMID_MAX_VALUES
    )
    assert got.levels == 1 and got.volume_finest_level == 0
    assert any("volume starts at level 0" in w for w in got.warnings)
    assert verify_store(got.output) == []
    with h5py.File(got.output, "r") as file:
        assert int(file.attrs[fmt.ATTR_VOLUME_FINEST_LEVEL]) == 0
        assert file[VOL0].shape[1:] == (analytic.NI, analytic.NJ, analytic.NK)
        assert fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=0) in file


def test_volume_finest_level_rejects_negative() -> None:
    """A negative level is an error."""
    with pytest.raises(ValueError, match="volume_finest_level"):
        lay.Layout.create("default", (40, 36, 20), volume_finest_level=-1)


def test_validator_volume_finest_level(
    coded_store: pp.PrepareReport, copy_store: Callable[[Path], Path]
) -> None:
    """The validator follows the attribute: a missing level or a bad value is reported."""
    path = copy_store(coded_store.output)
    with h5py.File(path, "r+") as file:
        file["/grids/0"].attrs[fmt.ATTR_VOLUME_FINEST_LEVEL] = 0
    assert any(f"{VOL0} is missing" in p for p in verify_store(path))
    with h5py.File(path, "r+") as file:
        file.attrs[fmt.ATTR_VOLUME_FINEST_LEVEL] = 2
    assert any("volume_finest_level" in p for p in verify_store(path))
