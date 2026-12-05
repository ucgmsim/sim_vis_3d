"""Store-vs-``.ssi`` and rupture/time-axis checks on the real SW4 case (T2, T3).

Skipped without ``sw4_case/output``. ``prepare`` runs once per session into a
temporary directory (about 30 s, under 2 GB including workers); run this file
under ``scripts/heavy`` so it never overlaps another heavy job. Format 2 keeps
only the velocity magnitude (DESIGN.md §26), so the store is compared with the
``.ssi`` code by code: within one code step of `format.compand` of the
``.ssi``'s own magnitude.
"""

import dataclasses
import os
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import REAL_SSI

from sim_vis_3d.geometry import Axis
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.viewstore import ViewStore
from sim_vis_3d.sw4.case import read_case
from sim_vis_3d.sw4.ssi import SsiFile, frame_times

SW4_LOG_M0_NM = 8.43399e17
"""``Total seismic moment (M0)`` from ``sw4_case/logs/sw4_run.log``."""


@dataclasses.dataclass(frozen=True)
class RealStore:
    """The real case's store and what produced it."""

    report: pp.PrepareReport
    """``prepare``'s report."""
    ssi: Path
    """The .ssi it read."""
    output: Path
    """SW4's output directory."""


@pytest.fixture(scope="session")
def real_store(
    real_case: Path, real_output: Path, tmp_path_factory: pytest.TempPathFactory
) -> RealStore:
    """Prepare the real case once, with its rupture."""
    fields = real_case.parent / "inputs" / "rupture" / "rupture.h5"
    if not fields.exists():
        pytest.skip("the real rupture fields file is not present")
    out = tmp_path_factory.mktemp("real") / "case.svs.h5"
    report = pp.prepare(
        real_case,
        real_output / REAL_SSI,
        out,
        rupture_fields=fields,
        options=pp.PrepareOptions(workers=min(3, os.cpu_count() or 1), memory_gb=5.0),
    )
    return RealStore(report, real_output / REAL_SSI, real_output)


@pytest.fixture
def store(real_store: RealStore) -> Iterator[ViewStore]:
    """A reader of the real store."""
    with ViewStore(real_store.report.output) as reader:
        yield reader


def test_report(real_store: RealStore) -> None:
    """Size, ratio, memory and V1 on the real case."""
    report = real_store.report
    assert report.peak_rss_bytes < 6 * 2**30
    assert report.compression_ratio > 10
    assert report.bytes_written == report.output.stat().st_size
    assert report.quantity_check["median_r_end"] < pp.V1_VELOCITY_MAX_R_END
    assert report.quantity_check["median_r_int"] > pp.V1_VELOCITY_MIN_R_INT
    assert report.f_max_hz == pytest.approx(0.558235)


def test_time_axis(store: ViewStore, real_store: RealStore, real_case: Path) -> None:
    """Stored frame times are SW4's: frame n at (n + 1) x dumpInterval x dt."""
    spec = read_case(real_case).ssi_spec_for(real_store.ssi)
    with SsiFile(real_store.ssi) as ssi:
        expected = frame_times(ssi.header, spec.dump_interval)
    np.testing.assert_allclose(store.meta.frame_times_s, expected, rtol=1e-12)


def test_t2_onset_is_tinit(store: ViewStore, real_case: Path) -> None:
    """T2: every occupied cell's onset equals SW4's TINIT (same C order)."""
    rupture = store.rupture()
    assert rupture is not None
    (segment,) = rupture.segments.values()
    with h5py.File(
        real_case.parent / "inputs" / "rupture" / "rupture_sw4.h5"
    ) as handle:
        tinit = handle["POINTS"]["TINIT"]
    ncols = int(segment.cell_ij[:, 1].max()) + 1
    index = segment.cell_ij[:, 0].astype(np.int64) * ncols + segment.cell_ij[:, 1]
    assert segment.onset_s.size == tinit.size == 7700
    assert np.abs(segment.onset_s - tinit[index]).max() < 1e-6


def test_t3_moment_against_the_log(store: ViewStore) -> None:
    """T3: M0 with SW4's rigidity within 2% of SW4's log (+1.8%, open item O1)."""
    rupture = store.rupture()
    assert rupture is not None
    assert rupture.m0_nm["sw4"] == pytest.approx(SW4_LOG_M0_NM, rel=0.02)
    assert set(rupture.moment_rate) == set(fmt.MOMENT_RATE_CURVES)


def _ssi_codes(ssi: SsiFile, frame: int, store: ViewStore, **box: slice) -> np.ndarray:
    """`format.compand` of the .ssi's magnitude in a box of one frame."""
    comps = [
        ssi.read(c, slice(frame, frame + 1), **box)[0].astype(np.float64)
        for c in range(3)
    ]
    magnitude = np.sqrt(sum(c * c for c in comps))
    return fmt.compand(magnitude, store.vref, store.vclip, store.decades).astype(
        np.int16
    )


@pytest.mark.parametrize("frame", [30, 120])
def test_codes_against_the_ssi(
    store: ViewStore, real_store: RealStore, frame: int
) -> None:
    """The store's magnitude codes are within one code step of the .ssi's."""
    path = fmt.VOLUME.format(level=0, field="mag")
    with SsiFile(real_store.ssi) as ssi:
        surface = _ssi_codes(ssi, frame, store, k=slice(0, 1))[..., 0]
        section = _ssi_codes(ssi, frame, store, i=slice(80, 81))[0]
    got = store.codes(path, (frame, slice(None), slice(None), 0)).astype(np.int16)
    assert np.abs(got - surface).max() <= 1
    got = store.surface_codes(slice(frame, frame + 1))[0].astype(np.int16)
    assert np.abs(got - surface).max() <= 1
    got = store.codes(path, (frame, 80, slice(None), slice(None))).astype(np.int16)
    assert np.abs(got - section).max() <= 1
    # Decoded magnitudes sit within one code step (a factor of 10^(span/254)).
    plane = store.plane(Axis.Z, 0, slice(frame, frame + 1))[0]
    step = 10.0 ** ((store.decades + np.log10(store.vclip / store.vref)) / 254)
    expected = fmt.expand(surface, store.vref, store.vclip, store.decades)
    strong = expected > 0
    ratio = plane[strong] / expected[strong]
    assert np.all((ratio <= step * (1 + 1e-6)) & (ratio >= 1 / step / (1 + 1e-6)))


def test_chunk_tables_on_the_real_store(store: ViewStore) -> None:
    """Sampled chunk-table entries agree with libhdf5."""
    assert store.check_chunk_tables(samples=64) == []
