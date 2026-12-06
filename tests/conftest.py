"""Shared fixtures: fake SW4 cases and stores written once per session, and the real case.

Everything is written into pytest's temporary directory, never the repository.
"""

import dataclasses
import itertools
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fake_rupture
import fake_sw4
import pytest
from hypothesis import HealthCheck, settings

from sim_vis_3d.store import prepare as pp

# Reproducible property runs: no example database (nothing written to the
# tree), derandomized, so every run draws the same examples.
settings.register_profile(
    "ci",
    database=None,
    derandomize=True,
    max_examples=100,
    print_blob=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("ci")

STORE_PROPERTY = settings(max_examples=15, deadline=None)
"""Settings of the properties that write a store per example."""

SW4_CASE = Path(__file__).resolve().parents[1] / "sw4_case"
"""The real SW4 test case, read-only."""

REAL_SSI = "vol_zfp_acc1e-4.ssi"
"""The real ``.ssi`` most tests read: ZFP accuracy 1e-4 m/s, 390 MB."""

QUICK = pp.PrepareOptions(
    workers=1, pyramid_max_values=8000, slab_depth_m=1e9, code_step=1
)
"""In-process; two levels on the fake grid, level 0 over the whole depth, lossless codes."""


def prepare_fake(
    case: fake_sw4.FakeCase,
    out: Path,
    *,
    fields: fake_rupture.FakeFields | None = None,
    **options: Any,
) -> pp.PrepareReport:
    """Prepare a fake case with `QUICK` changed by `options`."""
    return pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        rupture_fields=None if fields is None else fields.path,
        options=dataclasses.replace(QUICK, **options),
    )


@pytest.fixture(scope="session")
def make_fake_case(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., fake_sw4.FakeCase]:
    """Factory of fake cases by `fake_sw4.write_fake_case` keywords, each written once."""
    cache: dict[str, fake_sw4.FakeCase] = {}

    def make(**options: Any) -> fake_sw4.FakeCase:
        key = repr(sorted(options.items()))
        if key not in cache:
            directory = tmp_path_factory.mktemp("fake_case")
            cache[key] = fake_sw4.write_fake_case(directory, **options)
        return cache[key]

    return make


@pytest.fixture(scope="session")
def fake_case(make_fake_case: Callable[..., fake_sw4.FakeCase]) -> fake_sw4.FakeCase:
    """The default fake case: rupture source, flat, uncompressed, one patch."""
    return make_fake_case()


@pytest.fixture(scope="session")
def fields(tmp_path_factory: pytest.TempPathFactory) -> fake_rupture.FakeFields:
    """The fake two-segment fields file."""
    return fake_rupture.write_fake_fields(tmp_path_factory.mktemp("fields") / "f.h5")


@pytest.fixture(scope="session")
def make_store(
    make_fake_case: Callable[..., fake_sw4.FakeCase],
    fields: fake_rupture.FakeFields,
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., pp.PrepareReport]:
    """Factory of read-only fake stores, each prepared once per session.

    ``make_store(case={...}, rupture=False, **options)``: `case` are
    `make_fake_case` keywords, `options` change `QUICK`. Copy a store
    (`copy_store`) before changing it.
    """
    cache: dict[str, pp.PrepareReport] = {}

    def make(
        case: dict[str, Any] | None = None, *, rupture: bool = False, **options: Any
    ) -> pp.PrepareReport:
        case = case or {}
        key = repr(
            (sorted(case.items()), rupture, dataclasses.replace(QUICK, **options))
        )
        if key not in cache:
            out = tmp_path_factory.mktemp("store") / "case.svs.h5"
            cache[key] = prepare_fake(
                make_fake_case(**case),
                out,
                fields=fields if rupture else None,
                **options,
            )
        return cache[key]

    return make


@pytest.fixture
def copy_store(tmp_path: Path) -> Callable[[Path], Path]:
    """Return a function giving a writable copy of a store in `tmp_path`."""
    count = itertools.count()

    def copy(source: Path) -> Path:
        out = tmp_path / f"copy{next(count)}.svs.h5"
        shutil.copyfile(source, out)
        return out

    return copy


@pytest.fixture(scope="session")
def real_case() -> Path:
    """The real SW4 test case's input file; skips if it is absent."""
    path = SW4_CASE / "sw4_case.in"
    if not path.exists():
        pytest.skip("the real SW4 input (sw4_case/sw4_case.in) is not present")
    return path


@pytest.fixture(scope="session")
def real_output(real_case: Path) -> Path:
    """The real SW4 test case's output directory; skips if the run is absent."""
    output = real_case.parent / "output"
    if not (output / REAL_SSI).exists():
        pytest.skip("the real SW4 run (sw4_case/output) is not present")
    return output
