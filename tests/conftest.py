"""Shared fixtures: fake SW4 cases written by `fake_sw4`, and the real test case.

Fake cases are written once per test session into pytest's temporary
directory (never into the repository: ``*.h5`` and ``*.ssi`` outputs are not
committed). Tests that need the real run in ``sw4_case/output`` use the
`real_output` fixture, which skips them when the run is absent.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import fake_sw4
import pytest

SW4_CASE = Path(__file__).resolve().parents[1] / "sw4_case"
"""The real SW4 test case (DESIGN.md §20), read-only."""

REAL_SSI = "vol_zfp_acc1e-4.ssi"
"""The real ``.ssi`` most tests read: ZFP accuracy 1e-4 m/s, 390 MB."""


@pytest.fixture(scope="session")
def make_fake_case(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., fake_sw4.FakeCase]:
    """Return a factory of fake SW4 cases, each written once per session.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        pytest's session temporary directories.

    Returns
    -------
    Callable[..., fake_sw4.FakeCase]
        Called with `fake_sw4.write_fake_case`'s keyword arguments; the same
        arguments return the same (cached) case.
    """
    cache: dict[str, fake_sw4.FakeCase] = {}

    def make(**options: Any) -> fake_sw4.FakeCase:
        """Write (or reuse) the fake case for these options."""
        key = repr(sorted(options.items()))
        if key not in cache:
            directory = tmp_path_factory.mktemp("fake_case")
            cache[key] = fake_sw4.write_fake_case(directory, **options)
        return cache[key]

    return make


@pytest.fixture(scope="session")
def fake_case(make_fake_case: Callable[..., fake_sw4.FakeCase]) -> fake_sw4.FakeCase:
    """The default fake case: rupture source, flat, uncompressed, one patch.

    Parameters
    ----------
    make_fake_case : Callable[..., fake_sw4.FakeCase]
        The case factory.

    Returns
    -------
    fake_sw4.FakeCase
        The case.
    """
    return make_fake_case()


@pytest.fixture(scope="session")
def real_case() -> Path:
    """The real SW4 test case's input file; skips if it is absent.

    Returns
    -------
    Path
        ``sw4_case/sw4_case.in``.
    """
    path = SW4_CASE / "sw4_case.in"
    if not path.exists():
        pytest.skip("the real SW4 input (sw4_case/sw4_case.in) is not present")
    return path


@pytest.fixture(scope="session")
def real_output(real_case: Path) -> Path:
    """The real SW4 test case's output directory; skips if the run is absent.

    Parameters
    ----------
    real_case : Path
        The real case's input file.

    Returns
    -------
    Path
        ``sw4_case/output``.
    """
    output = real_case.parent / "output"
    if not (output / REAL_SSI).exists():
        pytest.skip("the real SW4 run (sw4_case/output) is not present")
    return output
