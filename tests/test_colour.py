"""Tests of `sim_vis_3d.colour`: scalars, normalisers and colour tables."""

import math
import subprocess
import sys

import numpy as np
import pytest

from sim_vis_3d.colour import (
    DISPLAY_SPECS,
    LUTS,
    MASKED_RGB,
    DisplayKind,
    Normaliser,
    Scale,
    lut_index,
    normaliser_for,
    slip_normaliser,
    to_rgb,
    vs_normaliser,
)
from sim_vis_3d.store import format as fmt

VMAX = 0.0731
"""An awkward vmax (m/s), so nothing is exact by accident."""

NORMALISERS = [
    Normaliser(Scale.LOG, VMAX),
    Normaliser(Scale.LOG, VMAX, decades=3.5),
    Normaliser(Scale.LINEAR, VMAX),
]
"""Every scale."""

DISPLAY = {
    **{
        fmt.DISPLAY_KEY.format(kind=k): 0.01 * (n + 1)
        for n, k in enumerate(fmt.STORED_DISPLAY_KINDS)
    },
    **{
        fmt.SURFACE_DISPLAY_KEY.format(kind=k): 0.1 * (n + 1)
        for n, k in enumerate(fmt.STORED_DISPLAY_KINDS)
    },
}
"""Display attributes as a store holds them, every vmax distinct."""


def _values() -> np.ndarray:
    """Sorted values over many decades."""
    return np.concatenate([[0.0], VMAX * np.logspace(-6, 1, 2001)])


# --------------------------------------------------------------------------
# Normaliser
# --------------------------------------------------------------------------


@pytest.mark.parametrize("norm", NORMALISERS, ids=str)
def test_normaliser_is_monotone_float32_in_unit_interval(norm: Normaliser) -> None:
    """Normalised values never decrease, stay in [0, 1] and keep their shape."""
    v = _values()
    s = norm(v)
    assert s.dtype == np.float32
    assert s.shape == v.shape
    assert np.all(np.diff(s) >= 0)
    assert s.min() == 0.0
    assert s.max() == 1.0
    assert norm(v.reshape(-1, 1)).shape == (v.size, 1)


@pytest.mark.parametrize("norm", NORMALISERS, ids=str)
def test_normaliser_exact_endpoints(norm: Normaliser) -> None:
    """vmax maps to exactly 1; the bottom of the scale to exactly 0; beyond
    either end clamps."""
    assert norm(VMAX) == 1.0
    assert norm(10 * VMAX) == 1.0
    assert norm(0.0) == 0.0
    assert norm(-VMAX) == 0.0


def test_log_formula() -> None:
    """Two decades: vmax/10 is the middle, vmax/100 the floor."""
    norm = Normaliser(Scale.LOG, VMAX)
    assert norm(VMAX / 10) == pytest.approx(0.5, abs=1e-7)
    assert norm(VMAX / 100) == pytest.approx(0.0, abs=1e-7)
    assert norm(VMAX / 1000) == 0.0
    assert norm(VMAX * 10**-0.5) == pytest.approx(0.75, abs=1e-7)


def test_linear_formula() -> None:
    """Linear scales are proportional."""
    assert Normaliser(Scale.LINEAR, 4.0)(1.0) == 0.25


@pytest.mark.parametrize("norm", NORMALISERS, ids=str)
def test_nan_propagates(norm: Normaliser) -> None:
    """NaN stays NaN, for to_rgb to mask."""
    assert np.isnan(norm(np.array([np.nan, VMAX])))[0]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scale": Scale.LOG, "vmax": 0.0}, "vmax"),
        ({"scale": Scale.LOG, "vmax": -1.0}, "vmax"),
        ({"scale": Scale.LOG, "vmax": math.nan}, "vmax"),
        ({"scale": Scale.LOG, "vmax": 1.0, "decades": 0.0}, "decades"),
    ],
)
def test_normaliser_validation(kwargs: dict, match: str) -> None:
    """Non-positive ranges are refused."""
    with pytest.raises(ValueError, match=match):
        Normaliser(**kwargs)


def test_vs_normaliser() -> None:
    """Vs is log10 over [p1, p99]."""
    norm = vs_normaliser(300.0, 3000.0)
    assert norm(3000.0) == 1.0
    assert norm(300.0) == pytest.approx(0.0, abs=1e-7)
    assert norm(math.sqrt(300.0 * 3000.0)) == pytest.approx(0.5, abs=1e-7)
    with pytest.raises(ValueError, match="p1 < p99"):
        vs_normaliser(3000.0, 300.0)


def test_slip_normaliser() -> None:
    """Slip is linear over [0, slip_max], as in rupture_generator."""
    norm = slip_normaliser(2.0)
    np.testing.assert_array_equal(norm([0.0, 1.0, 2.0, 3.0]), [0.0, 0.5, 1.0, 1.0])


# --------------------------------------------------------------------------
# Display kinds
# --------------------------------------------------------------------------


def test_display_kinds_match_the_store_format() -> None:
    """Kinds and table names are those the store format names."""
    assert tuple(k.value for k in DisplayKind) == fmt.STORED_DISPLAY_KINDS
    assert set(DISPLAY_SPECS) == set(DisplayKind)
    assert {spec.lut for spec in DISPLAY_SPECS.values()} <= set(fmt.LUT_NAMES)


@pytest.mark.parametrize("kind", list(DisplayKind))
@pytest.mark.parametrize("surface", [False, True])
def test_normaliser_for(kind: DisplayKind, surface: bool) -> None:
    """Each kind gets its stored vmax, its scale and two decades."""
    norm = normaliser_for(kind, DISPLAY, surface)
    key = (fmt.SURFACE_DISPLAY_KEY if surface else fmt.DISPLAY_KEY).format(
        kind=kind.value
    )
    assert norm.vmax == DISPLAY[key]
    assert norm.decades == 2.0
    assert norm.scale is DISPLAY_SPECS[kind].scale
    linear = normaliser_for(kind, DISPLAY, surface, scale=Scale.LINEAR)
    assert linear.scale is Scale.LINEAR


def test_normaliser_for_refusals() -> None:
    """A missing vmax is an error."""
    with pytest.raises(KeyError):
        normaliser_for(DisplayKind.MAG, {})


# --------------------------------------------------------------------------
# Colour tables
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", fmt.LUT_NAMES)
def test_luts_are_read_only_u8_tables(name: str) -> None:
    """Every stored table is (256, 3) u8 and cannot be changed in place."""
    lut = LUTS[name]
    assert lut.shape == fmt.LUT_SHAPE
    assert lut.dtype == np.uint8
    with pytest.raises(ValueError, match="read-only"):
        lut[0, 0] = 1
    assert set(LUTS) == set(fmt.LUT_NAMES)


def _luminance(lut: np.ndarray) -> np.ndarray:
    """Relative luminance of sRGB bytes."""
    c = lut / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


@pytest.mark.parametrize("name", ["magnitude", "vs", "slip"])
def test_sequential_luts_brighten(name: str) -> None:
    """Sequential tables never get darker up the scale."""
    assert np.all(np.diff(_luminance(LUTS[name])) >= -1e-3)


def test_slip_lut_is_rupture_generators_hot() -> None:
    """The slip table equals rupture_generator's ``view.HOT`` (copied formula)."""
    shade = np.linspace(0.0, 1.0, 256)
    channels = [
        np.round(255.0 * np.clip((shade - start) / span, 0.0, 1.0))
        for start, span in ((0.0, 0.365), (0.365, 0.381), (0.746, 0.254))
    ]
    np.testing.assert_array_equal(LUTS["slip"], np.stack(channels, -1).astype(np.uint8))


def test_luts_match_matplotlib_when_available() -> None:
    """Optional cross-check: the tables follow matplotlib's own maps."""
    colormaps = pytest.importorskip("matplotlib").colormaps
    s = np.linspace(0.0, 1.0, 256)
    magma = np.round(colormaps["magma"](0.12 + 0.88 * s)[:, :3] * 255)
    np.testing.assert_allclose(LUTS["magnitude"], magma, atol=2)
    viridis = np.round(colormaps["viridis"](s)[:, :3] * 255)
    np.testing.assert_allclose(LUTS["vs"], viridis, atol=3)


def test_colour_does_not_import_matplotlib() -> None:
    """Building the tables needs no matplotlib."""
    code = "import sys, sim_vis_3d.colour; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# --------------------------------------------------------------------------
# Lookup
# --------------------------------------------------------------------------


def test_lut_index_rounds_to_the_nearest_entry() -> None:
    """Entry n is the colour at n/255; ties round up; out of range clamps."""
    n = np.arange(256)
    np.testing.assert_array_equal(lut_index(n / 255), n)
    np.testing.assert_array_equal(lut_index((n[:-1] + 0.49) / 255), n[:-1])
    np.testing.assert_array_equal(lut_index((n[:-1] + 0.51) / 255), n[:-1] + 1)
    np.testing.assert_array_equal(lut_index([-1.0, 2.0, np.nan]), [0, 255, 0])
    assert lut_index(0.5) == 128


def test_to_rgb_looks_up_the_table() -> None:
    """to_rgb returns the table's entries, shape (..., 3)."""
    lut = LUTS["magnitude"]
    values = np.array([[0.0, 1.0], [0.5, 0.25]], dtype=np.float32)
    rgb = to_rgb(values, lut)
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[0, 0], lut[0])
    np.testing.assert_array_equal(rgb[0, 1], lut[255])
    np.testing.assert_array_equal(rgb[1, 0], lut[128])
    np.testing.assert_array_equal(rgb[1, 1], lut[64])


def test_to_rgb_masks() -> None:
    """Masked and non-finite values are grey; a mask broadcasts; the table is
    untouched."""
    lut = LUTS["vs"]
    before = lut.copy()
    values = np.full((3, 4), 0.5)
    values[0, 0] = np.nan
    mask = np.array([[False], [True], [False]])
    rgb = to_rgb(values, lut, mask)
    np.testing.assert_array_equal(rgb[0, 0], MASKED_RGB)
    np.testing.assert_array_equal(rgb[1], np.tile(MASKED_RGB, (4, 1)))
    np.testing.assert_array_equal(rgb[2], np.tile(lut[128], (4, 1)))
    np.testing.assert_array_equal(rgb[0, 1:], np.tile(lut[128], (3, 1)))
    np.testing.assert_array_equal(lut, before)
    np.testing.assert_array_equal(to_rgb(values, lut, None)[1, 0], lut[128])


def test_to_rgb_refuses_a_bad_table() -> None:
    """Tables must be (256, 3)."""
    with pytest.raises(ValueError, match="colour table"):
        to_rgb([0.5], np.zeros((255, 3), dtype=np.uint8))
