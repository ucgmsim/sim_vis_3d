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
    components_for,
    display_scalar,
    legend_markdown,
    lut_index,
    normaliser_for,
    slip_normaliser,
    to_rgb,
    vs_normaliser,
)
from sim_vis_3d.geometry import Sw4Georef
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store.api import Component

VMAX = 0.0731
"""An awkward vmax (m/s), so nothing is exact by accident."""

NORMALISERS = [
    Normaliser(Scale.LOG, VMAX),
    Normaliser(Scale.LOG, VMAX, decades=3.5),
    Normaliser(Scale.ASINH, VMAX, signed=True),
    Normaliser(Scale.ASINH, VMAX),
    Normaliser(Scale.LINEAR, VMAX),
    Normaliser(Scale.LINEAR, VMAX, signed=True),
]
"""Every scale and sign."""

DISPLAY = {
    **{
        fmt.DISPLAY_KEY.format(kind=k): 0.01 * (n + 1)
        for n, k in enumerate(fmt.DISPLAY_KINDS)
    },
    **{
        fmt.SURFACE_DISPLAY_KEY.format(kind=k): 0.1 * (n + 1)
        for n, k in enumerate(fmt.DISPLAY_KINDS)
    },
}
"""Display attributes as a store holds them, every vmax distinct."""


def _values(signed: bool) -> np.ndarray:
    """Sorted values over many decades, both signs if signed."""
    magnitudes = VMAX * np.logspace(-6, 1, 2001)
    if not signed:
        return np.concatenate([[0.0], magnitudes])
    return np.concatenate([-magnitudes[::-1], [0.0], magnitudes])


# --------------------------------------------------------------------------
# Normaliser
# --------------------------------------------------------------------------


@pytest.mark.parametrize("norm", NORMALISERS, ids=str)
def test_normaliser_is_monotone_float32_in_unit_interval(norm: Normaliser) -> None:
    """Normalised values never decrease, stay in [0, 1] and keep their shape."""
    v = _values(norm.signed)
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
    if norm.signed:
        assert norm(-VMAX) == 0.0
        assert norm(-10 * VMAX) == 0.0
    else:
        assert norm(0.0) == 0.0
        assert norm(-VMAX) == 0.0


@pytest.mark.parametrize("norm", [n for n in NORMALISERS if n.signed], ids=str)
def test_signed_zero_is_the_middle(norm: Normaliser) -> None:
    """Zero of either sign maps to exactly 0.5, and the scale is symmetric."""
    assert norm(0.0) == 0.5
    assert norm(-0.0) == 0.5
    v = _values(signed=False)
    np.testing.assert_allclose(norm(v) + norm(-v), 1.0, rtol=0, atol=1e-7)


def test_asinh_formula_and_symmetry() -> None:
    """asinh(v/v0)/asinh(vmax/v0) with v0 = vmax/100, odd in v."""
    norm = Normaliser(Scale.ASINH, VMAX, signed=True)
    v0 = VMAX / 100
    assert norm.vmin == pytest.approx(v0)
    v = np.array([v0, 3 * v0, 0.4 * VMAX])
    expected = 0.5 + 0.5 * np.arcsinh(v / v0) / np.arcsinh(100.0)
    np.testing.assert_allclose(norm(v), expected, rtol=1e-6)
    # Symmetric to float32 rounding (the float64 values are exactly odd).
    np.testing.assert_allclose(norm(-v), 1.0 - norm(v), rtol=0, atol=1e-7)


def test_log_formula() -> None:
    """Two decades: vmax/10 is the middle, vmax/100 the floor."""
    norm = Normaliser(Scale.LOG, VMAX)
    assert norm(VMAX / 10) == pytest.approx(0.5, abs=1e-7)
    assert norm(VMAX / 100) == pytest.approx(0.0, abs=1e-7)
    assert norm(VMAX / 1000) == 0.0
    assert norm(VMAX * 10**-0.5) == pytest.approx(0.75, abs=1e-7)


def test_linear_formula() -> None:
    """Linear scales are proportional, centred at zero when signed."""
    assert Normaliser(Scale.LINEAR, 4.0)(1.0) == 0.25
    assert Normaliser(Scale.LINEAR, 4.0, signed=True)(-2.0) == 0.25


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
        ({"scale": Scale.LOG, "vmax": 1.0, "signed": True}, "signed"),
    ],
)
def test_normaliser_validation(kwargs: dict, match: str) -> None:
    """Non-positive ranges and signed log scales are refused."""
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
    assert tuple(k.value for k in DisplayKind) == fmt.DISPLAY_KINDS
    assert set(DISPLAY_SPECS) == set(DisplayKind)
    assert {spec.lut for spec in DISPLAY_SPECS.values()} <= set(fmt.LUT_NAMES)


def test_components_for() -> None:
    """Each kind's components, per DESIGN.md §7."""
    assert components_for(DisplayKind.HMAG) == (Component.X, Component.Y)
    assert components_for(DisplayKind.MAG) == (Component.X, Component.Y, Component.Z)
    assert components_for(DisplayKind.UP) == (Component.Z,)
    assert components_for(DisplayKind.EAST) == (Component.X, Component.Y)
    assert components_for(DisplayKind.NORTH) == (Component.X, Component.Y)
    assert components_for(DisplayKind.PEAK_HMAG) == ()


@pytest.mark.parametrize("azimuth", [30.0, 359.76569985])
def test_display_scalar(azimuth: float) -> None:
    """Speeds are norms, up is -z, and east and north agree with the
    georeference's rotation."""
    rng = np.random.default_rng(7)
    v = rng.normal(size=(3, 6, 5)).astype(np.float32)
    georef = Sw4Georef(172.0, -43.0, azimuth, "+proj=tmerc +lon_0=173")
    enu = georef.to_enu(np.moveaxis(v, 0, -1))
    np.testing.assert_allclose(
        display_scalar(DisplayKind.HMAG, v[:2], azimuth),
        np.hypot(v[0], v[1]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        display_scalar(DisplayKind.MAG, v, azimuth),
        np.linalg.norm(v, axis=0),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(display_scalar(DisplayKind.UP, v[2:], azimuth), -v[2])
    east = display_scalar(DisplayKind.EAST, v[:2], azimuth)
    north = display_scalar(DisplayKind.NORTH, v[:2], azimuth)
    assert east.dtype == np.float32
    np.testing.assert_allclose(east, enu[..., 0], atol=1e-6)
    np.testing.assert_allclose(north, enu[..., 1], atol=1e-6)


def test_display_scalar_component_axis() -> None:
    """A (nf, ncomp, rows, cols) plane read takes component_axis=1."""
    v = np.random.default_rng(8).normal(size=(4, 2, 3, 5))
    out = display_scalar(DisplayKind.HMAG, v, 0.0, component_axis=1)
    assert out.shape == (4, 3, 5)
    np.testing.assert_allclose(out, np.hypot(v[:, 0], v[:, 1]), rtol=1e-6)


def test_display_scalar_refusals() -> None:
    """Peaks are read, not computed, and component counts must match."""
    with pytest.raises(ValueError, match="peak"):
        display_scalar(DisplayKind.PEAK_HMAG, np.zeros((1, 2)), 0.0)
    with pytest.raises(ValueError, match="components"):
        display_scalar(DisplayKind.MAG, np.zeros((2, 4)), 0.0)


@pytest.mark.parametrize("kind", list(DisplayKind))
@pytest.mark.parametrize("surface", [False, True])
def test_normaliser_for(kind: DisplayKind, surface: bool) -> None:
    """Each kind gets its stored vmax, its scale and sign, and two decades."""
    norm = normaliser_for(kind, DISPLAY, surface)
    key = (fmt.SURFACE_DISPLAY_KEY if surface else fmt.DISPLAY_KEY).format(
        kind=kind.value
    )
    assert norm.vmax == DISPLAY[key]
    assert norm.decades == 2.0
    signed = kind in (DisplayKind.UP, DisplayKind.EAST, DisplayKind.NORTH)
    assert norm.signed is signed
    assert norm.scale is (Scale.ASINH if signed else Scale.LOG)
    linear = normaliser_for(kind, DISPLAY, surface, scale=Scale.LINEAR)
    assert linear.scale is Scale.LINEAR
    assert linear.signed is signed


def test_normaliser_for_refusals() -> None:
    """A missing vmax, or a log scale on a signed kind, is an error."""
    with pytest.raises(KeyError):
        normaliser_for(DisplayKind.HMAG, {})
    with pytest.raises(ValueError, match="signed"):
        normaliser_for(DisplayKind.UP, DISPLAY, scale=Scale.LOG)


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


def test_diverging_lut() -> None:
    """Blue for negative, near-white at zero, red for positive, from the
    ColorBrewer anchors exactly."""
    lut = LUTS["diverging"].astype(int)
    np.testing.assert_array_equal(lut[0], [0x05, 0x30, 0x61])
    np.testing.assert_array_equal(lut[-1], [0x67, 0x00, 0x1F])
    assert lut[0, 2] > lut[0, 0]
    assert lut[-1, 0] > lut[-1, 2]
    assert lut[127:129].min() >= 0xF0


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
    rdbu = np.round(colormaps["RdBu_r"](s)[:, :3] * 255)
    np.testing.assert_allclose(LUTS["diverging"], rdbu, atol=1)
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
    lut = LUTS["diverging"]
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


def test_normalise_then_colour() -> None:
    """The pipeline: a signed zero is the diverging table's middle entry."""
    norm = normaliser_for(DisplayKind.UP, DISPLAY)
    np.testing.assert_array_equal(
        to_rgb(norm([0.0]), LUTS["diverging"])[0], LUTS["diverging"][128]
    )


# --------------------------------------------------------------------------
# Legends
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("norm", "fragments"),
    [
        (
            Normaliser(Scale.LOG, 0.05),
            ["**Horizontal speed**", "0.0005 to 0.05 m/s", "log"],
        ),
        (
            Normaliser(Scale.ASINH, 0.05, signed=True),
            ["-0.05 to 0.05 m/s", "asinh", "0.0005"],
        ),
        (Normaliser(Scale.ASINH, 0.05), ["0 to 0.05 m/s", "asinh"]),
        (Normaliser(Scale.LINEAR, 0.05, signed=True), ["-0.05 to 0.05", "linear"]),
        (Normaliser(Scale.LINEAR, 0.05), ["0 to 0.05", "linear"]),
    ],
)
def test_legend_markdown(norm: Normaliser, fragments: list[str]) -> None:
    """Legends give the label, range, scale and table."""
    text = legend_markdown(DisplayKind.HMAG, norm)
    for fragment in fragments:
        assert fragment in text
    assert "`magnitude`" in text
    assert "whole-volume" in text
    assert "free-surface" in legend_markdown(DisplayKind.HMAG, norm, surface=True)
