"""Tests of `sim_vis_3d.colour`: the stored colour tables."""

import subprocess
import sys

import numpy as np
import pytest

from sim_vis_3d.colour import LUTS
from sim_vis_3d.store import format as fmt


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
    """Return the relative luminance of sRGB bytes."""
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
