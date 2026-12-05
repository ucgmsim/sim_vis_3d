"""What waves, Vs and slip look like: scalars, normalisation and colour tables.

Every display kind (DESIGN.md §7) is a scalar computed from SW4 components
(`display_scalar`), normalised to [0, 1] by a `Normaliser`, then looked up in
a 256-entry sRGB table (`to_rgb`). Colours are fixed per case: each kind's
vmax comes from the store's ``/display`` attributes (`normaliser_for`), and
the tables are stored in ``/display/lut/{name}``, so a viewer in another
language reads the tables rather than rebuilding them.

**Conventions a port to another language must reproduce exactly.**

Each formula is evaluated in float64; the result is cast to float32. With
``vmin = vmax * 10**-decades`` and ``v0 = vmin``:

- `Scale.LINEAR`: unsigned ``s = v / vmax``; signed
  ``s = 0.5 + 0.5 * (v / vmax)``.
- `Scale.LOG` (unsigned only): ``s = 1 + log10(v / vmax) / decades``, and
  ``s = 0`` for ``v <= 0``. The ratio is taken before the logarithm, so
  ``v = vmax`` gives exactly 1.
- `Scale.ASINH`: ``a = asinh(v / v0) / asinh(vmax / v0)``; unsigned ``s = a``,
  signed ``s = 0.5 + 0.5 * a``. asinh is odd, so signed zero (either sign)
  gives exactly 0.5 and ``-vmax`` exactly 0.
- Then ``s`` is clamped to [0, 1]. NaN stays NaN.
- **LUT index** ``floor(s * 255 + 0.5)`` (round half up), so entry n is the
  colour at ``s = n / 255``. On a GPU, sample a 256-texel 1D texture with
  nearest filtering at ``u = (s * 255 + 0.5) / 256``, or with linear
  filtering at the same ``u`` for a smooth ramp through the same entries.
- **Masked** values (mask True, or a non-finite ``s``) are `MASKED_RGB`.

Each kind's scale, sign, table and components are in `DISPLAY_SPECS`.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store.api import Component

LUT_SIZE: Final = 256
"""Entries in every colour table."""

MASKED_RGB: Final = (90, 90, 90)
"""sRGB colour of masked nodes (above the free surface, or not finite)."""

DEFAULT_DECADES: Final = 2.0
"""Decades below vmax that log and asinh scales resolve: the log floor and
the asinh linear-zone half-width v0 are both ``vmax / 100``."""


class Scale(StrEnum):
    """How values map to [0, 1]."""

    LINEAR = "linear"
    """Proportional to the value."""
    LOG = "log"
    """log10 over `Normaliser.decades` decades below vmax; unsigned only."""
    ASINH = "asinh"
    """asinh: linear within v0 of zero, logarithmic beyond."""


class DisplayKind(StrEnum):
    """A scalar view of the wavefield (values match ``format.DISPLAY_KINDS``)."""

    HMAG = "hmag"
    """Horizontal speed sqrt(vx^2 + vy^2); the default."""
    MAG = "mag"
    """Speed sqrt(vx^2 + vy^2 + vz^2)."""
    UP = "up"
    """Signed vertical velocity, -vz (up positive)."""
    EAST = "east"
    """Signed map-east velocity, vx sin(az) + vy cos(az)."""
    NORTH = "north"
    """Signed map-north velocity, vx cos(az) - vy sin(az)."""
    PEAK_HMAG = "peak_hmag"
    """Per-node peak over time of horizontal speed, read from the store's
    ``/velocity/peak/hmag`` rather than computed from components."""


@dataclass(frozen=True)
class DisplaySpec:
    """How a display kind is computed and coloured."""

    components: tuple[Component, ...]
    """SW4 components the scalar is computed from, in this order; empty for
    `DisplayKind.PEAK_HMAG`, which is read from the store."""
    scale: Scale
    """Default scale."""
    signed: bool
    """Whether the scalar is signed (zero maps to 0.5)."""
    lut: str
    """Name of the colour table, one of ``format.LUT_NAMES``."""
    label: str
    """Words for the scalar, for legends."""


DISPLAY_SPECS: Final[Mapping[DisplayKind, DisplaySpec]] = MappingProxyType(
    {
        DisplayKind.HMAG: DisplaySpec(
            (Component.X, Component.Y),
            Scale.LOG,
            False,
            "magnitude",
            "Horizontal speed",
        ),
        DisplayKind.MAG: DisplaySpec(
            (Component.X, Component.Y, Component.Z),
            Scale.LOG,
            False,
            "magnitude",
            "Speed",
        ),
        DisplayKind.UP: DisplaySpec(
            (Component.Z,), Scale.ASINH, True, "diverging", "Vertical velocity (up +)"
        ),
        DisplayKind.EAST: DisplaySpec(
            (Component.X, Component.Y),
            Scale.ASINH,
            True,
            "diverging",
            "East velocity (east +)",
        ),
        DisplayKind.NORTH: DisplaySpec(
            (Component.X, Component.Y),
            Scale.ASINH,
            True,
            "diverging",
            "North velocity (north +)",
        ),
        DisplayKind.PEAK_HMAG: DisplaySpec(
            (), Scale.LOG, False, "magnitude", "Peak horizontal speed"
        ),
    }
)
"""Each display kind's components, default scale, sign, table and label."""


@dataclass(frozen=True)
class Normaliser:
    """A map from values to [0, 1] (formulas in the module docstring)."""

    scale: Scale
    """The scale."""
    vmax: float
    """The value mapped to 1 (and, if signed, minus it to 0); positive."""
    decades: float = DEFAULT_DECADES
    """Decades below vmax resolved by log and asinh scales: the log floor and
    the asinh v0 are ``vmax * 10**-decades``. Unused by linear scales."""
    signed: bool = False
    """Whether values are signed: zero maps to 0.5."""

    def __post_init__(self) -> None:
        """Check the parameters."""
        object.__setattr__(self, "scale", Scale(self.scale))
        if not (math.isfinite(self.vmax) and self.vmax > 0):
            raise ValueError(f"vmax must be positive and finite, not {self.vmax}.")
        if not (math.isfinite(self.decades) and self.decades > 0):
            raise ValueError(
                f"decades must be positive and finite, not {self.decades}."
            )
        if self.scale is Scale.LOG and self.signed:
            raise ValueError("A log scale cannot be signed; use an asinh scale.")

    @property
    def vmin(self) -> float:
        """The log floor and asinh v0, ``vmax * 10**-decades``.

        Returns
        -------
        float
            The smallest value a log scale resolves.
        """
        return self.vmax * 10.0**-self.decades

    def __call__(self, values: ArrayLike) -> NDArray[np.float32]:
        """Normalise values.

        Parameters
        ----------
        values : ArrayLike
            Values, in the unit of `vmax`.

        Returns
        -------
        NDArray[np.float32]
            The values mapped to [0, 1], same shape; NaN stays NaN.
        """
        v = np.asarray(values, dtype=np.float64)
        match self.scale:
            case Scale.LINEAR:
                s = v / self.vmax
            case Scale.LOG:
                with np.errstate(divide="ignore", invalid="ignore"):
                    s = 1.0 + np.log10(v / self.vmax) / self.decades
                s = np.where(v <= 0, 0.0, s)
            case Scale.ASINH:
                v0 = self.vmin
                s = np.arcsinh(v / v0) / np.arcsinh(self.vmax / v0)
        if self.signed:
            s = 0.5 + 0.5 * s
        return np.clip(s, 0.0, 1.0).astype(np.float32)


def _ramp(anchors: ArrayLike) -> NDArray[np.uint8]:
    """A table from evenly spaced sRGB anchors, interpolated per channel."""
    anchors = np.asarray(anchors, dtype=np.float64)
    shade = np.linspace(0.0, 1.0, LUT_SIZE)
    x = np.linspace(0.0, 1.0, len(anchors))
    rgb = np.stack([np.interp(shade, x, anchors[:, c]) for c in range(3)], axis=-1)
    return np.floor(rgb + 0.5).astype(np.uint8)


_RDBU_R: Final = (
    (0x05, 0x30, 0x61),
    (0x21, 0x66, 0xAC),
    (0x43, 0x93, 0xC3),
    (0x92, 0xC5, 0xDE),
    (0xD1, 0xE5, 0xF0),
    (0xF7, 0xF7, 0xF7),
    (0xFD, 0xDB, 0xC7),
    (0xF4, 0xA5, 0x82),
    (0xD6, 0x60, 0x4D),
    (0xB2, 0x18, 0x2B),
    (0x67, 0x00, 0x1F),
)
"""ColorBrewer's 11-class RdBu (Cynthia Brewer, Apache-2.0 licence), reversed:
blue for negative, near-white at zero, red for positive. Matplotlib's
``RdBu_r`` is exactly the linear interpolation of these."""

_MAGMA_33: Final = (
    (26, 16, 66),
    (36, 18, 83),
    (47, 17, 99),
    (59, 15, 112),
    (71, 16, 120),
    (82, 19, 124),
    (93, 23, 127),
    (106, 28, 129),
    (117, 33, 129),
    (128, 37, 130),
    (139, 41, 129),
    (150, 44, 128),
    (161, 48, 126),
    (173, 52, 124),
    (184, 55, 121),
    (196, 60, 117),
    (207, 64, 112),
    (217, 70, 107),
    (227, 78, 101),
    (235, 87, 96),
    (242, 98, 93),
    (246, 110, 92),
    (249, 123, 93),
    (252, 137, 97),
    (253, 150, 104),
    (254, 163, 111),
    (254, 176, 120),
    (254, 189, 130),
    (254, 202, 141),
    (254, 215, 153),
    (253, 227, 165),
    (252, 240, 178),
    (252, 253, 191),
)
"""Matplotlib's magma (van der Walt and Smith, CC0) over [0.12, 1] at 33 even
anchors, rounded to 8 bits; within 2 levels of magma once interpolated. Its
near-black start is dropped, as in shake_movie, so weak motion is not read as
a hole."""

_VIRIDIS_33: Final = (
    (68, 1, 84),
    (71, 13, 96),
    (72, 24, 106),
    (72, 35, 116),
    (71, 45, 123),
    (69, 55, 129),
    (66, 64, 134),
    (62, 73, 137),
    (59, 82, 139),
    (55, 91, 141),
    (51, 99, 141),
    (47, 107, 142),
    (44, 114, 142),
    (41, 122, 142),
    (38, 130, 142),
    (35, 137, 142),
    (33, 145, 140),
    (31, 152, 139),
    (31, 160, 136),
    (34, 167, 133),
    (40, 174, 128),
    (50, 182, 122),
    (63, 188, 115),
    (78, 195, 107),
    (94, 201, 98),
    (112, 207, 87),
    (132, 212, 75),
    (152, 216, 62),
    (173, 220, 48),
    (194, 223, 35),
    (216, 226, 25),
    (236, 229, 27),
    (253, 231, 37),
)
"""Matplotlib's viridis (van der Walt and Smith, CC0) at 33 even anchors,
rounded to 8 bits; within 3 levels of viridis once interpolated."""


def _hot() -> NDArray[np.uint8]:
    """rupture_generator's ``view.HOT``: red, green, blue ramps in turn."""
    # Copied from rupture_generator/view.py (ucgmsim/rupture_generator), so
    # slip looks as it does there: each channel ramps linearly from 0 to 255
    # over [start, start + span] of the scale.
    shade = np.linspace(0.0, 1.0, LUT_SIZE)
    rgb = np.stack(
        [
            255.0 * np.clip((shade - start) / span, 0.0, 1.0)
            for start, span in ((0.0, 0.365), (0.365, 0.381), (0.746, 0.254))
        ],
        axis=-1,
    )
    return np.floor(rgb + 0.5).astype(np.uint8)


def _frozen(table: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """``table``, made read-only."""
    table.setflags(write=False)
    return table


LUTS: Final[Mapping[str, NDArray[np.uint8]]] = MappingProxyType(
    {
        "diverging": _frozen(_ramp(_RDBU_R)),
        "magnitude": _frozen(_ramp(_MAGMA_33)),
        "vs": _frozen(_ramp(_VIRIDIS_33)),
        "slip": _frozen(_hot()),
    }
)
"""The colour tables, ``(256, 3)`` read-only u8 sRGB, keyed by
``format.LUT_NAMES``: ``diverging`` (reversed ColorBrewer RdBu) for signed
velocity, ``magnitude`` (magma from 0.12) for speeds, ``vs`` (viridis) for
shear-wave speed, ``slip`` (rupture_generator's hot) for slip. ``prepare``
writes these to ``/display/lut/{name}``."""


def components_for(kind: DisplayKind) -> tuple[Component, ...]:
    """The SW4 components a display kind is computed from.

    Parameters
    ----------
    kind : DisplayKind
        The display kind.

    Returns
    -------
    tuple[Component, ...]
        The components, in the order `display_scalar` expects them; empty for
        `DisplayKind.PEAK_HMAG`.
    """
    return DISPLAY_SPECS[DisplayKind(kind)].components


def display_scalar(
    kind: DisplayKind, comps: ArrayLike, azimuth_deg: float, *, component_axis: int = 0
) -> NDArray[np.float32]:
    """Compute a display kind's scalar from SW4 components.

    Parameters
    ----------
    kind : DisplayKind
        The display kind; not `DisplayKind.PEAK_HMAG`, which is read from the
        store.
    comps : ArrayLike
        The components ``components_for(kind)``, in that order, stacked along
        `component_axis`.
    azimuth_deg : float
        SW4's grid azimuth (degrees), used by east and north.
    component_axis : int, optional
        The axis of `comps` holding the components: 0 for a single
        ``(ncomp, rows, cols)`` image or a volume; 1 for a
        ``VolumeStore.plane`` result ``(nf, ncomp, rows, cols)``.

    Returns
    -------
    NDArray[np.float32]
        The scalar, with `component_axis` removed; computed in float64.

    Raises
    ------
    ValueError
        For `DisplayKind.PEAK_HMAG`, or if `comps` has the wrong number of
        components.
    """
    kind = DisplayKind(kind)
    if kind is DisplayKind.PEAK_HMAG:
        raise ValueError("peak_hmag is read from the store's peaks, not computed.")
    v = np.moveaxis(np.asarray(comps, dtype=np.float64), component_axis, 0)
    expected = len(components_for(kind))
    if v.shape[0] != expected:
        raise ValueError(f"{kind} needs {expected} components, not {v.shape[0]}.")
    az = math.radians(azimuth_deg)
    match kind:
        case DisplayKind.HMAG:
            out = np.hypot(v[0], v[1])
        case DisplayKind.MAG:
            out = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        case DisplayKind.UP:
            out = -v[0]
        case DisplayKind.EAST:
            out = v[0] * math.sin(az) + v[1] * math.cos(az)
        case DisplayKind.NORTH:
            out = v[0] * math.cos(az) - v[1] * math.sin(az)
    return np.asarray(out, dtype=np.float32)


def normaliser_for(
    kind: DisplayKind,
    display_attrs: Mapping[str, float],
    surface: bool = False,
    *,
    scale: Scale | None = None,
) -> Normaliser:
    """The default normaliser of a display kind, from a store's display attributes.

    Parameters
    ----------
    kind : DisplayKind
        The display kind.
    display_attrs : Mapping[str, float]
        The store's ``/display`` attributes (`StoreMeta.display`).
    surface : bool, optional
        Use the free surface's own vmax (``format.SURFACE_DISPLAY_KEY``)
        rather than the volume's (``format.DISPLAY_KEY``).
    scale : Scale or None, optional
        Override the kind's default scale; `Scale.LINEAR` suits every kind,
        `Scale.LOG` only unsigned ones.

    Returns
    -------
    Normaliser
        The kind's scale and sign with its stored vmax and two decades.

    Raises
    ------
    KeyError
        If the attributes lack the kind's vmax.
    ValueError
        If the vmax is not positive, or a log scale is asked of a signed kind.
    """
    kind = DisplayKind(kind)
    spec = DISPLAY_SPECS[kind]
    key = (fmt.SURFACE_DISPLAY_KEY if surface else fmt.DISPLAY_KEY).format(
        kind=kind.value
    )
    return Normaliser(
        scale=spec.scale if scale is None else Scale(scale),
        vmax=float(display_attrs[key]),
        decades=DEFAULT_DECADES,
        signed=spec.signed,
    )


def vs_normaliser(p1: float, p99: float) -> Normaliser:
    """The Vs normaliser: log10 over a material's [p1, p99] range.

    Parameters
    ----------
    p1 : float
        Vs mapped to 0 (m/s), the ``/material/vs`` ``p1`` attribute.
    p99 : float
        Vs mapped to 1 (m/s), the ``p99`` attribute.

    Returns
    -------
    Normaliser
        A log scale with ``vmax = p99`` and ``decades = log10(p99 / p1)``.

    Raises
    ------
    ValueError
        Unless ``0 < p1 < p99``.
    """
    if not 0 < p1 < p99:
        raise ValueError(f"Vs range needs 0 < p1 < p99, not [{p1}, {p99}].")
    return Normaliser(Scale.LOG, vmax=p99, decades=math.log10(p99 / p1))


def slip_normaliser(slip_max_m: float) -> Normaliser:
    """The slip normaliser: linear over [0, slip_max_m], as rupture_generator.

    Parameters
    ----------
    slip_max_m : float
        The maximum over cells of final slip (m).

    Returns
    -------
    Normaliser
        An unsigned linear scale with ``vmax = slip_max_m``.
    """
    return Normaliser(Scale.LINEAR, vmax=slip_max_m)


def lut_index(values01: ArrayLike) -> NDArray[np.intp]:
    """LUT indices of normalised values.

    Parameters
    ----------
    values01 : ArrayLike
        Values in [0, 1]; out-of-range values are clamped, non-finite ones
        give index 0 (`to_rgb` masks them).

    Returns
    -------
    NDArray[np.intp]
        ``floor(s * 255 + 0.5)``, in [0, 255].
    """
    s = np.nan_to_num(np.asarray(values01, dtype=np.float64), nan=0.0)
    index = np.floor(np.clip(s, 0.0, 1.0) * (LUT_SIZE - 1) + 0.5)
    return index.astype(np.intp)


def to_rgb(
    values01: ArrayLike,
    lut: NDArray[np.uint8],
    mask: ArrayLike | None = None,
) -> NDArray[np.uint8]:
    """Colour normalised values.

    Parameters
    ----------
    values01 : ArrayLike
        Normalised values in [0, 1], any shape.
    lut : NDArray[np.uint8]
        A ``(256, 3)`` colour table, such as a `LUTS` entry.
    mask : ArrayLike or None, optional
        Booleans broadcastable to `values01`; True marks a masked node.

    Returns
    -------
    NDArray[np.uint8]
        ``values01.shape + (3,)`` sRGB: ``lut[lut_index(values01)]``, and
        `MASKED_RGB` where masked or where the value is not finite.

    Raises
    ------
    ValueError
        If `lut` is not ``(256, 3)``.
    """
    lut = np.asarray(lut)
    if lut.shape != fmt.LUT_SHAPE:
        raise ValueError(f"A colour table is {fmt.LUT_SHAPE}, not {lut.shape}.")
    values = np.asarray(values01, dtype=np.float64)
    rgb = lut.astype(np.uint8, copy=False)[lut_index(values)]
    masked = ~np.isfinite(values)
    if mask is not None:
        masked = masked | np.broadcast_to(np.asarray(mask, dtype=bool), values.shape)
    rgb[masked] = MASKED_RGB
    return rgb


def _format_value(value: float) -> str:
    """A value to three significant figures."""
    return f"{value:.3g}"


def legend_markdown(
    kind: DisplayKind, norm: Normaliser, *, surface: bool = False, units: str = "m/s"
) -> str:
    """A short Markdown legend for a display kind.

    Parameters
    ----------
    kind : DisplayKind
        The display kind.
    norm : Normaliser
        Its normaliser.
    surface : bool, optional
        Whether the normalisation comes from the free surface's statistics.
    units : str, optional
        The unit of the values.

    Returns
    -------
    str
        The kind's label, its range and scale, its colour table, and which
        statistics set the range.
    """
    kind = DisplayKind(kind)
    spec = DISPLAY_SPECS[kind]
    vmax = _format_value(norm.vmax)
    match norm.scale:
        case Scale.LOG:
            scale = f"log scale, {norm.decades:g} decades"
            low = _format_value(norm.vmin)
        case Scale.ASINH:
            scale = f"asinh scale, linear within ±{_format_value(norm.vmin)} {units}"
            low = f"-{vmax}" if norm.signed else "0"
        case Scale.LINEAR:
            scale = "linear scale"
            low = f"-{vmax}" if norm.signed else "0"
    source = "free-surface" if surface else "whole-volume"
    return (
        f"**{spec.label}** ({units})\n\n"
        f"{low} to {vmax} {units}, {scale}; colours `{spec.lut}`.\n\n"
        f"Range fixed for the whole run from {source} statistics."
    )
