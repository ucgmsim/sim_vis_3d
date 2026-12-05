"""What waves, Vs and slip look like: normalisation and colour tables.

Every display kind is a stored magnitude normalised to [0, 1] by a
`Normaliser`, then looked up in a 256-entry sRGB table (`to_rgb`). Colours
are fixed per case: each kind's vmax comes from the store's ``/display``
attributes (`normaliser_for`), and the tables are stored in
``/display/lut/{name}``, so the viewer reads the tables rather than
rebuilding them.

**Conventions a port to another language must reproduce exactly.**

Each formula is evaluated in float64; the result is cast to float32.

- `Scale.LINEAR`: ``s = v / vmax``.
- `Scale.LOG`: ``s = 1 + log10(v / vmax) / decades``, and ``s = 0`` for
  ``v <= 0``. The ratio is taken before the logarithm, so ``v = vmax`` gives
  exactly 1.
- Then ``s`` is clamped to [0, 1]. NaN stays NaN.
- **LUT index** ``floor(s * 255 + 0.5)`` (round half up), so entry n is the
  colour at ``s = n / 255``. On a GPU, sample a 256-texel 1D texture with
  nearest filtering at ``u = (s * 255 + 0.5) / 256``, or with linear
  filtering at the same ``u`` for a smooth ramp through the same entries.
- **Masked** values (mask True, or a non-finite ``s``) are `MASKED_RGB`.

Each kind's scale and table are in `DISPLAY_SPECS`.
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

LUT_SIZE: Final = 256
"""Entries in every colour table."""

MASKED_RGB: Final = (90, 90, 90)
"""sRGB colour of masked nodes (above the free surface, or not finite)."""

DEFAULT_DECADES: Final = 2.0
"""Decades below vmax that a log scale resolves: the floor is ``vmax / 100``."""


class Scale(StrEnum):
    """How values map to [0, 1]."""

    LINEAR = "linear"
    """Proportional to the value."""
    LOG = "log"
    """log10 over `Normaliser.decades` decades below vmax."""


class DisplayKind(StrEnum):
    """A view of the wavefield (values match ``format.STORED_DISPLAY_KINDS``)."""

    MAG = "mag"
    """Speed sqrt(vx^2 + vy^2 + vz^2) per frame."""
    PEAK_MAG = "peak_mag"
    """Per-node peak of the speed over time."""


@dataclass(frozen=True)
class DisplaySpec:
    """How a display kind is coloured."""

    scale: Scale
    """Default scale."""
    lut: str
    """Name of the colour table, one of ``format.LUT_NAMES``."""
    label: str
    """Words for the scalar, for legends."""


DISPLAY_SPECS: Final[Mapping[DisplayKind, DisplaySpec]] = MappingProxyType(
    {
        DisplayKind.MAG: DisplaySpec(Scale.LOG, "magnitude", "Speed"),
        DisplayKind.PEAK_MAG: DisplaySpec(Scale.LOG, "magnitude", "Peak speed"),
    }
)
"""Each display kind's default scale, table and label."""


@dataclass(frozen=True)
class Normaliser:
    """A map from values to [0, 1] (formulas in the module docstring)."""

    scale: Scale
    """The scale."""
    vmax: float
    """The value mapped to 1; positive."""
    decades: float = DEFAULT_DECADES
    """Decades below vmax a log scale resolves: the floor is
    ``vmax * 10**-decades``. Unused by linear scales."""

    def __post_init__(self) -> None:
        """Check the parameters."""
        object.__setattr__(self, "scale", Scale(self.scale))
        if not (math.isfinite(self.vmax) and self.vmax > 0):
            raise ValueError(f"vmax must be positive and finite, not {self.vmax}.")
        if not (math.isfinite(self.decades) and self.decades > 0):
            raise ValueError(
                f"decades must be positive and finite, not {self.decades}."
            )

    @property
    def vmin(self) -> float:
        """The log floor, ``vmax * 10**-decades``.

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
        return np.clip(s, 0.0, 1.0).astype(np.float32)


def _ramp(anchors: ArrayLike) -> NDArray[np.uint8]:
    """A table from evenly spaced sRGB anchors, interpolated per channel."""
    anchors = np.asarray(anchors, dtype=np.float64)
    shade = np.linspace(0.0, 1.0, LUT_SIZE)
    x = np.linspace(0.0, 1.0, len(anchors))
    rgb = np.stack([np.interp(shade, x, anchors[:, c]) for c in range(3)], axis=-1)
    return np.floor(rgb + 0.5).astype(np.uint8)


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
        "magnitude": _frozen(_ramp(_MAGMA_33)),
        "vs": _frozen(_ramp(_VIRIDIS_33)),
        "slip": _frozen(_hot()),
    }
)
"""The colour tables, ``(256, 3)`` read-only u8 sRGB, keyed by
``format.LUT_NAMES``: ``magnitude`` (magma from 0.12) for speeds, ``vs`` (viridis) for
shear-wave speed, ``slip`` (rupture_generator's hot) for slip. ``prepare``
writes these to ``/display/lut/{name}``."""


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
        Override the kind's default scale.

    Returns
    -------
    Normaliser
        The kind's scale with its stored vmax and two decades.

    Raises
    ------
    KeyError
        If the attributes lack the kind's vmax.
    ValueError
        If the vmax is not positive.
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
    )


def vs_normaliser(p1: float, p99: float) -> Normaliser:
    """The Vs normaliser: log10 over a material's [p1, p99] range.

    Parameters
    ----------
    p1 : float
        Vs mapped to 0 (m/s), the Vs codes' ``p1`` attribute.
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
        A linear scale with ``vmax = slip_max_m``.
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
