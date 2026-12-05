"""The colour tables the converter stores in ``/display/lut/{name}``.

Each has 256 sRGB entries; entry n is the colour at normalised value n / 255.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

LUT_SIZE: Final = 256
"""Entries in every colour table."""


def _ramp(anchors: ArrayLike) -> NDArray[np.uint8]:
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
"""Matplotlib's magma (CC0) over [0.12, 1] at 33 anchors, 8-bit.

The near-black start is dropped, as in shake_movie, so weak motion does not
read as a hole.
"""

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
"""Matplotlib's viridis (CC0) at 33 anchors, 8-bit."""


def _hot() -> NDArray[np.uint8]:
    """Return rupture_generator's ``view.HOT`` (copied): R, G, B ramps in turn."""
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
    table.setflags(write=False)
    return table


LUTS: Final[Mapping[str, NDArray[np.uint8]]] = MappingProxyType(
    {
        "magnitude": _frozen(_ramp(_MAGMA_33)),
        "vs": _frozen(_ramp(_VIRIDIS_33)),
        "slip": _frozen(_hot()),
    }
)
"""The ``(256, 3)`` read-only u8 sRGB tables, keyed by ``format.LUT_NAMES``."""
