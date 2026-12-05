"""Data types shared by the store reader (`sim_vis_3d.store.viewstore`) and the
rupture products (`sim_vis_3d.rupture`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sim_vis_3d.geometry import NodeGrid, Sw4Georef


class Quantity(StrEnum):
    """The physical quantity an SW4 volume output declares."""

    VELOCITY = "velocity"
    """Ground velocity (m/s): the only quantity `prepare` accepts."""
    DISPLACEMENT = "displacement"
    """Ground displacement (m): refused by `prepare`."""


@dataclass(frozen=True)
class StoreMeta:
    """Everything about a store except its arrays."""

    grid: NodeGrid
    """Level-0 node grid: spacing, origin and shape (ni, nj, nk)."""
    georef: Sw4Georef
    """SW4's georeference: grid origin, azimuth and projection."""
    frame_times_s: NDArray[np.float64]
    """Time of each frame, ``(nt,)`` (s); t_n = (n + 1) x frame interval."""
    quantities: tuple[Quantity, ...]
    """Quantities present, velocity first."""
    levels: int
    """Number of wavefield pyramid levels, level 0 included."""
    curvilinear: bool
    """Whether the top grid is curvilinear (topography)."""
    f_max_hz: float
    """Estimated maximum frequency of the wavefield (Hz)."""
    stats: Mapping[str, float]
    """Velocity statistics of per-node peaks (m/s), keyed as
    ``format.STATS_KEY`` and ``format.SURFACE_STATS_KEY``."""
    display: Mapping[str, float]
    """Default normalisation of each display kind (m/s), keyed as
    ``format.DISPLAY_KEY`` and ``format.SURFACE_DISPLAY_KEY``."""


@dataclass(frozen=True)
class SegmentQuads:
    """One rupture segment, as unshared quads with per-cell slip."""

    quad_vertices_km: NDArray[np.float32]
    """World positions ``(4 Nc, 3)`` (km): 4 corners per occupied cell (a, b),
    in order (a, b), (a, b+1), (a+1, b+1), (a+1, b)."""
    triangles: NDArray[np.uint32]
    """Vertex indices ``(2 Nc, 3)`` into `quad_vertices_km`."""
    cell_ij: NDArray[np.uint32]
    """(dip, strike) index of each occupied cell, ``(Nc, 2)``."""
    slip_m: NDArray[np.float32]
    """Slip so far ``(nr, Nc)`` (m) at each `RuptureProducts.slip_time_s`."""
    final_slip_m: NDArray[np.float32]
    """Final slip of each cell, ``(Nc,)`` (m)."""
    onset_s: NDArray[np.float32]
    """Rupture onset of each cell, ``(Nc,)`` (s, SW4 time)."""


@dataclass(frozen=True)
class RuptureProducts:
    """The rupture products of a store (the ``/rupture`` group)."""

    segments: Mapping[str, SegmentQuads]
    """Each segment's quads, by name, in fields-file segment order."""
    slip_time_s: NDArray
    """Times of the slip frames ``(nr,)`` (s): 0, frame_dt, ..., up to the last
    pulse end rounded up to a frame."""
    slip_max_m: float
    """Maximum over cells of final slip (m): the top of the slip colour scale."""
    hypocentre_km: NDArray
    """Hypocentre in world coordinates, ``(3,)`` (km)."""
    moment_time_s: NDArray
    """Moment-rate sample times ``(nm,)`` (s), in steps of the pulse interval."""
    moment_rate: NDArray
    """Moment rate ``(nm,)`` (N m/s) as SW4 applies it (`format.MOMENT_RATE`)."""
    m0_nm: Mapping[str, float]
    """Seismic moment (N m), keyed ``"generator"`` (generator rigidity) and
    ``"sw4"`` (SW4-model rigidity)."""
    isochrones: Mapping[str, tuple[NDArray, list[NDArray]]]
    """Per segment: the onset time of each polyline ``(nlines,)`` (s), and the
    polylines, each ``(P_n, 3)`` in world km."""
