"""The Python interface to scene stores (frozen; DESIGN.md §4.6).

`VolumeStore` is what every Python consumer reads a format-2 store through
(DESIGN.md §23, §26): the velocity magnitude, material and rupture.
``ViewStore(path, *, chunk_cache_mb=256)`` over a ``*.svs.h5`` file
(`sim_vis_3d.store.viewstore`) implements it. ``SsiStore(case, ssi)`` over a
raw SW4 ``.ssi`` (`sim_vis_3d.store.ssi_store`) reads SW4 components
(`Quantity`, `Component`) with its own signatures; it is no longer a
`VolumeStore`.

No h5py object may be held across ``fork``: worker processes open their own
store.

Plane images follow DESIGN.md §3's image convention: for a plane of normal
``axis`` the image is ``image[row, col]``, with node (i=row, j=col, k) for a
depth slice (`Axis.Z`), (i, j=col, k=nk-1-row) for an east-west section
(`Axis.X`) and (i=col, j, k=nk-1-row) for a north-south section (`Axis.Y`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    # geometry.py (WP2) defines these. It does not import this module, so a
    # runtime import would not cycle; it is deferred only so this module
    # imports before geometry.py exists. Annotations are strings here
    # (``from __future__ import annotations``), so nothing is evaluated.
    from sim_vis_3d.geometry import Axis, NodeGrid, Sw4Georef


class Quantity(StrEnum):
    """A physical quantity a store can hold."""

    VELOCITY = "velocity"
    """Ground velocity (m/s), always present."""
    DISPLACEMENT = "displacement"
    """Ground displacement (m), by trapezoidal integration; optional."""


class Component(StrEnum):
    """A component in SW4's frame."""

    X = "x"
    """Along the grid azimuth (about north here)."""
    Y = "y"
    """Along the azimuth plus 90 degrees (about east here)."""
    Z = "z"
    """Down."""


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
    moment_rate: Mapping[str, NDArray]
    """Moment-rate curves ``(nm,)`` (N m/s), keyed by
    ``format.MOMENT_RATE_CURVES`` entries."""
    m0_nm: Mapping[str, float]
    """Seismic moment (N m), keyed ``"generator"`` (generator rigidity) and
    ``"sw4"`` (SW4-model rigidity)."""
    isochrones: Mapping[str, tuple[NDArray, list[NDArray]]]
    """Per segment: the onset time of each polyline ``(nlines,)`` (s), and the
    polylines, each ``(P_n, 3)`` in world km."""


class VolumeStore(Protocol):
    """Read access to a format-2 store's magnitude, material and rupture.

    ``frames`` slices and ``frame`` indices count stored frames
    (`StoreMeta.frame_times_s`). Wavefield arrays are the velocity magnitude
    ``sqrt(vx² + vy² + vz²)`` in m/s at code precision (DESIGN.md §26); there
    are no components and no time series.
    """

    meta: StoreMeta
    """The store's metadata."""

    def plane(
        self, axis: Axis, index: int, frames: slice, level: int = 0
    ) -> NDArray[np.float32]:
        """Read a plane of the magnitude over a range of frames.

        Parameters
        ----------
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's node index along `axis`, at `level`.
        frames : slice
            The frames to read.
        level : int, optional
            Pyramid level.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, rows, cols)``, each image per DESIGN.md §3.
        """

    def surface(self, frames: slice, level: int = 0) -> NDArray[np.float32]:
        """Read the free surface over a range of frames.

        Parameters
        ----------
        frames : slice
            The frames to read.
        level : int, optional
            Pyramid level.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, ni_L, nj_L)``.
        """

    def volume(self, frame: int, level: int) -> NDArray[np.float32]:
        """Read one whole frame of a pyramid level.

        Parameters
        ----------
        frame : int
            The frame index.
        level : int
            Pyramid level.

        Returns
        -------
        NDArray[np.float32]
            ``(ni_L, nj_L, nk_L)``.
        """

    def peak_plane(self, axis: Axis, index: int) -> NDArray[np.float32]:
        """Read a plane of per-node peaks of the magnitude over time, at level 0.

        Parameters
        ----------
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's level-0 node index along `axis`.

        Returns
        -------
        NDArray[np.float32]
            ``(rows, cols)``, per DESIGN.md §3.
        """

    def material_plane(
        self, name: Literal["vs", "vp", "rho"], axis: Axis, index: int, level: int = 0
    ) -> NDArray[np.float32] | None:
        """Read a plane of a material property.

        Parameters
        ----------
        name : {"vs", "vp", "rho"}
            The property: m/s for wave speeds, kg/m^3 for density.
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's node index along `axis`, at `level`.
        level : int, optional
            Pyramid level; levels above 0 exist for Vs only.

        Returns
        -------
        NDArray[np.float32] or None
            ``(rows, cols)`` per DESIGN.md §3, or None if the store has no
            such material.
        """

    def rupture(self) -> RuptureProducts | None:
        """Read the rupture products.

        Returns
        -------
        RuptureProducts or None
            The rupture, or None if the store has none.
        """

    def close(self) -> None:
        """Release the file handles."""
