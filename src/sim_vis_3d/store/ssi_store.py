"""A `VolumeStore` over a raw SW4 ``.ssi`` file: the slow reference path.

`SsiStore` reads SW4's file directly, so every read decodes SW4's chunks,
which span ``bufferInterval`` frames and whole MPI-rank windows (DESIGN.md
§1). It is meant for tests and for ``prepare``, not for interactive viewing.

It stores no derived data. The quantity is the one SW4 wrote, read as is (no
time differentiation or integration; DESIGN.md §5.1). Pyramid levels are
computed on the fly as the store defines them (DESIGN.md §4.2): level L >= 1
is the 2 x 2 x 2 block mean of level L - 1, with the last layer of an odd
axis repeated. Material, peaks statistics and rupture are not in an ``.ssi``,
so `SsiStore.material_plane` and `SsiStore.rupture` return None, and
`SsiStore.peak_plane` is computed by reading every frame of the plane.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sim_vis_3d.geometry import Axis, NodeGrid
from sim_vis_3d.store import format as store_format
from sim_vis_3d.store.api import (
    Component,
    Quantity,
    RuptureProducts,
    StoreMeta,
)
from sim_vis_3d.sw4.case import Sw4Case
from sim_vis_3d.sw4.ssi import SsiFile, frame_times

_COMPONENT_INDEX = {Component.X: 0, Component.Y: 1, Component.Z: 2}
"""SW4 component number of each component."""

_AXIS_INDEX = {Axis.X: 0, Axis.Y: 1, Axis.Z: 2}
"""Position of each axis among the spatial axes (i, j, k)."""


def pyramid_levels(ni: int, nj: int) -> int:
    """Return the number of pyramid levels of a grid (DESIGN.md §4.2).

    Parameters
    ----------
    ni, nj : int
        Level-0 nodes along SW4 x and y.

    Returns
    -------
    int
        Levels, level 0 included: level L + 1 exists while level L has
        max(ni_L, nj_L) >= `format.MIN_PYRAMID_EXTENT`.
    """
    levels = 1
    while max(ni, nj) >= store_format.MIN_PYRAMID_EXTENT:
        ni, nj = (ni + 1) // 2, (nj + 1) // 2
        levels += 1
    return levels


def _pair_mean(values: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    """Mean of adjacent pairs along an axis, the last layer repeated if odd."""
    if values.shape[axis] % 2:
        last = np.take(values, [-1], axis=axis)
        values = np.concatenate([values, last], axis=axis)
    even = np.take(values, np.arange(0, values.shape[axis], 2), axis=axis)
    odd = np.take(values, np.arange(1, values.shape[axis], 2), axis=axis)
    return 0.5 * (even + odd)


def block_mean(
    values: NDArray, level: int, axes: Sequence[int] = (-3, -2, -1)
) -> NDArray[np.float64]:
    """Reduce a level-0 block to pyramid level `level`.

    Parameters
    ----------
    values : NDArray
        Level-0 values; `axes` are the spatial axes to reduce.
    level : int
        Pyramid level L >= 0.
    axes : Sequence[int], optional
        The spatial axes; the last three by default.

    Returns
    -------
    NDArray[np.float64]
        L successive 2 x 2 x 2 block means, each repeating the last layer of an
        odd axis. A block that starts at a multiple of 2**L along every axis
        and ends at a multiple of 2**L or at the grid's end reduces exactly as
        it would within the whole grid.
    """
    result = np.asarray(values, dtype=np.float64)
    for _ in range(level):
        for axis in axes:
            result = _pair_mean(result, axis)
    return result


class SsiStore:
    """The `VolumeStore` protocol over an SW4 ``.ssi`` file.

    Parameters
    ----------
    case : Sw4Case
        The SW4 input that wrote the file.
    ssi : Path
        The ``.ssi`` file.
    quantity : Quantity | None, optional
        What the file holds; by default `Sw4Case.ssi_quantity`.
    chunk_cache_mb : int, optional
        HDF5 chunk cache per component (MiB).

    Raises
    ------
    ValueError
        If the quantity is unknown and not given, or the file's grid azimuth
        differs from the input's.
    """

    meta: StoreMeta
    """The store's metadata. Its statistics and display maps are empty."""

    def __init__(
        self,
        case: Sw4Case,
        ssi: Path,
        *,
        quantity: Quantity | None = None,
        chunk_cache_mb: int = 512,
    ) -> None:
        """Open the file and describe it."""
        quantity = quantity if quantity is not None else case.ssi_quantity()
        if quantity is None:
            raise ValueError(
                f"Cannot tell what {ssi} holds from {case.input_path}'s"
                f" {case.source_kind} source; pass quantity= explicitly."
            )
        spec = case.ssi_spec_for(ssi)
        self._file = SsiFile(ssi, chunk_cache_mb=chunk_cache_mb)
        header = self._file.header
        if abs(header.azimuth_deg - case.georef.azimuth_deg) > 1e-6:
            self._file.close()
            raise ValueError(
                f"{ssi}'s grid azimuth {header.azimuth_deg} differs from"
                f" {case.input_path}'s {case.georef.azimuth_deg}."
            )
        _, ni, nj, nk = header.shape
        self._quantity = Quantity(quantity)
        prefilter = case.prefilter
        self.meta = StoreMeta(
            grid=NodeGrid(h_m=header.h_m, origin_m=header.origin_m, shape=(ni, nj, nk)),
            georef=case.georef,
            frame_times_s=frame_times(header, spec.dump_interval),
            quantities=(self._quantity,),
            levels=pyramid_levels(ni, nj),
            curvilinear=header.has_z_coordinates,
            f_max_hz=prefilter.fc2_hz if prefilter is not None else float("nan"),
            stats={},
            display={},
        )

    @property
    def ssi(self) -> SsiFile:
        """The open ``.ssi`` file.

        Returns
        -------
        SsiFile
            The file, for reads this protocol does not cover.
        """
        return self._file

    def _check(self, quantity: Quantity, level: int) -> None:
        """Raise unless the quantity is the file's and the level exists."""
        if Quantity(quantity) != self._quantity:
            raise ValueError(
                f"This .ssi holds {self._quantity.value}, not {Quantity(quantity).value};"
                " SsiStore does not integrate or differentiate."
            )
        if not 0 <= level < self.meta.levels:
            raise ValueError(f"Level {level} is not in [0, {self.meta.levels - 1}].")

    def _read(
        self, components: Sequence[Component], frames: slice, box: Sequence[slice]
    ) -> NDArray[np.float32]:
        """``(nf, ncomp, ni', nj', nk')`` of a level-0 box."""
        return np.stack(
            [
                self._file.read(_COMPONENT_INDEX[Component(c)], frames, *box)
                for c in components
            ],
            axis=1,
        )

    def plane(
        self,
        quantity: Quantity,
        components: Sequence[Component],
        axis: Axis,
        index: int,
        frames: slice,
        level: int = 0,
    ) -> NDArray[np.float32]:
        """Read a plane of the wavefield over a range of frames.

        Parameters
        ----------
        quantity : Quantity
            The quantity to read; it must be the file's.
        components : Sequence[Component]
            The components to read, in output order.
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's node index along `axis`, at `level`.
        frames : slice
            The frames to read.
        level : int, optional
            Pyramid level, computed from level 0.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, ncomp, rows, cols)``, each image per DESIGN.md §3.

        Raises
        ------
        IndexError
            If `index` is outside the level's grid.
        """
        self._check(quantity, level)
        axis = Axis(axis)
        position = _AXIS_INDEX[axis]
        extent = self.meta.grid.level(level).shape[position]
        if not 0 <= index < extent:
            raise IndexError(f"{axis} index {index} is outside [0, {extent - 1}].")
        factor = 1 << level
        box = [slice(None)] * 3
        box[position] = slice(index * factor, (index + 1) * factor)
        block = block_mean(self._read(components, frames, box), level)
        match axis:
            case Axis.Z:
                image = block[..., 0]
            case Axis.X:
                image = np.swapaxes(block[:, :, 0], -1, -2)[..., ::-1, :]
            case Axis.Y:
                image = np.swapaxes(block[:, :, :, 0], -1, -2)[..., ::-1, :]
        return np.ascontiguousarray(image, dtype=np.float32)

    def surface(
        self, quantity: Quantity, components: Sequence[Component], frames: slice
    ) -> NDArray[np.float32]:
        """Read the free surface (the top layer, k = 0) over a range of frames.

        Parameters
        ----------
        quantity : Quantity
            The quantity to read; it must be the file's.
        components : Sequence[Component]
            The components to read, in output order.
        frames : slice
            The frames to read.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, ncomp, ni, nj)``.
        """
        self._check(quantity, 0)
        return self._read(components, frames, [slice(None), slice(None), slice(0, 1)])[
            ..., 0
        ]

    def series(
        self, quantity: Quantity, i: int, j: int, k: int, frames: slice = slice(None)
    ) -> NDArray[np.float32]:
        """Read the time series of all three components at one node.

        Parameters
        ----------
        quantity : Quantity
            The quantity to read; it must be the file's.
        i, j, k : int
            The node's level-0 index.
        frames : slice, optional
            The frames to read; all by default.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, 3)``, components x, y, z.

        Raises
        ------
        IndexError
            If the node is outside the grid.
        """
        self._check(quantity, 0)
        for value, extent, name in zip(
            (i, j, k), self.meta.grid.shape, "ijk", strict=True
        ):
            if not 0 <= value < extent:
                raise IndexError(f"Node {name} = {value} is outside [0, {extent - 1}].")
        box = [slice(i, i + 1), slice(j, j + 1), slice(k, k + 1)]
        return self._read(tuple(Component), frames, box)[:, :, 0, 0, 0]

    def volume(
        self,
        quantity: Quantity,
        components: Sequence[Component],
        frame: int,
        level: int,
    ) -> NDArray[np.float32]:
        """Read one whole frame of a pyramid level.

        Parameters
        ----------
        quantity : Quantity
            The quantity to read; it must be the file's.
        components : Sequence[Component]
            The components to read, in output order.
        frame : int
            The frame index.
        level : int
            Pyramid level, computed from level 0.

        Returns
        -------
        NDArray[np.float32]
            ``(ncomp, ni_L, nj_L, nk_L)``.

        Raises
        ------
        IndexError
            If `frame` is outside the file.
        """
        self._check(quantity, level)
        nt = self.meta.frame_times_s.size
        if not -nt <= frame < nt:
            raise IndexError(f"Frame {frame} is outside [0, {nt - 1}].")
        frame %= nt
        block = self._read(components, slice(frame, frame + 1), [slice(None)] * 3)[0]
        return block_mean(block, level).astype(np.float32)

    def peak_plane(
        self,
        quantity: Quantity,
        measure: Literal["hmag", "mag"],
        axis: Axis,
        index: int,
    ) -> NDArray[np.float32]:
        """Compute a plane of per-node peaks over every frame, at level 0.

        Parameters
        ----------
        quantity : Quantity
            The quantity; it must be the file's.
        measure : {"hmag", "mag"}
            Horizontal norm sqrt(x² + y²) or full norm sqrt(x² + y² + z²).
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's level-0 node index along `axis`.

        Returns
        -------
        NDArray[np.float32]
            ``(rows, cols)``, per DESIGN.md §3.

        Raises
        ------
        ValueError
            If `measure` is not ``hmag`` or ``mag``.
        """
        if measure not in store_format.PEAK_MEASURES:
            raise ValueError(f"A peak measure is hmag or mag, not {measure}.")
        components = (
            (Component.X, Component.Y) if measure == "hmag" else tuple(Component)
        )
        plane = self.plane(quantity, components, axis, index, slice(None))
        norm = np.sqrt(np.sum(plane.astype(np.float64) ** 2, axis=1))
        return norm.max(axis=0).astype(np.float32)

    def material_plane(
        self, name: Literal["vs", "vp", "rho"], axis: Axis, index: int, level: int = 0
    ) -> NDArray[np.float32] | None:
        """Return None: an ``.ssi`` holds no material.

        Parameters
        ----------
        name : {"vs", "vp", "rho"}
            The property.
        axis : Axis
            The plane's normal.
        index : int
            The plane's node index.
        level : int, optional
            Pyramid level.

        Returns
        -------
        None
            Always.
        """
        return None

    def rupture(self) -> RuptureProducts | None:
        """Return None: an ``.ssi`` holds no rupture.

        Returns
        -------
        None
            Always.
        """
        return None

    def close(self) -> None:
        """Close the ``.ssi`` file."""
        self._file.close()
