"""`ViewStore`: the Python reference reader of a display store.

`ViewStore` reads a ``*.svs.h5`` file written by ``prepare``. Coded datasets
are read through HDF5's zstd filter, the codec's predictor stages are undone
and bin indices mapped back to codes (`read_coded`), and codes become
magnitudes by the inverse companding (`sim_vis_3d.store.format.expand`).
Callers that want what is on disk use the raw-code accessors
`ViewStore.codes`, `ViewStore.volume_codes` and `ViewStore.surface_codes`,
and `ViewStore.chunk_table`.

`ViewStore.grids` describes every ``/grids/{n}`` group, the volume accessors
take ``grid`` (grid 0 by default), and `ViewStore.locate_depth` maps a depth
to the one (grid, k) that owns it.

Values are "what the display shows": the magnitude at code precision, at the
levels and frame stride the store keeps. HDF5 handles are opened lazily per
process (by process id); at most `MAX_OPEN_DATASETS` datasets are open at a
time, sharing an HDF5 chunk cache of ``chunk_cache_mb``.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self

import h5py
import hdf5plugin  # noqa: F401  (registers the zstd filter)
import numpy as np
from numpy.typing import NDArray

from sim_vis_3d.geometry import Axis, NodeGrid, Sw4Georef
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store.api import Quantity, RuptureProducts, SegmentQuads, StoreMeta

MAX_OPEN_DATASETS: Final = 8
"""Datasets kept open (with their chunk caches) at once."""

_SLAB_AXIS: Final = {Axis.X: 0, Axis.Y: 1, Axis.Z: 2}
"""Position of each plane normal among (i, j, k)."""

_TIME_SERIES: Final = re.compile(r"(^|/)(vol|surface)\d+/")
"""Coded datasets with a time axis (volume and surface pyramids, any grid)."""


@dataclasses.dataclass(frozen=True)
class GridMeta:
    """One grid of a store (the ``/grids/{n}`` attributes)."""

    position: int
    """Grid number, 0 for the top grid, increasing downwards."""
    sw4_index: int
    """SW4's grid index."""
    h_m: float
    """Stored level-0 spacing (m)."""
    origin_m: tuple[float, float, float]
    """SW4 (x, y, nominal z) of level-0 node [0, 0, 0] (m)."""
    shape: tuple[int, int, int]
    """Level-0 node counts."""
    curvilinear: bool
    """Whether the grid is curvilinear."""
    layout: lay.Layout
    """Its pyramid (with its volume_finest_level)."""
    depth_top_m: float
    """Upper bound of the depths it owns (exclusive, but grid 0 owns all above)."""
    depth_bottom_m: float
    """Lower bound of the depths it owns (inclusive)."""
    level0_nk: int = 0
    """Level-0 slab layers (`format.ATTR_LEVEL0_NK`), 0 without a slab."""

    @property
    def volume_finest_level(self) -> int:
        """Finest stored volume level."""
        return self.layout.volume_finest_level


def _orient(block: NDArray, axis: Axis) -> NDArray:
    """A slab ``(..., ni', nj', nk')`` of thickness 1 as plane images.

    A depth slice (`Axis.Z`) is ``image[i, j]``; an east-west section
    (`Axis.X`) has node (i, j=col, k=nk-1-row) and a north-south section
    (`Axis.Y`) node (i=col, j, k=nk-1-row), so up is up.
    """
    match Axis(axis):
        case Axis.Z:
            image = block[..., 0]
        case Axis.X:
            image = np.swapaxes(block[..., 0, :, :], -1, -2)[..., ::-1, :]
        case Axis.Y:
            image = np.swapaxes(block[..., :, 0, :], -1, -2)[..., ::-1, :]
    return np.ascontiguousarray(image)


def spatial_rank(path: str, ndim: int) -> int:
    """Spatial rank of a coded or Vs-code dataset: 3 with a k axis, 2 without
    (a 3-D dataset is a surface time series only under ``/surface{level}``)."""
    if ndim == 4 or (ndim == 3 and not path.startswith("/surface")):
        return 3
    return 2


def read_coded(
    dataset: h5py.Dataset,
    attrs: Mapping[str, Any],
    boxes: Sequence[slice],
    rank: int,
) -> NDArray[np.uint8]:
    """Codes of a box of a coded (or Vs-code) dataset, the codec undone.

    Each predicted axis is read from the chunk boundary at or before the box's
    start, the predictor stages are undone (`layout.unpredict`), the box is cut
    out and bin indices become codes (`format.code_table` of
    `format.ATTR_CODE_STEP`).

    Parameters
    ----------
    dataset : h5py.Dataset
        The dataset.
    attrs : Mapping[str, Any]
        Its attributes (`format.ATTR_CODEC`; `format.ATTR_CODE_STEP`, which
        Vs codes do not have, step 1).
    boxes : Sequence[slice]
        One slice per axis (step 1 on the predicted spatial axes).
    rank : int
        Spatial rank (`spatial_rank`).

    Returns
    -------
    NDArray[np.uint8]
        The codes of the box.

    Raises
    ------
    format.CodecError
        For an invalid codec or code step.
    """
    codec = str(attrs[fmt.ATTR_CODEC])
    step = int(attrs.get(fmt.ATTR_CODE_STEP, 1))
    table = fmt.code_table(step)
    chunks = dataset.chunks or dataset.shape
    offset = dataset.ndim - rank
    read = [slice(*b.indices(n)) for b, n in zip(boxes, dataset.shape, strict=True)]
    keep = [slice(None)] * dataset.ndim
    for spatial in lay.predicted_axes(codec, rank):
        axis = offset + spatial
        start, stop = read[axis].start, read[axis].stop
        first = start - start % chunks[axis]
        if read[axis].step != 1:
            raise ValueError(f"{dataset.name}: a predicted axis is read with a step.")
        read[axis] = slice(first, stop)
        keep[axis] = slice(start - first, None)
    values = dataset[tuple(read)]
    if lay.predicted_axes(codec, rank):
        values = lay.unpredict(values, chunks[offset:], codec)[tuple(keep)]
    return table[values] if step != 1 else values


class ViewStore:
    """Read access to a display store's magnitude, Vs and rupture.

    Parameters
    ----------
    path : Path
        The ``*.svs.h5`` file.
    chunk_cache_mb : int, optional
        Total HDF5 chunk cache over the open datasets (MiB).

    Raises
    ------
    ValueError
        If the file's ``format_version`` is not readable.
    """

    meta: StoreMeta
    """The store's metadata; frame indices count stored frames."""
    layout: lay.Layout
    """Grid 0's physical layout (the root's)."""

    def __init__(self, path: Path, *, chunk_cache_mb: int = 256) -> None:
        """Open the file and read its metadata."""
        self.path = Path(path)
        self.chunk_cache_mb = int(chunk_cache_mb)
        self._pid = -1
        self._handle: h5py.File | None = None
        self._open: OrderedDict[str, tuple[h5py.Dataset, dict[str, Any]]] = (
            OrderedDict()
        )
        self._rupture: RuptureProducts | None = None
        self._read_meta()

    # --- handles ---------------------------------------------------------------

    def _file(self) -> h5py.File:
        """This process's open file."""
        if self._handle is None or self._pid != os.getpid():
            # After fork, never touch the parent's handles: drop them unclosed.
            self._open = OrderedDict()
            self._handle = h5py.File(
                self.path,
                "r",
                rdcc_nbytes=self.chunk_cache_mb * 2**20 // MAX_OPEN_DATASETS,
                rdcc_nslots=10007,
                rdcc_w0=0.75,
            )
            self._pid = os.getpid()
        return self._handle

    def _dataset(self, path: str) -> tuple[h5py.Dataset, dict[str, Any]]:
        """An open dataset and its attributes, least recently used closed first."""
        file = self._file()
        if path in self._open:
            self._open.move_to_end(path)
            return self._open[path]
        if path not in file:
            raise KeyError(f"{self.path} has no {path}.")
        dataset = file[path]
        entry = (dataset, dict(dataset.attrs))
        self._open[path] = entry
        while len(self._open) > MAX_OPEN_DATASETS:
            self._open.popitem(last=False)
        return entry

    def close(self) -> None:
        """Close the file in this process."""
        self._open = OrderedDict()
        if self._handle is not None and self._pid == os.getpid():
            self._handle.close()
        self._handle = None

    def __enter__(self) -> Self:
        """Return this store.

        Returns
        -------
        ViewStore
            This store.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the file."""
        self.close()

    # --- metadata --------------------------------------------------------------

    def _read_meta(self) -> None:
        """Read the root attributes, layout, companding, statistics and display."""
        file = self._file()
        attrs = file.attrs
        version = int(attrs.get(fmt.ATTR_FORMAT_VERSION, -1))
        if version != fmt.FORMAT_VERSION:
            raise ValueError(
                f"{self.path} has format_version {version}; this reads"
                f" {fmt.FORMAT_VERSION}."
            )
        self.layout = lay.Layout.from_json(str(attrs[fmt.ATTR_LAYOUT]))
        self.volume_finest_level = int(attrs[fmt.ATTR_VOLUME_FINEST_LEVEL])
        """Grid 0's finest stored volume level."""
        self.layout = dataclasses.replace(
            self.layout, volume_finest_level=self.volume_finest_level
        )
        lon, lat = (float(v) for v in attrs[fmt.ATTR_LON_LAT_ORIGIN])
        ni, nj, nk = (int(n) for n in attrs[fmt.ATTR_SHAPE])
        ox, oy, oz = (float(v) for v in attrs[fmt.ATTR_ORIGIN_M])
        grid = NodeGrid(
            h_m=float(attrs[fmt.ATTR_H_M]), origin_m=(ox, oy, oz), shape=(ni, nj, nk)
        )
        self.meta = StoreMeta(
            grid=grid,
            georef=Sw4Georef(
                lon=lon,
                lat=lat,
                azimuth_deg=float(attrs[fmt.ATTR_AZIMUTH_DEG]),
                projection=str(attrs[fmt.ATTR_PROJECTION]),
            ),
            frame_times_s=file[fmt.TIME_FRAME_S][()],
            quantities=(Quantity.VELOCITY,),
            levels=int(attrs[fmt.ATTR_LEVELS]),
            curvilinear=bool(attrs[fmt.ATTR_CURVILINEAR]),
            f_max_hz=float(attrs[fmt.ATTR_F_MAX_HZ]),
            stats={k: float(v) for k, v in file[fmt.STATS].attrs.items()},
            display={k: float(v) for k, v in file[fmt.DISPLAY].attrs.items()},
        )
        peak_attrs = file[fmt.SURFACE_PEAK.format(field="mag")].attrs
        self.vref = float(peak_attrs[fmt.ATTR_VREF])
        """Companding vref (m/s), the same on every coded dataset."""
        self.vclip = float(peak_attrs[fmt.ATTR_VCLIP])
        """Companding vclip (m/s)."""
        self.decades = float(peak_attrs[fmt.ATTR_DECADES])
        """Companding decades below vref (float; the floor is vref 10^-decades)."""
        self.input_tolerance = float(attrs[fmt.ATTR_INPUT_TOLERANCE])
        """The ``.ssi``'s ZFP tolerance the floor accounts for (m/s)."""
        self.time_aggregate = str(attrs[fmt.ATTR_TIME_AGGREGATE])
        """``none``, or ``max`` for an envelope store (preset ``small``)."""
        self.source_h_m = float(attrs[fmt.ATTR_SOURCE_H_M])
        """Node spacing of the ``.ssi`` before decimation (m)."""
        self.source_factors = tuple(int(f) for f in attrs[fmt.ATTR_SOURCE_FACTORS])
        """Per-axis decimation factors from the ``.ssi``'s nodes to level 0."""
        self.grids = tuple(
            self._grid_meta(file[fmt.GRIDS_GROUP.format(grid=n)], n)
            for n in range(int(attrs[fmt.ATTR_GRID_COUNT]))
        )
        """The grids, top first."""

    @staticmethod
    def _grid_meta(group: h5py.Group, position: int) -> GridMeta:
        """A grid's description from its group attributes."""
        attrs = group.attrs
        finest = int(attrs[fmt.ATTR_VOLUME_FINEST_LEVEL])
        layout = dataclasses.replace(
            lay.Layout.from_json(str(attrs[fmt.ATTR_LAYOUT])),
            volume_finest_level=finest,
        )
        ox, oy, oz = (float(v) for v in attrs[fmt.ATTR_ORIGIN_M])
        ni, nj, nk = (int(n) for n in attrs[fmt.ATTR_SHAPE])
        return GridMeta(
            position=position,
            sw4_index=int(attrs[fmt.ATTR_SW4_GRID_INDEX]),
            h_m=float(attrs[fmt.ATTR_H_M]),
            origin_m=(ox, oy, oz),
            shape=(ni, nj, nk),
            curvilinear=bool(attrs[fmt.ATTR_CURVILINEAR]),
            layout=layout,
            depth_top_m=float(attrs[fmt.ATTR_DEPTH_TOP_M]),
            depth_bottom_m=float(attrs[fmt.ATTR_DEPTH_BOTTOM_M]),
            level0_nk=int(attrs.get(fmt.ATTR_LEVEL0_NK, 0)),
        )

    def _path(self, template: str, grid: int, **fields: object) -> str:
        """A ``/grids/{grid}`` path of grid `grid`."""
        if not 0 <= grid < len(self.grids):
            raise IndexError(f"Grid {grid} is outside [0, {len(self.grids) - 1}].")
        return template.format(grid=grid, **fields)

    def level0_layers(self, grid: int = 0) -> int:
        """Level-0 volume layers stored (k = 0 .. this - 1) for a grid.

        Parameters
        ----------
        grid : int, optional
            Grid number.

        Returns
        -------
        int
            nk with volume_finest_level 0; the slab's `format.ATTR_LEVEL0_NK`
            otherwise, 0 without a slab.
        """
        meta = self.grids[grid]
        return meta.shape[2] if meta.volume_finest_level == 0 else meta.level0_nk

    def k_pieces(
        self, k_start: int, k_stop: int, grid: int = 0
    ) -> list[tuple[int, int, int]]:
        """The (level, k range) pieces that best cover level-0 layers [k_start, k_stop).

        Level 0 where it is stored (`level0_layers`), the volume's finest
        other level elsewhere.

        Parameters
        ----------
        k_start, k_stop : int
            Level-0 layer range of the grid.
        grid : int, optional
            Grid number.

        Returns
        -------
        list[tuple[int, int, int]]
            ``(level, k0, k1)``: layers [k0, k1) of that level, top first.
        """
        layout = self.grid_layout(grid)
        nk = layout.shape[2]
        k_start, k_stop = max(0, k_start), min(nk, k_stop)
        if k_start >= k_stop:
            return []
        slab = self.level0_layers(grid)
        pieces = []
        if k_start < slab:
            pieces.append((0, k_start, min(k_stop, slab)))
        rest = max(k_start, slab)
        if rest < k_stop:
            level = layout.volume_finest_level
            fk = layout.factors[level][2]
            pieces.append((level, rest // fk, -(-k_stop // fk)))
        return pieces

    def plane_pieces(
        self, axis: Axis, index: int, frames: slice, grid: int = 0
    ) -> list[tuple[int, tuple[int, int], NDArray[np.float32]]]:
        """A plane at level-0 `index`, from level 0 where stored, else the finest level.

        Parameters
        ----------
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            Level-0 node index along `axis`.
        frames : slice
            Stored frames.
        grid : int, optional
            Grid number.

        Returns
        -------
        list[tuple[int, tuple[int, int], NDArray[np.float32]]]
            ``(level, (k0, k1), images)`` with (k0, k1) the level-0 layers the
            piece covers and images ``(nf, rows, cols)`` as `plane` (a
            horizontal plane is one piece).
        """
        layout = self.grid_layout(grid)
        slab = self.level0_layers(grid)
        finest = layout.volume_finest_level
        position = _SLAB_AXIS[Axis(axis)]
        nk = layout.shape[2]
        if Axis(axis) is Axis.Z:
            level = 0 if index < slab else finest
            fk = layout.factors[level][2]
            return [
                (
                    level,
                    (index, index + 1),
                    self.plane(axis, index // fk, frames, level, grid),
                )
            ]
        pieces = []
        for level, k0, k1 in self.k_pieces(0, nk, grid):
            f = layout.factors[level]
            image = self.plane(axis, index // f[position], frames, level, grid)
            covered = (k0 * f[2], min(nk, k1 * f[2]))
            pieces.append((level, covered, image))
        return pieces

    def grid_layout(self, grid: int = 0) -> lay.Layout:
        """The pyramid of a grid, with its volume_finest_level."""
        return self.grids[grid].layout

    def layer_depths(self, grid: int = 0) -> NDArray[np.float64]:
        """SW4 z of every level-0 layer of a grid (m; mean depth if curvilinear).

        Parameters
        ----------
        grid : int, optional
            Grid number.

        Returns
        -------
        NDArray[np.float64]
            ``(nk,)`` z, increasing.
        """
        meta = self.grids[grid]
        if meta.curvilinear:
            path = fmt.GRIDS_LAYER_DEPTH_M.format(grid=meta.position)
            return self._file()[path][()].astype(np.float64)
        return meta.origin_m[2] + np.arange(meta.shape[2], dtype=np.float64) * meta.h_m

    def locate_depth(self, z_m: float) -> tuple[int, int]:
        """The one grid and level-0 layer that own a depth.

        Grid n owns ``depth_top_m < z <= depth_bottom_m`` (grid 0 also every z
        above, the last grid every z below); inside it z maps to the nearest
        layer (`layer_depths`), clamped to the grid.

        Parameters
        ----------
        z_m : float
            SW4 z (m, down).

        Returns
        -------
        tuple[int, int]
            ``(grid, k)``.
        """
        grid = 0
        for meta in self.grids[1:]:
            if z_m > meta.depth_top_m:
                grid = meta.position
        meta = self.grids[grid]
        if meta.curvilinear:
            return grid, int(np.argmin(np.abs(self.layer_depths(grid) - z_m)))
        k = math.floor((z_m - meta.origin_m[2]) / meta.h_m + 0.5)
        return grid, min(max(k, 0), meta.shape[2] - 1)

    def level_shape(self, level: int, grid: int = 0) -> tuple[int, int, int]:
        """Extents of a grid's ``vol{level}/mag`` without the time axis.

        Parameters
        ----------
        level : int
            Pyramid level.
        grid : int, optional
            Grid number.

        Returns
        -------
        tuple[int, int, int]
            (ni_L, nj_L, nkv_L).
        """
        return self.grid_layout(grid).volume_shape(level)

    def coded_paths(self) -> list[str]:
        """Every coded dataset: volume and surface levels, then the peaks.

        Returns
        -------
        list[str]
            Their paths.
        """
        paths = [
            fmt.SURFACE.format(level=level, field="mag")
            for level in range(self.layout.levels)
        ]
        for meta in self.grids:
            levels = range(meta.volume_finest_level, meta.layout.levels)
            if meta.level0_nk and meta.volume_finest_level:
                levels = [0, *levels]
            paths += [
                fmt.GRIDS_VOLUME.format(grid=meta.position, level=level, field="mag")
                for level in levels
            ]
            paths.append(fmt.GRIDS_PEAK.format(grid=meta.position, field="mag"))
            if meta.level0_nk:
                paths.append(
                    fmt.GRIDS_PEAK_LEVEL0.format(grid=meta.position, field="mag")
                )
        return [*paths, fmt.SURFACE_PEAK.format(field="mag")]

    # --- codes -------------------------------------------------------------------

    def codes(self, path: str, selection: Sequence[slice | int]) -> NDArray[np.uint8]:
        """Read codes of a coded dataset, with the predictor undone.

        Parameters
        ----------
        path : str
            The dataset.
        selection : Sequence[slice | int]
            One entry per axis (steps of 1); an int drops its axis.

        Returns
        -------
        NDArray[np.uint8]
            The codes.

        Raises
        ------
        IndexError
            If an int index is out of range.
        """
        dataset, attrs = self._dataset(path)
        boxes: list[slice] = []
        for n, item in zip(dataset.shape, selection, strict=True):
            if isinstance(item, slice):
                boxes.append(item)
                continue
            index = int(item)
            if not -n <= index < n:
                raise IndexError(f"{path}: index {index} is outside an axis of {n}.")
            index %= n
            boxes.append(slice(index, index + 1))
        values = read_coded(dataset, attrs, boxes, spatial_rank(path, dataset.ndim))
        drop = tuple(
            n for n, item in enumerate(selection) if not isinstance(item, slice)
        )
        return np.squeeze(values, axis=drop) if drop else values

    def read(self, path: str, selection: Sequence[slice | int]) -> NDArray[np.float32]:
        """Read magnitudes of a coded dataset (inverse companding of `codes`).

        Parameters
        ----------
        path : str
            The dataset.
        selection : Sequence[slice | int]
            As `codes`.

        Returns
        -------
        NDArray[np.float32]
            Magnitudes (m/s); code 0 reads as 0.
        """
        return fmt.expand(
            self.codes(path, selection), self.vref, self.vclip, self.decades
        ).astype(np.float32)

    def volume_codes(self, frame: int, level: int, grid: int = 0) -> NDArray[np.uint8]:
        """Codes of one whole frame of a level.

        Parameters
        ----------
        frame : int
            Stored frame.
        level : int
            Pyramid level.
        grid : int, optional
            Grid number.

        Returns
        -------
        NDArray[np.uint8]
            ``(ni_L, nj_L, nkv_L)``.
        """
        return self.codes(
            self._path(fmt.GRIDS_VOLUME, grid, level=level, field="mag"),
            (frame, *[slice(None)] * 3),
        )

    def surface_codes(self, frames: slice, level: int = 0) -> NDArray[np.uint8]:
        """Codes of the free surface over a range of frames.

        Parameters
        ----------
        frames : slice
            Stored frames.
        level : int, optional
            Pyramid level.

        Returns
        -------
        NDArray[np.uint8]
            ``(nf, ni_L, nj_L)``.
        """
        return self.codes(
            fmt.SURFACE.format(level=level, field="mag"),
            (frames, slice(None), slice(None)),
        )

    # --- magnitudes ----------------------------------------------------------------

    def _plane(
        self, path: str, axis: Axis, index: int, leading: tuple[slice, ...]
    ) -> NDArray[np.float32]:
        """A plane of a 3-D (or time + 3-D) dataset as images."""
        dataset, _ = self._dataset(path)
        position = _SLAB_AXIS[Axis(axis)]
        extent = dataset.shape[len(leading) + position]
        if not 0 <= index < extent:
            raise IndexError(f"{axis} index {index} is outside [0, {extent - 1}].")
        box: list[slice | int] = [slice(None)] * 3
        box[position] = slice(index, index + 1)
        return _orient(self.read(path, [*leading, *box]), Axis(axis))

    def plane(
        self,
        axis: Axis,
        index: int,
        frames: slice,
        level: int = 0,
        grid: int = 0,
    ) -> NDArray[np.float32]:
        """Read a plane of the magnitude over a range of frames.

        Parameters
        ----------
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's node index along `axis`, at `level`.
        frames : slice
            Stored frames.
        level : int, optional
            Pyramid level.
        grid : int, optional
            Grid number.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, rows, cols)`` (m/s), each image as `_orient`.
        """
        return self._plane(
            self._path(fmt.GRIDS_VOLUME, grid, level=level, field="mag"),
            axis,
            index,
            (frames,),
        )

    def surface(self, frames: slice, level: int = 0) -> NDArray[np.float32]:
        """Read the free surface over a range of frames.

        Parameters
        ----------
        frames : slice
            Stored frames.
        level : int, optional
            Pyramid level.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, ni_L, nj_L)`` (m/s).
        """
        return self.read(
            fmt.SURFACE.format(level=level, field="mag"),
            (frames, slice(None), slice(None)),
        )

    def volume(self, frame: int, level: int, grid: int = 0) -> NDArray[np.float32]:
        """Read one whole frame of a pyramid level.

        Parameters
        ----------
        frame : int
            Stored frame.
        level : int
            Pyramid level.

        Returns
        -------
        NDArray[np.float32]
            ``(ni_L, nj_L, nkv_L)`` (m/s); `grid` as `volume_codes`.
        """
        return fmt.expand(
            self.volume_codes(frame, level, grid), self.vref, self.vclip, self.decades
        ).astype(np.float32)

    def peak_plane(self, axis: Axis, index: int, grid: int = 0) -> NDArray[np.float32]:
        """Read a plane of per-node peaks over time, at `volume_finest_level`.

        Parameters
        ----------
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's node index along `axis` at the volume's finest level.
        grid : int, optional
            Grid number.

        Returns
        -------
        NDArray[np.float32]
            ``(rows, cols)`` (m/s), as `_orient`.
        """
        return self._plane(
            self._path(fmt.GRIDS_PEAK, grid, field="mag"), axis, index, ()
        )

    def vs_plane(
        self, axis: Axis, index: int, level: int = 0, grid: int = 0
    ) -> NDArray[np.float32] | None:
        """Read a plane of Vs.

        Parameters
        ----------
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's node index along `axis`, at `level`.
        level : int, optional
            Pyramid level.
        grid : int, optional
            Grid number.

        Returns
        -------
        NDArray[np.float32] or None
            ``(rows, cols)`` (m/s) as `_orient`, or None if the store has no
            Vs at that level.

        Raises
        ------
        IndexError
            If `index` is outside the grid.
        """
        path = self._path(fmt.GRIDS_MATERIAL_VS_CODE, grid, level=level)
        if path not in self._file():
            return None
        dataset, attrs = self._dataset(path)
        position = _SLAB_AXIS[Axis(axis)]
        if not 0 <= index < dataset.shape[position]:
            raise IndexError(
                f"{axis} index {index} is outside [0, {dataset.shape[position] - 1}]."
            )
        box: list[slice] = [slice(None)] * 3
        box[position] = slice(index, index + 1)
        codes = read_coded(dataset, attrs, box, 3)
        values = fmt.vs_decode(codes, float(attrs["min"]), float(attrs["max"]))
        return _orient(values.astype(np.float32), Axis(axis))

    def surface_vs(self) -> NDArray[np.float32] | None:
        """Level-0 Vs on the free surface.

        Returns
        -------
        NDArray[np.float32] or None
            ``(ni, nj)`` (m/s), or None without material.
        """
        if fmt.MATERIAL_VS_SURFACE_CODE not in self._file():
            return None
        dataset, attrs = self._dataset(fmt.MATERIAL_VS_SURFACE_CODE)
        codes = read_coded(dataset, attrs, [slice(None)] * 2, 2)
        return fmt.vs_decode(codes, float(attrs["min"]), float(attrs["max"])).astype(
            np.float32
        )

    def vs_attrs(self) -> dict[str, float] | None:
        """The Vs code attributes: p1, p99, min, max (the code range) and vp_max.

        Returns
        -------
        dict[str, float] or None
            The attributes (m/s; vp_max NaN without a P volimage), or None
            without material.
        """
        if fmt.MATERIAL_VS_SURFACE_CODE not in self._file():
            return None
        _, attrs = self._dataset(fmt.MATERIAL_VS_SURFACE_CODE)
        keys = (*fmt.MATERIAL_ATTRS, fmt.ATTR_VP_MAX)
        return {key: float(attrs[key]) for key in keys}

    def frame_max(self) -> NDArray[np.float32]:
        """The per-stored-frame maximum of the magnitude.

        Returns
        -------
        NDArray[np.float32]
            ``(nt,)`` (m/s).
        """
        return self._file()[fmt.FRAME_MAX][()]

    def rupture(self) -> RuptureProducts | None:
        """Read the rupture products.

        Returns
        -------
        RuptureProducts or None
            The rupture, or None if the store has none.
        """
        if self._rupture is not None:
            return self._rupture
        file = self._file()
        if fmt.RUPTURE not in file:
            return None
        group = file[fmt.RUPTURE]
        segments = {}
        isochrones = {}
        for name in file[fmt.RUPTURE_SEGMENTS]:
            segments[name] = SegmentQuads(
                quad_vertices_km=file[
                    fmt.SEGMENT_QUAD_VERTICES_KM.format(segment=name)
                ][()],
                triangles=file[fmt.SEGMENT_TRIANGLES.format(segment=name)][()],
                cell_ij=file[fmt.SEGMENT_CELL_IJ.format(segment=name)][()],
                slip_m=file[fmt.SEGMENT_SLIP_M.format(segment=name)][()],
                final_slip_m=file[fmt.SEGMENT_FINAL_SLIP_M.format(segment=name)][()],
                onset_s=file[fmt.SEGMENT_ONSET_S.format(segment=name)][()],
            )
            offsets = file[fmt.ISOCHRONE_OFFSETS.format(segment=name)][()].astype(
                np.int64
            )
            lines = file[fmt.ISOCHRONE_POLYLINES.format(segment=name)][()]
            isochrones[name] = (
                file[fmt.ISOCHRONE_LEVEL_S.format(segment=name)][()],
                [lines[a:b] for a, b in itertools.pairwise(offsets)],
            )
        m0 = {"generator": float(group.attrs[fmt.ATTR_M0_GENERATOR_NM])}
        if np.isfinite(group.attrs[fmt.ATTR_M0_SW4_NM]):
            m0["sw4"] = float(group.attrs[fmt.ATTR_M0_SW4_NM])
        self._rupture = RuptureProducts(
            segments=segments,
            slip_time_s=file[fmt.RUPTURE_SLIP_TIME_S][()],
            slip_max_m=float(group.attrs[fmt.ATTR_SLIP_MAX_M]),
            hypocentre_km=np.asarray(group.attrs[fmt.ATTR_HYPOCENTRE_WORLD_KM]),
            moment_time_s=file[fmt.MOMENT_RATE_TIME_S][()],
            moment_rate=file[fmt.MOMENT_RATE][()],
            m0_nm=m0,
            isochrones=isochrones,
        )
        return self._rupture

    # --- chunk tables -------------------------------------------------------------

    def chunk_table(self, path: str) -> NDArray[np.uint64]:
        """A coded dataset's chunk-offset table.

        Parameters
        ----------
        path : str
            The coded dataset.

        Returns
        -------
        NDArray[np.uint64]
            ``(frames, chunks per frame, 2)`` byte offsets and sizes (one
            frame for the peaks).
        """
        return self._file()[lay.chunk_table_path(path)][()]

    def check_chunk_tables(self, samples: int | None = 16, seed: int = 0) -> list[str]:
        """Compare chunk-offset tables with HDF5's own chunk index.

        Parameters
        ----------
        samples : int or None, optional
            Chunks to check per dataset, at random; None checks all.
        seed : int, optional
            Seed of the sample.

        Returns
        -------
        list[str]
            One message per disagreement; empty if all agree.
        """
        rng = np.random.default_rng(seed)
        problems = []
        for path in self.coded_paths():
            dataset, _ = self._dataset(path)
            assert dataset.chunks is not None
            time_axis = _TIME_SERIES.search(path) is not None
            shape = dataset.shape[1:] if time_axis else dataset.shape
            chunks = dataset.chunks[1:] if time_axis else dataset.chunks
            frame = lay.chunk_offsets(shape, chunks)
            table = self.chunk_table(path)
            nt = dataset.shape[0] if time_axis else 1
            if table.shape != (nt, len(frame), 2):
                problems.append(
                    f"{path}: table shape {table.shape} does not fit the data."
                )
                continue
            total = nt * len(frame)
            picks = (
                np.arange(total) if samples is None else rng.integers(0, total, samples)
            )
            for pick in picks:
                t, n = divmod(int(pick), len(frame))
                coord = (t, *frame[n]) if time_axis else frame[n]
                info = dataset.id.get_chunk_info_by_coord(coord)
                if (info.byte_offset, info.size) != tuple(int(v) for v in table[t, n]):
                    problems.append(f"{path}: chunk {coord} differs.")
        return problems
