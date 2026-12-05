"""`ViewStore`: the Python reference reader of a format-2 scene store (DESIGN.md §4.6, §23).

`ViewStore` implements the `sim_vis_3d.store.api.VolumeStore` protocol over a
``*.svs.h5`` file written by ``prepare``. Coded datasets are read through
HDF5's zstd filter, the k-difference predictor is undone
(`sim_vis_3d.store.layout.k_cumsum`), and codes become magnitudes by the
inverse companding (`sim_vis_3d.store.format.expand`). Callers that want what
is on disk (the Rust reader uploads codes as R8 textures) use the raw-code
accessors `ViewStore.codes`, `ViewStore.volume_codes` and
`ViewStore.surface_codes`, and `ViewStore.chunk_table`.

Values are "what the display shows": the magnitude at code precision, at the
levels and frame stride the store keeps.

**Processes.** The store holds only its path and options across ``fork`` and
pickling; HDF5 handles are opened lazily in each process (by process id).
At most `MAX_OPEN_DATASETS` datasets are open at a time, sharing an HDF5
chunk cache of ``chunk_cache_mb``. Only the small rupture products are cached
in Python.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Literal, Self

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


def _orient(block: NDArray, axis: Axis) -> NDArray:
    """A slab ``(..., ni', nj', nk')`` of thickness 1 as DESIGN.md §3 images."""
    match Axis(axis):
        case Axis.Z:
            image = block[..., 0]
        case Axis.X:
            image = np.swapaxes(block[..., 0, :, :], -1, -2)[..., ::-1, :]
        case Axis.Y:
            image = np.swapaxes(block[..., :, 0, :], -1, -2)[..., ::-1, :]
    return np.ascontiguousarray(image)


class ViewStore:
    """The `VolumeStore` protocol over a scene store file.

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
    """The store's physical layout."""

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

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the path and options only, never HDF5 handles."""
        return {"path": self.path, "chunk_cache_mb": self.chunk_cache_mb}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Reopen lazily in the receiving process."""
        self.__init__(state["path"], chunk_cache_mb=state["chunk_cache_mb"])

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
        if version not in fmt.READERS_ACCEPT:
            raise ValueError(
                f"{self.path} has format_version {version}; this reads {fmt.READERS_ACCEPT}."
            )
        self.layout = lay.Layout.from_json(str(attrs[fmt.ATTR_LAYOUT]))
        self.volume_finest_level = int(attrs.get(fmt.ATTR_VOLUME_FINEST_LEVEL, 0))
        """Finest stored volume level (0 for stores without the attribute, §31)."""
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
        peak_attrs = file[fmt.PEAK.format(field="mag")].attrs
        self.vref = float(peak_attrs[fmt.ATTR_VREF])
        """Companding vref (m/s), the same on every coded dataset."""
        self.vclip = float(peak_attrs[fmt.ATTR_VCLIP])
        """Companding vclip (m/s)."""
        self.decades = float(peak_attrs[fmt.ATTR_DECADES])
        """Companding decades below vref (float; the floor is vref 10^-decades)."""
        self.input_tolerance = float(attrs.get(fmt.ATTR_INPUT_TOLERANCE, 0.0))
        """The ``.ssi``'s ZFP tolerance the floor accounts for (m/s)."""
        self.time_aggregate = str(attrs.get(fmt.ATTR_TIME_AGGREGATE, "none"))
        """``none``, or ``max`` for an envelope store (preset ``small``)."""
        self.source_h_m = float(attrs[fmt.ATTR_SOURCE_H_M])
        """Node spacing of the ``.ssi`` before decimation (m)."""
        self.source_factors = tuple(int(f) for f in attrs[fmt.ATTR_SOURCE_FACTORS])
        """Per-axis block-mean factors from the ``.ssi``'s nodes to level 0."""
        self.quantity_check = json.loads(str(attrs[fmt.ATTR_QUANTITY_CHECK]))
        """V1's record (the root ``quantity_check`` attribute)."""

    def level_shape(self, level: int) -> tuple[int, int, int]:
        """Extents of ``/vol{level}/mag`` without the time axis.

        Parameters
        ----------
        level : int
            Pyramid level.

        Returns
        -------
        tuple[int, int, int]
            (ni_L, nj_L, nkv_L).
        """
        return self.layout.volume_shape(level)

    def level_factors(self, level: int) -> tuple[int, int, int]:
        """Cumulative per-axis factors of a level.

        Parameters
        ----------
        level : int
            Pyramid level.

        Returns
        -------
        tuple[int, int, int]
            (fi, fj, fk).
        """
        return self.layout.factors[level]

    def coded_paths(self) -> list[str]:
        """Every coded dataset: volume and surface levels, then the peaks.

        Returns
        -------
        list[str]
            Their paths.
        """
        paths = []
        for level in range(self.layout.levels):
            if level >= self.volume_finest_level:
                paths.append(fmt.VOLUME.format(level=level, field="mag"))
            paths.append(fmt.SURFACE.format(level=level, field="mag"))
        return [
            *paths,
            fmt.PEAK.format(field="mag"),
            fmt.SURFACE_PEAK.format(field="mag"),
        ]

    # --- codes -------------------------------------------------------------------

    def k_edge(self, path: str) -> int:
        """The chunk edge along k of a coded dataset with a k axis.

        Parameters
        ----------
        path : str
            The dataset.

        Returns
        -------
        int
            Its chunk edge along the last axis.
        """
        dataset, _ = self._dataset(path)
        assert dataset.chunks is not None
        return int(dataset.chunks[-1])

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
        if attrs[fmt.ATTR_PREDICTOR] == fmt.PREDICTOR_K_DIFFERENCE:
            stored = dataset[(*boxes[:-1], slice(None))]
            values = lay.k_cumsum(stored, self.k_edge(path))[..., boxes[-1]]
        else:
            values = dataset[tuple(boxes)]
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

    def volume_codes(self, frame: int, level: int) -> NDArray[np.uint8]:
        """Codes of one whole frame of a level.

        Parameters
        ----------
        frame : int
            Stored frame.
        level : int
            Pyramid level.

        Returns
        -------
        NDArray[np.uint8]
            ``(ni_L, nj_L, nkv_L)``.
        """
        return self.codes(
            fmt.VOLUME.format(level=level, field="mag"), (frame, *[slice(None)] * 3)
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

    # --- the protocol ------------------------------------------------------------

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
            Stored frames.
        level : int, optional
            Pyramid level.

        Returns
        -------
        NDArray[np.float32]
            ``(nf, rows, cols)`` (m/s), each image per DESIGN.md §3.
        """
        return self._plane(
            fmt.VOLUME.format(level=level, field="mag"), axis, index, (frames,)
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

    def volume(self, frame: int, level: int) -> NDArray[np.float32]:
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
            ``(ni_L, nj_L, nkv_L)`` (m/s).
        """
        return fmt.expand(
            self.volume_codes(frame, level), self.vref, self.vclip, self.decades
        ).astype(np.float32)

    def peak_plane(self, axis: Axis, index: int) -> NDArray[np.float32]:
        """Read a plane of per-node peaks over time, at `volume_finest_level`.

        Parameters
        ----------
        axis : Axis
            The plane's normal, in SW4 axes.
        index : int
            The plane's node index along `axis` at the volume's finest level
            (level 0 in stores without ``volume_finest_level``).

        Returns
        -------
        NDArray[np.float32]
            ``(rows, cols)`` (m/s), per DESIGN.md §3.
        """
        return self._plane(fmt.PEAK.format(field="mag"), axis, index, ())

    def surface_peak(self) -> NDArray[np.float32]:
        """Read the free surface's per-node peaks.

        Returns
        -------
        NDArray[np.float32]
            ``(ni, nj)`` (m/s).
        """
        return self.read(
            fmt.SURFACE_PEAK.format(field="mag"), (slice(None), slice(None))
        )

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
            such material or level.

        Raises
        ------
        IndexError
            If `index` is outside the grid.
        """
        file = self._file()
        coded = fmt.MATERIAL_VS_CODE.format(level=level)
        if name == "vs" and coded in file:
            path = coded
        elif level == 0:
            path = fmt.MATERIAL.format(name=name)
        else:
            path = fmt.MATERIAL_VS_LEVEL.format(level=level)
        if (level > 0 and name != "vs") or path not in file:
            return None
        dataset, attrs = self._dataset(path)
        position = _SLAB_AXIS[Axis(axis)]
        if not 0 <= index < dataset.shape[position]:
            raise IndexError(
                f"{axis} index {index} is outside [0, {dataset.shape[position] - 1}]."
            )
        box: list[slice] = [slice(None)] * 3
        box[position] = slice(index, index + 1)
        values = dataset[tuple(box)]
        if path == coded:
            values = fmt.vs_decode(values, float(attrs["min"]), float(attrs["max"]))
        return _orient(values.astype(np.float32), Axis(axis))

    def surface_vs(self) -> NDArray[np.float32] | None:
        """Level-0 Vs on the free surface.

        Returns
        -------
        NDArray[np.float32] or None
            ``(ni, nj)`` (m/s): the surface Vs codes decoded, or k = 0 of the
            level-0 float Vs of an older store; None without material.
        """
        file = self._file()
        if fmt.MATERIAL_VS_SURFACE_CODE in file:
            dataset, attrs = self._dataset(fmt.MATERIAL_VS_SURFACE_CODE)
            return fmt.vs_decode(
                dataset[()], float(attrs["min"]), float(attrs["max"])
            ).astype(np.float32)
        path = fmt.MATERIAL.format(name="vs")
        return file[path][:, :, 0].astype(np.float32) if path in file else None

    def material_attrs(self, name: str) -> dict[str, float] | None:
        """The p1, p99, min and max of a material property.

        Parameters
        ----------
        name : str
            ``vs``, ``vp`` or ``rho``.

        Returns
        -------
        dict[str, float] or None
            The attributes, or None if absent. A code-material store (§31)
            has them for Vs only (min and max are the code range), and Vp's
            maximum only (the other entries NaN).
        """
        file = self._file()
        path = fmt.MATERIAL.format(name=name)
        if path in file:
            _, attrs = self._dataset(path)
            return {key: float(attrs[key]) for key in fmt.MATERIAL_ATTRS}
        if fmt.MATERIAL_VS_SURFACE_CODE not in file:
            return None
        _, attrs = self._dataset(fmt.MATERIAL_VS_SURFACE_CODE)
        if name == "vs":
            return {key: float(attrs[key]) for key in fmt.MATERIAL_ATTRS}
        vp_max = float(attrs[fmt.ATTR_VP_MAX])
        if name != "vp" or not np.isfinite(vp_max):
            return None
        return {"p1": np.nan, "p99": np.nan, "min": np.nan, "max": vp_max}

    def frame_max(self) -> NDArray[np.float32]:
        """The per-stored-frame maximum of the magnitude.

        Returns
        -------
        NDArray[np.float32]
            ``(nt,)`` (m/s).
        """
        return self._file()[fmt.FRAME_MAX][()]

    def grid_surface(self) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
        """The curvilinear grid's surface elevation and layer depths.

        Returns
        -------
        tuple[NDArray[np.float32], NDArray[np.float32]] or None
            ``(ni, nj)`` elevation (m) and ``(nk,)`` mean depth of each layer
            (m), or None for a flat store.
        """
        file = self._file()
        if fmt.GRID_SURFACE_ELEVATION_M not in file:
            return None
        return file[fmt.GRID_SURFACE_ELEVATION_M][()], file[fmt.GRID_LAYER_DEPTH_M][()]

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
            moment_rate={
                curve: file[fmt.MOMENT_RATE.format(curve=curve)][()]
                for curve in fmt.MOMENT_RATE_CURVES
                if fmt.MOMENT_RATE.format(curve=curve) in file
            },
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
            time_axis = path.startswith(("/vol", "/surface"))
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
