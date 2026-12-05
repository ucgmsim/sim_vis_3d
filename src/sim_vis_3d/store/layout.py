"""The physical layout of a format-2 scene store, for its two presets.

`sim_vis_3d.store.format` names what a store holds; this module computes the
rest: the pyramid's per-axis factors and extents, chunk shapes, the 2x block
mean between levels, the k-difference predictor and its inverse, the HDF5
creation arguments, and chunk-offset tables (DESIGN.md §23, §27).

A `Layout` is resolved for one run's grid by `Layout.create` and written as
JSON to the root attribute `format.ATTR_LAYOUT` (`Layout.to_json`), so a
reader never infers it from the data (`Layout.from_json`).

Presets (`Preset`, DESIGN.md §30): ``default`` keeps every SW4 frame;
``small`` stores one frame per `SMALL_WINDOW_S` holding the per-node maximum
of the magnitude over that window of SW4 frames (`window_max`). Every level
covers the full depth in both.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Final

import h5py
import hdf5plugin
import numpy as np
from numpy.typing import NDArray

from sim_vis_3d.store import format as fmt

SMALL_WINDOW_S: Final = 0.5
"""Length of the ``small`` preset's time window (s): the window holds
round(SMALL_WINDOW_S / SW4 frame interval) SW4 frames."""

AGGREGATE_NONE: Final = "none"
"""`Layout.time_aggregate` of the ``default`` preset: every SW4 frame as is."""
AGGREGATE_MAX: Final = "max"
"""`Layout.time_aggregate` of the ``small`` preset: per-node window maximum."""


class Preset(StrEnum):
    """What a store keeps (DESIGN.md §30)."""

    DEFAULT = "default"
    """Every frame, every level at full depth."""
    SMALL = "small"
    """One frame per 0.5 s: the per-node maximum of mag over the window."""


def window_max(
    mag: NDArray[np.float32], starts: Sequence[int] | NDArray[np.intp]
) -> NDArray[np.float32]:
    """Per-node maximum over time windows (the ``small`` preset's frames).

    Parameters
    ----------
    mag : NDArray[np.float32]
        ``(nf, ...)`` magnitudes.
    starts : Sequence[int] or NDArray[np.intp]
        Increasing first frames of the windows (relative to `mag`); window w
        is ``[starts[w], starts[w + 1])``, the last ends at ``nf``.

    Returns
    -------
    NDArray[np.float32]
        ``(len(starts), ...)`` window maxima.
    """
    if len(starts) == mag.shape[0]:
        return mag
    return np.maximum.reduceat(mag, np.asarray(starts, dtype=np.intp), axis=0)


def pyramid_factors(
    shape: Sequence[int],
    max_values: int = fmt.PYRAMID_MAX_VALUES,
    min_levels: int = 1,
) -> list[tuple[int, int, int]]:
    """Cumulative per-axis factors of every pyramid level (DESIGN.md §27.1).

    Parameters
    ----------
    shape : Sequence[int]
        Level-0 extents (ni, nj, nk).
    max_values : int, optional
        The coarsest level is the first with at most this many nodes.
    min_levels : int, optional
        At least this many levels, while some axis can still halve (a grid
        below the top whose volume starts at level N gets N + 1, DESIGN.md §33.3).

    Returns
    -------
    list[tuple[int, int, int]]
        Factors (fi, fj, fk) of levels 0..Lmax; level 0 is (1, 1, 1). An axis
        halves (``n -> ceil(n / 2)``) while the result keeps at least
        `format.PYRAMID_MIN_EXTENT` nodes.
    """
    factors = [(1, 1, 1)]
    extent = [int(n) for n in shape]
    while math.prod(extent) > max_values or len(factors) < min_levels:
        step = [2 if -(-n // 2) >= fmt.PYRAMID_MIN_EXTENT else 1 for n in extent]
        if step == [1, 1, 1]:
            break
        extent = [-(-n // s) for n, s in zip(extent, step, strict=True)]
        f = factors[-1]
        factors.append((f[0] * step[0], f[1] * step[1], f[2] * step[2]))
    return factors


def level_extent(shape: Sequence[int], factors: Sequence[int]) -> tuple[int, ...]:
    """Extents ``ceil(n / f)`` of a level.

    Parameters
    ----------
    shape : Sequence[int]
        Level-0 extents.
    factors : Sequence[int]
        The level's cumulative factors, one per axis of `shape`.

    Returns
    -------
    tuple[int, ...]
        The level's extents.
    """
    return tuple(-(-int(n) // int(f)) for n, f in zip(shape, factors, strict=True))


def halve(values: NDArray, step: Sequence[int]) -> NDArray[np.float32]:
    """Block mean over 2 nodes along each of the last three axes with step 2.

    An odd extent is padded by repeating its last node. The mean is taken one
    axis at a time, i then j then k, as ``(a + b) * 0.5`` in float32.

    Parameters
    ----------
    values : NDArray
        ``(..., ni, nj, nk)`` physical values.
    step : Sequence[int]
        1 or 2 for each of the last three axes.

    Returns
    -------
    NDArray[np.float32]
        The coarser values.
    """
    out = np.asarray(values, dtype=np.float32)
    for offset, s in enumerate(step):
        if s == 1:
            continue
        axis = out.ndim - 3 + offset
        if out.shape[axis] % 2:
            last = np.take(out, [-1], axis=axis)
            out = np.concatenate([out, last], axis=axis)
        even = np.take(out, np.arange(0, out.shape[axis], 2), axis=axis)
        odd = np.take(out, np.arange(1, out.shape[axis], 2), axis=axis)
        out = (even + odd) * np.float32(0.5)
    return out


def source_factor(h_m: float, finest_spacing_m: float) -> int:
    """The smallest power of two f with ``h_m * f >= finest_spacing_m`` (DESIGN.md §29).

    Parameters
    ----------
    h_m : float
        The input's node spacing (m).
    finest_spacing_m : float
        The finest spacing to store (m); 0 keeps the input's.

    Returns
    -------
    int
        The decimation factor, the same on every axis (1 for none).
    """
    factor = 1
    while finest_spacing_m > 0 and h_m * factor < finest_spacing_m * (1 - 1e-9):
        factor *= 2
    return factor


def halve_centred(values: NDArray, step: Sequence[int]) -> NDArray[np.float32]:
    """Keep every second node of each axis with step 2, low-passed on the kept node.

    Node m of the output is ``x[2m-1]/4 + x[2m]/2 + x[2m+1]/4`` (indices clamped to
    the axis), so it sits exactly on source node 2m (DESIGN.md §33.2), unlike `halve`,
    whose mean sits half-way between two nodes.

    Parameters
    ----------
    values : NDArray
        ``(..., ni, nj, nk)`` physical values.
    step : Sequence[int]
        1 or 2 for each of the last three axes.

    Returns
    -------
    NDArray[np.float32]
        ``ceil(n / 2)`` nodes along each halved axis.
    """
    out = np.asarray(values, dtype=np.float32)
    for offset, s in enumerate(step):
        if s == 1:
            continue
        axis = out.ndim - 3 + offset
        n = out.shape[axis]
        centre = np.arange(0, n, 2)
        lower = np.take(out, np.maximum(centre - 1, 0), axis=axis)
        upper = np.take(out, np.minimum(centre + 1, n - 1), axis=axis)
        middle = np.take(out, centre, axis=axis)
        out = (lower + upper) * np.float32(0.25) + middle * np.float32(0.5)
    return out


def subsample(values: NDArray, factor: int, *, k: bool = True) -> NDArray:
    """Every `factor`-th node of the last three axes (node positions, not fields).

    Parameters
    ----------
    values : NDArray
        ``(..., ni, nj, nk)``.
    factor : int
        Power-of-two factor of every axis.
    k : bool, optional
        False keeps the k axis.

    Returns
    -------
    NDArray
        ``(..., ceil(ni / f), ceil(nj / f), ceil(nk / f))``: the nodes `decimate`
        centres its values on.
    """
    return values[..., ::factor, ::factor, :: factor if k else 1]


def decimate(values: NDArray, factor: int, *, k: bool = True) -> NDArray[np.float32]:
    """Decimate by a power-of-two `factor`: `halve_centred` repeated.

    Stored node m is source node ``m * factor`` (low-passed by the repeated
    ``[1, 2, 1] / 4`` filter, a triangle of half-width `factor`), so a decimated
    grid keeps the source origin and its nodes lie on source nodes
    (DESIGN.md §33.2; it was a block mean, offset by ``(f - 1) h / 2``).

    Parameters
    ----------
    values : NDArray
        ``(..., ni, nj, nk)`` physical values.
    factor : int
        Power-of-two factor of every axis (1 returns float32 `values`).
    k : bool, optional
        False keeps the k axis (surfaces, given as ``(..., ni, nj, 1)``).

    Returns
    -------
    NDArray[np.float32]
        ``(..., ceil(ni / f), ceil(nj / f), ceil(nk / f))``.
    """
    out = np.asarray(values, dtype=np.float32)
    while factor > 1:
        out = halve_centred(out, (2, 2, 2 if k else 1))
        factor //= 2
    return out


def clipped(chunk: Sequence[int], shape: Sequence[int]) -> tuple[int, ...]:
    """A chunk shape with each edge clipped to the extent (at least 1).

    Parameters
    ----------
    chunk : Sequence[int]
        The rule's chunk shape.
    shape : Sequence[int]
        The dataset's shape.

    Returns
    -------
    tuple[int, ...]
        The clipped chunk shape.
    """
    return tuple(max(1, min(int(c), int(n))) for c, n in zip(chunk, shape, strict=True))


def k_difference(codes: NDArray[np.uint8], k_edge: int) -> NDArray[np.uint8]:
    """The writer-side predictor: wrapping difference along k inside chunks.

    Parameters
    ----------
    codes : NDArray[np.uint8]
        ``(..., nk)`` codes, k last, starting at a chunk boundary.
    k_edge : int
        The chunk edge along k.

    Returns
    -------
    NDArray[np.uint8]
        Stored bytes: the code at each chunk's first k, else
        ``(c[k] - c[k - 1]) mod 256``.
    """
    out = codes.copy()
    out[..., 1:] -= codes[..., :-1]
    out[..., ::k_edge] = codes[..., ::k_edge]
    return out


def k_cumsum(stored: NDArray[np.uint8], k_edge: int) -> NDArray[np.uint8]:
    """Undo `k_difference`: wrapping cumulative sum along k inside chunks.

    Parameters
    ----------
    stored : NDArray[np.uint8]
        ``(..., nk)`` stored bytes, k last, starting at a chunk boundary.
    k_edge : int
        The chunk edge along k.

    Returns
    -------
    NDArray[np.uint8]
        The codes.
    """
    out = np.empty_like(stored)
    for k0 in range(0, stored.shape[-1], k_edge):
        np.cumsum(
            stored[..., k0 : k0 + k_edge],
            axis=-1,
            dtype=np.uint8,
            out=out[..., k0 : k0 + k_edge],
        )
    return out


_STAGE_AXES: Final = {"idiff": (0,), "jdiff": (1,), "kdiff": (2,), "lorenzo2": (0, 1)}
"""Spatial axes (i = 0, j = 1, k = 2) differenced by each `format.CODEC_STAGES` stage."""


def _stage_axes(codec: str, rank: int) -> list[int]:
    """The spatial axes of a codec's stages, in writer order, for a spatial rank."""
    stages = fmt.parse_codec(codec, rank)
    return [a for stage in stages for a in _STAGE_AXES[stage]]


def predict(
    codes: NDArray[np.uint8], chunk: Sequence[int], codec: str
) -> NDArray[np.uint8]:
    """The writer side of a codec's predictor stages (`format.CODEC_STAGES`).

    Parameters
    ----------
    codes : NDArray[np.uint8]
        ``(..., *spatial)`` values whose last ``len(chunk)`` axes are the
        dataset's spatial axes, starting at a chunk boundary on each.
    chunk : Sequence[int]
        The spatial chunk edges, (i, j, k) or (i, j).
    codec : str
        The codec.

    Returns
    -------
    NDArray[np.uint8]
        The bytes zstd compresses (a new array; `codes` itself for no stage).

    Raises
    ------
    format.CodecError
        For an invalid codec.
    """
    rank = len(chunk)
    out = codes
    for axis in _stage_axes(codec, rank):
        src = np.moveaxis(out, axis - rank, 0)
        diffed = src.copy()
        diffed[1:] -= src[:-1]
        diffed[:: chunk[axis]] = src[:: chunk[axis]]
        out = np.moveaxis(diffed, 0, axis - rank)
    return np.ascontiguousarray(out)


def unpredict(
    stored: NDArray[np.uint8], chunk: Sequence[int], codec: str
) -> NDArray[np.uint8]:
    """Undo `predict` (wrapping cumulative sums inside chunks, stages reversed).

    Parameters
    ----------
    stored : NDArray[np.uint8]
        ``(..., *spatial)`` stored bytes starting at a chunk boundary on each
        predicted spatial axis.
    chunk : Sequence[int]
        The spatial chunk edges, (i, j, k) or (i, j).
    codec : str
        The codec.

    Returns
    -------
    NDArray[np.uint8]
        The values before the predictor.
    """
    rank = len(chunk)
    out = stored
    for axis in reversed(_stage_axes(codec, rank)):
        src = np.moveaxis(out, axis - rank, 0)
        summed = np.empty_like(src)
        for n0 in range(0, src.shape[0], chunk[axis]):
            np.cumsum(
                src[n0 : n0 + chunk[axis]],
                axis=0,
                dtype=np.uint8,
                out=summed[n0 : n0 + chunk[axis]],
            )
        out = np.moveaxis(summed, 0, axis - rank)
    return np.ascontiguousarray(out)


def predicted_axes(codec: str, rank: int) -> set[int]:
    """Spatial axes a reader must read from a chunk boundary to undo `codec`."""
    return set(_stage_axes(codec, rank))


@dataclass(frozen=True)
class Layout:
    """The physical layout of one store."""

    preset: str
    """`Preset` value."""
    shape: tuple[int, int, int]
    """Level-0 extents (ni, nj, nk) of the run."""
    time_stride: int
    """SW4 frames per stored frame (the window length; the last window may be
    shorter)."""
    time_aggregate: str
    """How a window's frames make a stored frame: `AGGREGATE_NONE` (stride 1)
    or `AGGREGATE_MAX`."""
    level0_nk: int
    """k extent of ``/vol0``: always nk (kept so readers need not change)."""
    pyramid_max_values: int
    """The top-level rule's bound (`pyramid_factors`)."""
    factors: tuple[tuple[int, int, int], ...]
    """Cumulative factors of each level, level 0 first."""
    volume_finest_level: int = 0
    """Finest pyramid level of the stored volume (`format.ATTR_VOLUME_FINEST_LEVEL`):
    ``/vol{L}`` exists for L >= this; the surface pyramid always starts at 0."""

    @classmethod
    def create(
        cls,
        preset: Preset | str,
        shape: Sequence[int],
        frame_dt_s: float = 1.0,
        *,
        pyramid_max_values: int = fmt.PYRAMID_MAX_VALUES,
        volume_finest_level: int = 0,
        force_levels: bool = False,
    ) -> Layout:
        """Resolve a preset for a grid.

        Parameters
        ----------
        preset : Preset or str
            The preset.
        shape : Sequence[int]
            Level-0 extents (ni, nj, nk).
        frame_dt_s : float, optional
            Time between SW4 frames (s); sets the ``small`` window length
            ``max(1, round(SMALL_WINDOW_S / frame_dt_s))``.
        pyramid_max_values : int, optional
            The top-level rule's bound.
        volume_finest_level : int, optional
            Finest stored volume level; clamped to the coarsest level that
            exists (a single-level grid stores its volume at level 0).
        force_levels : bool, optional
            Add levels (halving only the axes that can) until
            `volume_finest_level` exists, instead of clamping it: a grid below
            the top is never stored finer than the volume above it (DESIGN.md
            §33.3).

        Returns
        -------
        Layout
            The layout.
        """
        preset = Preset(preset)
        ni, nj, nk = (int(n) for n in shape)
        factors = tuple(
            pyramid_factors(
                (ni, nj, nk),
                pyramid_max_values,
                volume_finest_level + 1 if force_levels else 1,
            )
        )
        if volume_finest_level < 0:
            raise ValueError(
                f"volume_finest_level must be >= 0, not {volume_finest_level}."
            )
        stride, aggregate = 1, AGGREGATE_NONE
        if preset is Preset.SMALL:
            if not (math.isfinite(frame_dt_s) and frame_dt_s > 0):
                raise ValueError(f"frame_dt_s must be positive, not {frame_dt_s}.")
            stride = max(1, round(SMALL_WINDOW_S / frame_dt_s))
            aggregate = AGGREGATE_MAX
        return cls(
            preset=preset.value,
            shape=(ni, nj, nk),
            time_stride=stride,
            time_aggregate=aggregate,
            level0_nk=nk,
            pyramid_max_values=int(pyramid_max_values),
            factors=factors,
            volume_finest_level=min(int(volume_finest_level), len(factors) - 1),
        )

    @property
    def levels(self) -> int:
        """Number of pyramid levels."""
        return len(self.factors)

    def volume_shape(self, level: int) -> tuple[int, int, int]:
        """Extents of ``/vol{level}`` without the time axis.

        Parameters
        ----------
        level : int
            Pyramid level.

        Returns
        -------
        tuple[int, int, int]
            (ni_L, nj_L, nk_L), with nk_0 = `level0_nk`.
        """
        ni, nj, nk = level_extent(self.shape, self.factors[level])
        return (ni, nj, self.level0_nk if level == 0 else nk)

    def full_shape(self, level: int) -> tuple[int, int, int]:
        """Full-depth extents of a level (the Vs pyramid's, and level 0 in memory).

        Parameters
        ----------
        level : int
            Pyramid level.

        Returns
        -------
        tuple[int, int, int]
            (ni_L, nj_L, nk_L).
        """
        ni, nj, nk = level_extent(self.shape, self.factors[level])
        return (ni, nj, nk)

    def window_starts(self, nt: int) -> NDArray[np.intp]:
        """First SW4 frame of each stored frame's window.

        Parameters
        ----------
        nt : int
            SW4 frames in the ``.ssi``.

        Returns
        -------
        NDArray[np.intp]
            0, stride, 2 stride, ... (< nt); the last window may be partial.
        """
        return np.arange(0, nt, self.time_stride)

    def stored_frames(self, nt: int) -> NDArray[np.intp]:
        """The SW4 frame whose time each stored frame carries: its window's last.

        Parameters
        ----------
        nt : int
            SW4 frames in the ``.ssi``.

        Returns
        -------
        NDArray[np.intp]
            min((n + 1) stride, nt) - 1 for stored frame n (n for stride 1).
        """
        return np.minimum(self.window_starts(nt) + self.time_stride, nt) - 1

    def to_json(self) -> str:
        """The layout as the JSON of `format.ATTR_LAYOUT`.

        Returns
        -------
        str
            A JSON object, keys sorted, with the codec and chunk rules added.
        """
        record: dict[str, Any] = asdict(self)
        record |= {
            "codec": {
                "name": "zstd",
                "filter_id": fmt.ZSTD_FILTER_ID,
                "level": fmt.ZSTD_LEVEL,
            },
            "volume_chunk": list(fmt.VOLUME_CHUNK),
            "surface_chunk": list(fmt.SURFACE_CHUNK),
        }
        return json.dumps(record, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Layout:
        """Read a layout written by `to_json`.

        Parameters
        ----------
        text : str
            The JSON.

        Returns
        -------
        Layout
            The layout.
        """
        record = json.loads(text)
        return cls(
            preset=str(record["preset"]),
            shape=tuple(int(n) for n in record["shape"]),  # ty: ignore[invalid-argument-type]
            time_stride=int(record["time_stride"]),
            time_aggregate=str(record.get("time_aggregate", AGGREGATE_NONE)),
            level0_nk=int(record["level0_nk"]),
            pyramid_max_values=int(record["pyramid_max_values"]),
            factors=tuple(tuple(int(f) for f in fs) for fs in record["factors"]),  # ty: ignore[invalid-argument-type]
            volume_finest_level=int(record.get("volume_finest_level", 0)),
        )


# ==========================================================================
# HDF5 creation and chunk tables
# ==========================================================================


def coded_kwargs(shape: Sequence[int], chunk_rule: Sequence[int]) -> dict[str, Any]:
    """``create_dataset`` arguments of a coded (u1, zstd) dataset.

    Parameters
    ----------
    shape : Sequence[int]
        The dataset's shape.
    chunk_rule : Sequence[int]
        `format.VOLUME_CHUNK`, `format.SURFACE_CHUNK`, `format.PEAK_CHUNK` or
        `format.SURFACE_PEAK_CHUNK`.

    Returns
    -------
    dict[str, Any]
        shape, dtype, chunks and the zstd filter.
    """
    return {
        "shape": tuple(int(n) for n in shape),
        "dtype": np.uint8,
        "chunks": clipped(chunk_rule, shape),
        **hdf5plugin.Zstd(clevel=fmt.ZSTD_LEVEL),
    }


def static_kwargs(shape: Sequence[int], dtype: np.dtype | str) -> dict[str, Any]:
    """``create_dataset`` arguments of any other dataset (gzip).

    Parameters
    ----------
    shape : Sequence[int]
        The dataset's shape.
    dtype : numpy.dtype or str
        Its dtype.

    Returns
    -------
    dict[str, Any]
        shape, dtype and gzip, or no filter for an empty dataset.
    """
    kwargs: dict[str, Any] = {"shape": tuple(shape), "dtype": np.dtype(dtype)}
    if math.prod(shape) > 0:
        kwargs |= {"compression": "gzip", "compression_opts": fmt.GZIP_LEVEL}
    return kwargs


def coded_attrs(
    vref: float,
    vclip: float,
    codec: str,
    factors: Sequence[int],
    decades: float = fmt.DECADES,
    code_step: int = 1,
) -> dict[str, Any]:
    """The attributes of a coded dataset (`format.CODED_ATTRS`, units, code step).

    Parameters
    ----------
    vref, vclip : float
        Companding parameters (m/s).
    codec : str
        The dataset's codec (`format.parse_codec`); its predictor attribute is
        `format.predictor_of_codec`.
    factors : Sequence[int]
        Cumulative (fi, fj, fk).
    decades : float, optional
        Effective decades below vref (`format.effective_decades`).
    code_step : int, optional
        `format.ATTR_CODE_STEP`.

    Returns
    -------
    dict[str, Any]
        Attribute name to value.
    """
    fmt.parse_codec(codec)
    return {
        fmt.ATTR_UNITS: fmt.UNITS_VELOCITY,
        fmt.ATTR_CODEC: codec,
        fmt.ATTR_COMPANDING: fmt.COMPANDING_LOG,
        fmt.ATTR_VREF: float(vref),
        fmt.ATTR_VCLIP: float(vclip),
        fmt.ATTR_DECADES: float(decades),
        fmt.ATTR_BITS: int(fmt.BITS),
        fmt.ATTR_FORMULA: fmt.COMPANDING_FORMULA,
        fmt.ATTR_PREDICTOR: fmt.predictor_of_codec(codec),
        fmt.ATTR_FACTORS: np.asarray(factors, dtype=np.int64),
        fmt.ATTR_CODE_STEP: int(code_step),
    }


def chunk_table_path(path: str) -> str:
    """The chunk table of a coded dataset.

    Parameters
    ----------
    path : str
        The dataset's absolute path.

    Returns
    -------
    str
        `format.CHUNK_TABLE_PREFIX` + path.
    """
    return fmt.CHUNK_TABLE_PREFIX + path


def chunk_offsets(shape: Sequence[int], chunks: Sequence[int]) -> list[tuple[int, ...]]:
    """List the offsets of every chunk of a dataset, in C order.

    Parameters
    ----------
    shape : Sequence[int]
        The dataset's shape.
    chunks : Sequence[int]
        Its chunk shape.

    Returns
    -------
    list[tuple[int, ...]]
        The first index of each chunk along every axis.
    """
    ranges = [range(0, int(n), int(c)) for n, c in zip(shape, chunks, strict=True)]
    return [tuple(offset) for offset in itertools.product(*ranges)]


def build_chunk_table(dataset: h5py.Dataset, *, time_axis: bool) -> NDArray[np.uint64]:
    """Collect the byte offset and size of every chunk of a coded dataset.

    Parameters
    ----------
    dataset : h5py.Dataset
        A chunked dataset, one frame deep if it has a time axis.
    time_axis : bool
        Whether axis 0 is time; otherwise the table has one frame.

    Returns
    -------
    NDArray[np.uint64]
        ``(frames, chunks per frame, 2)``: file offset and stored size of each
        chunk, frames in order and chunks in C order over the frame's grid.

    Raises
    ------
    ValueError
        If the dataset is not chunked one frame deep, or a chunk is missing.
    """
    chunks = dataset.chunks
    if chunks is None or (time_axis and chunks[0] != 1):
        raise ValueError(f"{dataset.name} is not chunked one frame deep.")
    shape = dataset.shape[1:] if time_axis else dataset.shape
    frame = chunk_offsets(shape, chunks[1:] if time_axis else chunks)
    position = {offset: n for n, offset in enumerate(frame)}
    frames = dataset.shape[0] if time_axis else 1
    table = np.zeros((frames, len(frame), 2), dtype=fmt.CHUNK_TABLE_DTYPE)
    seen = np.zeros(table.shape[:2], dtype=bool)

    def record(info: h5py.h5d.StoreInfo) -> None:
        """Place one chunk's offset and size."""
        offset = tuple(info.chunk_offset)
        t, rest = (offset[0], offset[1:]) if time_axis else (0, offset)
        n = position[rest]
        table[t, n] = (info.byte_offset, info.size)
        seen[t, n] = True

    dataset.id.chunk_iter(record)
    if not seen.all():
        missing = int((~seen).sum())
        raise ValueError(f"{dataset.name} lacks {missing} of its {seen.size} chunks.")
    return table
