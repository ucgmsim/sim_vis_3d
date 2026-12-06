"""The physical layout of one grid of a display store.

Pyramid factors and extents, chunk shapes, the 2x block mean between levels,
the codecs' predictor stages, HDF5 creation arguments and chunk tables. A
`Layout` is written as JSON to the grid's `format.ATTR_LAYOUT`, so readers
never infer it from the data. The ``small`` preset stores one frame per
`SMALL_WINDOW_S`: the per-node maximum over that window (`window_max`).
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Final

import h5py
import hdf5plugin
import numpy as np
from numpy.typing import NDArray

from sim_vis_3d.store import format as fmt

SMALL_WINDOW_S: Final = 0.5
"""Length of the ``small`` preset's time window (s)."""

AGGREGATE_NONE: Final = "none"
"""`Layout.time_aggregate` of the ``default`` preset: every SW4 frame as is."""
AGGREGATE_MAX: Final = "max"
"""`Layout.time_aggregate` of the ``small`` preset: per-node window maximum."""


class Preset(StrEnum):
    """What a store keeps."""

    DEFAULT = "default"
    """Every frame, every level at full depth."""
    SMALL = "small"
    """One frame per 0.5 s: the per-node maximum of mag over the window."""


def window_max(
    mag: NDArray[np.float32], starts: Sequence[int] | NDArray[np.intp]
) -> NDArray[np.float32]:
    """Take the per-node maximum over time windows starting at `starts` (axis 0).

    Window w is ``[starts[w], starts[w + 1])``; the last ends at ``len(mag)``.
    """
    if len(starts) == mag.shape[0]:
        return mag
    return np.maximum.reduceat(mag, np.asarray(starts, dtype=np.intp), axis=0)


def pyramid_factors(
    shape: Sequence[int],
    max_values: int = fmt.PYRAMID_MAX_VALUES,
    min_levels: int = 1,
    min_extent: int = fmt.PYRAMID_MIN_EXTENT,
) -> list[tuple[int, int, int]]:
    """Compute the cumulative per-axis factors of every pyramid level.

    Parameters
    ----------
    shape : Sequence[int]
        Level-0 extents (ni, nj, nk).
    max_values : int, optional
        The coarsest level is the first with at most this many nodes.
    min_levels : int, optional
        At least this many levels, while some axis can still halve.
    min_extent : int, optional
        An axis halves (``n -> ceil(n / 2)``) only while it keeps this many nodes.

    Returns
    -------
    list[tuple[int, int, int]]
        Factors (fi, fj, fk) of levels 0..Lmax; level 0 is (1, 1, 1).
    """
    factors = [(1, 1, 1)]
    extent = [int(n) for n in shape]
    while math.prod(extent) > max_values or len(factors) < min_levels:
        step = [2 if -(-n // 2) >= min_extent else 1 for n in extent]
        if step == [1, 1, 1]:
            break
        extent = [-(-n // s) for n, s in zip(extent, step, strict=True)]
        f = factors[-1]
        factors.append((f[0] * step[0], f[1] * step[1], f[2] * step[2]))
    return factors


def level_extent(shape: Sequence[int], factors: Sequence[int]) -> tuple[int, ...]:
    """Compute the extents ``ceil(n / f)`` of a level."""
    return tuple(-(-int(n) // int(f)) for n, f in zip(shape, factors, strict=True))


def halve(values: NDArray, step: Sequence[int]) -> NDArray[np.float32]:
    """Block-mean 2 nodes along each of the last three axes whose `step` is 2.

    An odd extent repeats its last node. Axes go i, j, k, each as
    ``(a + b) * 0.5`` in float32.
    """
    out = np.asarray(values, dtype=np.float32)
    for offset, s in enumerate(step):
        if s == 1:
            continue
        axis = out.ndim - 3 + offset
        v = np.moveaxis(out, axis, 0)
        odd = v[1::2]
        if v.shape[0] % 2:
            odd = np.concatenate([odd, v[-1:]])
        out = np.moveaxis((v[0::2] + odd) * np.float32(0.5), 0, axis)
    return out


def halve_centred(values: NDArray, step: Sequence[int]) -> NDArray[np.float32]:
    """Keep every second node of each axis with step 2, low-passed on the kept node.

    Output node m is ``x[2m-1]/4 + x[2m]/2 + x[2m+1]/4`` (indices clamped), so
    it sits on source node 2m, unlike `halve`'s mean between two nodes.
    """
    out = np.asarray(values, dtype=np.float32)
    for offset, s in enumerate(step):
        if s == 1:
            continue
        axis = out.ndim - 3 + offset
        v = np.moveaxis(out, axis, 0)
        middle = v[0::2]
        upper = v[1::2]
        if v.shape[0] % 2:
            upper = np.concatenate([upper, v[-1:]])
        lower = np.concatenate([v[:1], v[1::2][: middle.shape[0] - 1]])
        out = (lower + upper) * np.float32(0.25) + middle * np.float32(0.5)
        out = np.moveaxis(out, 0, axis)
    return out


def source_factor(h_m: float, finest_spacing_m: float) -> int:
    """Find the smallest power of two f with ``h_m * f >= finest_spacing_m``."""
    factor = 1
    while h_m * factor < finest_spacing_m * (1 - 1e-9):
        factor *= 2
    return factor


def subsample(values: NDArray, factor: int, *, k: bool = True) -> NDArray:
    """Take every `factor`-th node of the last three axes (the nodes `decimate` keeps).

    Parameters
    ----------
    values : NDArray
        ``(..., ni, nj, nk)`` node positions, not fields.
    factor : int
        Power-of-two factor of every axis.
    k : bool, optional
        False keeps the k axis.

    Returns
    -------
    NDArray
        ``(..., ceil(ni / f), ceil(nj / f), ceil(nk / f))``.
    """
    return values[..., ::factor, ::factor, :: factor if k else 1]


def decimate(values: NDArray, factor: int, *, k: bool = True) -> NDArray[np.float32]:
    """Decimate by a power-of-two `factor`: `halve_centred` repeated.

    Stored node m is source node ``m * factor``, low-passed by the repeated
    ``[1, 2, 1] / 4`` filter, so a decimated grid keeps the source origin
    (a block mean would offset it by ``(f - 1) h / 2``). ``k=False`` keeps the
    k axis (surfaces, given as ``(..., ni, nj, 1)``).
    """
    out = np.asarray(values, dtype=np.float32)
    while factor > 1:
        out = halve_centred(out, (2, 2, 2 if k else 1))
        factor //= 2
    return out


def clipped(chunk: Sequence[int], shape: Sequence[int]) -> tuple[int, ...]:
    """Clip each chunk edge to the dataset's extent (at least 1)."""
    return tuple(max(1, min(int(c), int(n))) for c, n in zip(chunk, shape, strict=True))


_STAGE_AXES: Final = {"idiff": (0,), "jdiff": (1,), "kdiff": (2,), "lorenzo2": (0, 1)}
"""Spatial axes (i = 0, j = 1, k = 2) differenced by each `format.CODEC_STAGES` stage."""


def _stage_axes(codec: str, rank: int) -> list[int]:
    """The spatial axes of a codec's stages, in writer order."""
    return [a for stage in fmt.parse_codec(codec, rank) for a in _STAGE_AXES[stage]]


def predict(
    codes: NDArray[np.uint8], chunk: Sequence[int], codec: str
) -> NDArray[np.uint8]:
    """Apply the writer side of a codec's predictor stages (`format.CODEC_STAGES`).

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
        The bytes zstd compresses (`codes` itself for no stage).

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
    """Undo `predict`: wrapping cumulative sums inside chunks, stages reversed."""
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
    """List the spatial axes a reader must read from a chunk boundary to undo `codec`."""
    return set(_stage_axes(codec, rank))


@dataclass(frozen=True)
class Layout:
    """The physical layout of one grid."""

    preset: str
    shape: tuple[int, int, int]
    """Level-0 extents (ni, nj, nk)."""
    time_stride: int
    """SW4 frames per stored frame (the last window may be shorter)."""
    time_aggregate: str
    """`AGGREGATE_NONE` (stride 1) or `AGGREGATE_MAX`."""
    level0_nk: int
    """k extent of level 0: the slab's layers with a slab, else nk."""
    pyramid_max_values: int
    factors: tuple[tuple[int, int, int], ...]
    """Cumulative factors of each level, level 0 first."""
    volume_finest_level: int = 0
    """Finest stored volume level (`format.ATTR_VOLUME_FINEST_LEVEL`)."""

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
            Bound of `pyramid_factors`.
        volume_finest_level : int, optional
            Clamped to the coarsest level that exists.
        force_levels : bool, optional
            Add levels (halving only the axes that can) until
            `volume_finest_level` exists instead of clamping it.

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

    def step(self, level: int) -> tuple[int, int, int]:
        """Get the per-axis halving step (1 or 2) from level - 1 to `level` > 0."""
        f, p = self.factors[level], self.factors[level - 1]
        return (f[0] // p[0], f[1] // p[1], f[2] // p[2])

    def pyramid(self, values: NDArray, *, k: bool = True) -> Iterator[NDArray]:
        """Yield level-0 ``(..., ni, nj, nk)`` `values`, then each level's `halve`.

        ``k=False`` keeps the k axis (surfaces, given as ``(..., ni, nj, 1)``).
        """
        for level in range(self.levels):
            if level:
                si, sj, sk = self.step(level)
                values = halve(values, (si, sj, sk if k else 1))
            yield values

    def volume_shape(self, level: int) -> tuple[int, int, int]:
        """Get the (ni_L, nj_L, nk_L) of a volume level, with nk_0 = `level0_nk`."""
        ni, nj, nk = level_extent(self.shape, self.factors[level])
        return (ni, nj, self.level0_nk if level == 0 else nk)

    def window_starts(self, nt: int) -> NDArray[np.intp]:
        """Get the first SW4 frame of each stored frame's window (of `nt` frames)."""
        return np.arange(0, nt, self.time_stride)

    def stored_frames(self, nt: int) -> NDArray[np.intp]:
        """Get the SW4 frame whose time each stored frame carries: its window's last."""
        return np.minimum(self.window_starts(nt) + self.time_stride, nt) - 1

    def to_json(self) -> str:
        """Write the `format.ATTR_LAYOUT` JSON: the fields plus codec and chunk rules."""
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
        """Read a layout written by `to_json`."""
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
    """Build the ``create_dataset`` arguments of a coded (u1, zstd) dataset."""
    return {
        "shape": tuple(int(n) for n in shape),
        "dtype": np.uint8,
        "chunks": clipped(chunk_rule, shape),
        **hdf5plugin.Zstd(clevel=fmt.ZSTD_LEVEL),
    }


def static_kwargs(shape: Sequence[int], dtype: np.dtype | str) -> dict[str, Any]:
    """Build the ``create_dataset`` arguments of any other dataset (gzip unless empty)."""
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
    """Build the attributes of a coded dataset (`format.CODED_ATTRS`, units).

    Parameters
    ----------
    vref, vclip : float
        Companding parameters (m/s).
    codec : str
        The dataset's codec (validated).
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
        fmt.ATTR_FACTORS: np.asarray(factors, dtype=np.int64),
        fmt.ATTR_CODE_STEP: int(code_step),
    }


def chunk_table_path(path: str) -> str:
    """Get the chunk table path of a coded dataset's absolute `path`."""
    return fmt.CHUNK_TABLE_PREFIX + path


def chunk_offsets(shape: Sequence[int], chunks: Sequence[int]) -> list[tuple[int, ...]]:
    """List the first index of every chunk of a dataset, in C order."""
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
    lead = 1 if time_axis else 0
    edges = np.asarray(chunks[lead:], dtype=np.int64)
    grid = level_extent(dataset.shape[lead:], chunks[lead:])
    frames = dataset.shape[0] if time_axis else 1
    offsets: list[tuple[int, ...]] = []
    entries: list[tuple[int, int]] = []

    def record(info: h5py.h5d.StoreInfo) -> None:
        offsets.append(info.chunk_offset)
        entries.append((info.byte_offset, info.size))

    dataset.id.chunk_iter(record)
    table = np.zeros((frames, math.prod(grid), 2), dtype=fmt.CHUNK_TABLE_DTYPE)
    seen = np.zeros(table.shape[:2], dtype=bool)
    if offsets:
        where = np.asarray(offsets, dtype=np.int64).reshape(len(offsets), -1)
        t = where[:, 0] if time_axis else 0
        n = np.ravel_multi_index(tuple((where[:, lead:] // edges).T), grid)
        table[t, n] = entries
        seen[t, n] = True
    if not seen.all():
        missing = int((~seen).sum())
        raise ValueError(f"{dataset.name} lacks {missing} of its {seen.size} chunks.")
    return table
