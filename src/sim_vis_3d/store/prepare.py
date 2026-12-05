"""``prepare``: convert SW4 output into one scene store (DESIGN.md §8, §23, §26, §27, §32).

`prepare` reads an SW4 input file, its ``.ssi`` velocity wavefield, the
material volimages and optionally a rupture_generator fields file, and writes
one ``*.svs.h5`` (`sim_vis_3d.store.format`) in the layout of
`sim_vis_3d.store.layout` for the chosen preset.

**A range estimate and one streaming pass, bounded memory (DESIGN.md §34).**
The ``.ssi`` is read in blocks of SW4's time chunk (``bufferInterval``
frames) times a slab of i rows (a multiple of the level-0 chunk edge and of
the coarsest level's i factor, at least SW4's chunk width), all j and k.
Blocks go to a pool of worker processes (`PrepareOptions.workers`), each of
which reads its block itself; at most ``workers + 1`` blocks are in flight,
so memory depends on the grid's cross-section, never on the number of frames.

1. The range pass reads every `PrepareOptions.range_block_stride`-th time
   block (every block with `PrepareOptions.exact_range`) and takes the
   companding's vref (`format.VREF_PERCENTILE` of the per-node peaks of the
   level-0 magnitude ``mag = sqrt(vx² + vy² + vz²)``) and vclip
   (`format.VCLIP_FACTOR` x their maximum) from it. Values above vclip
   become code 255; the report counts them (`PrepareReport.range`).
2. The main pass computes, for every stored frame, the magnitude, its
   pyramid (`layout.halve`) and the free surface's, companded
   (`format.compand`), quantised to `PrepareOptions.code_step` and passed
   through the dataset's codec predictor (`layout.predict`) in the worker
   (in the main process for levels whose slab rows are not whole chunks);
   the main process writes level 0 slab by slab and assembles the coarser
   levels and the surfaces of each time block before writing them. The same
   blocks give the exact per-node peaks, frame maxima, the velocity check V1
   and the spectral f_max samples, hence the statistics and ``/display``.

**All grids (DESIGN.md §32).** An ``.ssi`` written with ``grids=all`` (and
more than one grid) becomes a format-3 multi-grid store: every grid is
planned, read and coded as above with its own decimation, pyramid, slabs and
``volume_finest_level`` (`grid_volume_finest_level`), blocks of every grid
interleaved per time block, so no grid's record is ever whole in memory. The
lower grid's copy of each interface layer is dropped (`format.INTERFACE_LAYER_UPPER`).
One companding (vref, vclip, floor) is shared by every grid, from the peaks
of all grids and the largest ZFP tolerance among them. ``mode=mag`` files
(|u| only) skip V1. `PrepareOptions.grids` ``top`` converts only the top
grid, in the single-grid (format 2) layout.

**Failure.** The store is written to a temporary file beside the output,
verified (codes of the strongest stored frame recomputed from the ``.ssi``
and compared exactly, chunk tables against HDF5, `validate_store`), fsynced
and renamed into place; any error, including SIGTERM, removes it.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import dataclasses
import datetime
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import signal
import threading
import time
from collections import defaultdict
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Self

import h5py
import numpy as np
import psutil
from numpy.typing import NDArray

from sim_vis_3d import colour
from sim_vis_3d.geometry import NodeGrid
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store.api import Quantity
from sim_vis_3d.store.schema import validate_store
from sim_vis_3d.sw4.case import Sw4Case, read_case
from sim_vis_3d.sw4.ssi import HEADER_DATASETS, SsiFile, SsiGrid
from sim_vis_3d.sw4.volimage import read_volimage

V1_PEAK_FRACTION: Final = 0.3
"""V1 uses surface nodes whose peak exceeds this fraction of the global peak."""

V1_VELOCITY_MAX_R_END: Final = 0.1
"""V1: velocity needs median |u(t_end)| / max|u| below this ..."""

V1_VELOCITY_MIN_R_INT: Final = 0.2
"""... and median |∫u(t_end)| / max|∫u| above this."""

V1_DISPLACEMENT_MIN_R_END: Final = 0.3
"""V1: displacement if median |u(t_end)| / max|u| exceeds this."""

F_MAX_SAMPLE_NODES: Final = 1000
"""Most nodes whose spectra give the spectral f_max."""

F_MAX_ENERGY: Final = 0.99
"""Fraction of spectral energy below the spectral f_max."""

F_MAX_WARN: Final = 0.2
"""Warn above this f_max x frame interval (fewer than 5 frames a period)."""

MIN_VALUE: Final = 1e-30
"""Floor of vref and of a vmax of an all-zero field."""

WORKER_OVERHEAD_BYTES: Final = 250 * 2**20
"""Memory of an idle worker process (interpreter, numpy, h5py)."""

BLOCK_MEMORY_FACTOR: Final = 6
"""Peak worker memory per block, in units of one component's float32 block."""

RANGE_MIN_SAMPLES: Final = 4
"""The range estimate samples time blocks only when it gets at least this many
(`PrepareOptions.range_block_stride`); shorter runs read every block."""

AZIMUTH_TOLERANCE_DEG: Final = 1e-4
"""Largest difference between the ``.ssi`` header's azimuth (stored as
float32 by SW4) and the input file's; the store records the input's."""

MATERIAL_MODES: Final = {"vs": "s", "vp": "p", "rho": "rho"}
"""SW4 volimage mode of each material property."""


class PrepareError(ValueError):
    """The inputs cannot be converted (bad input or data; CLI exit code 2)."""


class QuantityCheckError(PrepareError):
    """Check V1 contradicts the quantity the ``.ssi`` is declared to hold."""


class PrepareInterruptedError(Exception):
    """``prepare`` received SIGTERM or SIGINT; nothing was written."""


@dataclass(frozen=True)
class PrepareOptions:
    """How `prepare` runs."""

    preset: str = lay.Preset.DEFAULT.value
    """`layout.Preset` value."""
    floor_decades: float | None = None
    """Force the companding's decades below vref (e.g. 4); None uses the
    noise-aware floor max(vref 10^-4, the ``.ssi``'s ZFP tolerance)
    (`format.effective_decades`, DESIGN.md §30.3)."""
    pyramid_max_values: int = fmt.PYRAMID_MAX_VALUES
    """The coarsest pyramid level is the first with at most this many nodes."""
    finest_spacing_m: float = 200.0
    """Finest stored spacing (m): a finer input is block-meaned by a power of
    two to reach it (DESIGN.md §29); 0 keeps the input's spacing."""
    volume_finest_level: int = 1
    """Finest pyramid level of the stored volume, peak and Vs (DESIGN.md §31);
    the surface pyramid always starts at level 0. Clamped to the coarsest level
    (with a warning) when the grid has no level this fine; 0 stores everything."""
    ssi_quantity: Quantity | None = None
    """What the ``.ssi`` holds; None infers it from the source (DESIGN.md §5.1)."""
    workers: int = 8
    """Worker processes; 0 or 1 runs everything in this process."""
    memory_gb: float = 8.0
    """Memory cap for all processes (GB); fewer workers are used if needed."""
    force: bool = False
    """Continue despite a V1 contradiction or a truncated input (with a warning)."""
    overwrite: bool = False
    """Replace an existing output."""
    quantity_check_tail_s: float = 10.0
    """V1 needs this much record after the source ends (s), else it is skipped."""
    frames_per_block: int | None = None
    """Frames per block; by default the ``.ssi``'s time chunk (10 if contiguous)."""
    slab_depth_m: float = 3000.0
    """Shallow slab kept at level 0 (DESIGN.md §32.3): when volume_finest_level
    N > 0, the volume, peak and Vs codes are also stored at level 0 for each
    grid's layers no deeper than this (m below the free surface: SW4 z, mean z
    for curvilinear grids); 0 turns the slab off (the §31 layout)."""
    grids: str = "all"
    """``all``: every grid of an all-grid ``.ssi`` (a multi-grid store when it has
    more than one); ``top``: the top grid only (the single-grid layout)."""
    code_step: int = 3
    """`format.ATTR_CODE_STEP` of the volume and surface time series: 3 by
    default (at most 1 code of error, code 0 exact; DESIGN.md §36), 1 (lossless
    codes) or 5 (DESIGN.md §34). Peaks and Vs codes stay at 1."""
    volume_codec: str | None = None
    """Codec of every dataset with a k axis (volume time series, peaks, Vs
    codes); None uses `format.default_codec` (3, code_step) for the volume and
    (3, 1) for the others."""
    surface_codec: str | None = None
    """Codec of every dataset without a k axis (surface time series, surface
    peak, surface Vs); None uses `format.default_codec` (2)."""
    exact_range: bool = False
    """Read every frame before the main pass for the exact vref and vclip (the
    pre-pass of earlier versions); by default they are estimated from every
    `range_block_stride`-th time block (DESIGN.md §34)."""
    range_block_stride: int = 8
    """Time-block stride of the range estimate (1 is the exact pre-pass); a run
    of fewer than `RANGE_MIN_SAMPLES` x this many time blocks reads every block."""


@dataclass(frozen=True)
class PrepareReport:
    """What `prepare` did."""

    output: Path
    """The store written."""
    seconds: float
    """Wall time (s)."""
    bytes_written: int
    """Size of the store (bytes)."""
    compression_ratio: float
    """Raw float32 bytes of the three ``.ssi`` components over the coded bytes."""
    f_max_hz: float
    """Estimated maximum frequency (Hz)."""
    quantity_check: Mapping[str, float]
    """V1's numbers (empty if skipped)."""
    m0_generator_nm: float | None
    """Seismic moment with the generator's rigidity, or None without a rupture."""
    m0_sw4_nm: float | None
    """Seismic moment with SW4's rigidity, or None without one."""
    warnings: tuple[str, ...]
    """Everything that went wrong but did not stop the run."""
    preset: str = ""
    """The preset written."""
    levels: int = 1
    """Pyramid levels written."""
    volume_finest_level: int = 0
    """Finest volume level written (DESIGN.md §31)."""
    vref: float = math.nan
    """Companding vref (m/s)."""
    vclip: float = math.nan
    """Companding vclip (m/s)."""
    decades: float = math.nan
    """Companding decades below vref (effective or forced)."""
    floor: float = math.nan
    """Companding floor vref 10^-decades (m/s)."""
    input_tolerance: float = 0.0
    """The ``.ssi``'s ZFP fixed-accuracy tolerance (m/s; 0 if none)."""
    raw_input_bytes: int = 0
    """Bytes of the ``.ssi`` wavefield as float32 (three components, all frames)."""
    bytes_by_group: Mapping[str, int] = field(default_factory=dict)
    """Stored bytes of the datasets under each top-level group."""
    stage_seconds: Mapping[str, float] = field(default_factory=dict)
    """Wall time of each stage of the main process (s)."""
    cpu_seconds: Mapping[str, float] = field(default_factory=dict)
    """CPU time: summed over worker blocks by pass, and of the main process (s)."""
    workers: int = 1
    """Worker processes used."""
    rows_per_block: int = 0
    """i rows of a block."""
    peak_rss_bytes: int = 0
    """Largest sampled sum of resident memory of this process and its children."""
    mb_raw_per_cpu_s: float = 0.0
    """`raw_input_bytes` in MB over all CPU seconds (both passes, main included)."""
    code_step: int = 1
    """`format.ATTR_CODE_STEP` of the time series."""
    codecs: Mapping[str, str] = field(default_factory=dict)
    """Codec by dataset kind (volume, surface, peak, surface_peak, vs, surface_vs)."""
    range: Mapping[str, float | int | str] = field(default_factory=dict)
    """How vref and vclip were chosen (``method`` ``sampled`` or ``exact``, the
    time-block stride) and, from the main pass's exact per-node peaks, the exact
    ``vref_exact`` and ``vclip_exact`` and the ``clipped`` count of level-0
    volume values above vclip (stored as code 255)."""


# ==========================================================================
# Blocks
# ==========================================================================


@dataclass(frozen=True)
class _Task:
    """One block for a worker."""

    ssi: Path
    """The ``.ssi`` file."""
    frames: tuple[int, int]
    """SW4 frames [start, stop)."""
    rows: tuple[int, int]
    """i rows [start, stop)."""
    layout: lay.Layout
    """The layout."""
    encode: bool
    """False for the pre-pass, True for the main pass."""
    vref: float = 1.0
    """Companding vref (main pass)."""
    vclip: float = 1.0
    """Companding vclip (main pass)."""
    decades: float = fmt.DECADES
    """Companding decades (main pass)."""
    sample_local: NDArray[np.intp] | None = None
    """Flat node indices inside the slab of the f_max samples (pre-pass)."""
    factor: int = 1
    """Decimation factor from the ``.ssi``'s nodes to level 0."""
    grid: int = 0
    """Position of the grid in `SsiFile.grids`."""
    k_drop: int = 0
    """Stored layers dropped at the top after decimation (1 drops the interface
    layer of a lower grid; every source layer is read, DESIGN.md §33.2)."""
    grid_rows: int = 0
    """i extent of the source grid (the decimation halo stops there)."""
    surface: bool = True
    """Whether the block carries the free surface (the top grid)."""
    level0_nk: int = 0
    """Level-0 slab layers to store when level 0 is below volume_finest_level
    (`format.ATTR_LEVEL0_NK`; 0 for none)."""
    code_step: int = 1
    """`format.ATTR_CODE_STEP` of the time series (main pass)."""
    volume_codec: str = fmt.CODEC_IDIFF_JDIFF_ZSTD
    """Codec of the volume time series (main pass)."""
    surface_codec: str = fmt.CODEC_LORENZO2_ZSTD
    """Codec of the surface time series (main pass)."""
    predict_volume: tuple[bool, ...] = ()
    """Per level, whether the worker applies the volume predictor (its rows
    are whole chunks); otherwise the main process does after assembly."""
    predict_surface: tuple[bool, ...] = ()
    """The same for the surface levels."""


@dataclass
class _PeakResult:
    """What the range pass returns for one block."""

    task: _Task
    peak: NDArray[np.float32]
    cpu: float


@dataclass
class _CodeResult:
    """What the main pass returns for one block."""

    task: _Task
    first: int
    volume: list[NDArray[np.uint8] | None]
    surface: list[NDArray[np.uint8]]
    cpu: float
    peak: NDArray[np.float32] | None = None
    """Per-node maximum of the level-0 volume over the block's stored frames."""
    surface_peak: NDArray[np.float32] | None = None
    """The same of the level-0 surface (the top grid)."""
    frame_max: NDArray[np.float32] | None = None
    """Maximum of the level-0 volume per stored frame of the block."""
    surface_vectors: NDArray[np.float32] | None = None
    """``(nf, 3, rows, nj)`` source surface components for V1 (top grid, 3 components)."""
    samples: NDArray[np.float32] | None = None
    """f_max samples ``(nf, n, ncomp)`` (top grid)."""
    clipped: int = 0
    """Level-0 volume values above vclip."""


def _read_block(task: _Task) -> tuple[list[NDArray[np.float32]], int]:
    """The three components (or the one magnitude) of a block and its halo.

    Returns ``(nf, rows', nj, nk)`` arrays over every source layer, with up to
    `task.factor` extra rows on each side (the decimation filter's support,
    DESIGN.md §33.2), and the number of extra rows before the block's first row.
    """
    (t0, t1), (i0, i1) = task.frames, task.rows
    start, stop = block_halo(task.rows, task.factor, task.grid_rows or i1)
    with SsiFile(task.ssi, chunk_cache_mb=0) as ssi:
        comps = ssi.read_data(slice(t0, t1), slice(start, stop), grid=task.grid)
    return comps, i0 - start


def _magnitude(comps: list[NDArray[np.float32]]) -> NDArray[np.float32]:
    """``sqrt(x² + y² + z²)`` in float32, consuming the components (or |u| itself)."""
    if len(comps) == 1:
        return comps[0]
    x, y, z = comps
    out = np.square(x, out=x)
    out += np.square(y, out=y)
    out += np.square(z, out=z)
    return np.sqrt(out, out=out)


def decimated(
    mag: NDArray[np.float32],
    factor: int,
    k_drop: int = 0,
    rows: tuple[int, int] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Level-0 volume and free surface of source magnitudes (DESIGN.md §29, §33.2).

    Parameters
    ----------
    mag : NDArray[np.float32]
        ``(nf, rows, nj, nk)`` magnitudes on the ``.ssi``'s nodes, every layer.
    factor : int
        Decimation factor (1 for none).
    k_drop : int, optional
        Stored layers dropped at the top after decimation (a lower grid's
        interface layer).
    rows : tuple of int, optional
        ``(lead, n)``: `mag` has `lead` halo rows before the block's first row
        (0 or `factor`) and the block has `n` rows; the halo is used by the
        filter and cut from the result.

    Returns
    -------
    tuple[NDArray[np.float32], NDArray[np.float32]]
        The volume decimated in i, j and k (`layout.decimate`), and the source
        surface ``(nf, rows_0, nj_0, 1)`` decimated in i and j only.
    """
    keep = slice(None)
    if rows is not None:
        lead, n = rows
        keep = slice(lead // factor, lead // factor + -(-n // factor))
    surface = lay.decimate(mag[..., 0:1], factor, k=False)[..., keep, :, :]
    return lay.decimate(mag, factor)[..., keep, :, k_drop:], surface


def _range_block(task: _Task) -> _PeakResult:
    """Range-pass worker: per-node peaks of the level-0 volume over the block."""
    cpu = time.process_time()
    comps, lead = _read_block(task)
    rows = task.rows[1] - task.rows[0]
    mag, _ = decimated(_magnitude(comps), task.factor, task.k_drop, (lead, rows))
    return _PeakResult(task, mag.max(axis=0), time.process_time() - cpu)


def _compand_frames(
    values: NDArray, vref: float, vclip: float, decades: float = fmt.DECADES
) -> NDArray[np.uint8]:
    """`format.compand` one index of axis 0 at a time, to bound the float64 temporaries."""
    out = np.empty(values.shape, dtype=np.uint8)
    for n in range(values.shape[0]):
        out[n] = fmt.compand(values[n], vref, vclip, decades)
    return out


def encode_levels(
    mag: NDArray[np.float32],
    layout: lay.Layout,
    vref: float,
    vclip: float,
    surface: NDArray[np.float32] | None = None,
    decades: float = fmt.DECADES,
    with_surface: bool = True,
    level0_nk: int = 0,
) -> tuple[list[NDArray[np.uint8] | None], list[NDArray[np.uint8]]]:
    """Stored bytes of every volume and surface level of whole frames.

    Parameters
    ----------
    mag : NDArray[np.float32]
        ``(nf, rows, nj, nk)`` magnitudes at full depth; ``rows`` is all of
        ni or a multiple of the coarsest level's i factor.
    layout : lay.Layout
        The layout.
    vref, vclip : float
        Companding parameters.
    surface : NDArray[np.float32] or None, optional
        ``(nf, rows, nj, 1)`` level-0 free surface; by default ``mag[..., 0:1]``.
    decades : float, optional
        Companding decades below vref.
    with_surface : bool, optional
        False skips the surface (a grid below the top one): its list is empty.
    level0_nk : int, optional
        With volume_finest_level > 0, the slab layers of level 0 to store
        anyway (``[..., :level0_nk]``); 0 stores no level 0.

    Returns
    -------
    tuple[list[NDArray[np.uint8] | None], list[NDArray[np.uint8]]]
        Per level, the volume codes ``(nf, rows_L, nj_L, nkv_L)`` (None below
        the layout's ``volume_finest_level``, which is not stored), and the
        surface codes ``(nf, rows_L, nj_L)``; `stored_bytes` turns them into
        what is written.
    """
    volumes: list[NDArray[np.uint8] | None] = []
    surfaces: list[NDArray[np.uint8]] = []
    level_values = mag
    surface_values = mag[..., 0:1] if surface is None else surface
    previous = (1, 1, 1)
    for level, factors in enumerate(layout.factors):
        step = tuple(f // p for f, p in zip(factors, previous, strict=True))
        if level:
            level_values = lay.halve(level_values, step)
            if with_surface:
                surface_values = lay.halve(surface_values, (step[0], step[1], 1))
        previous = factors
        values = level_values
        stored = level >= layout.volume_finest_level
        if not stored and level == 0 and level0_nk > 0:
            values, stored = level_values[..., :level0_nk], True
        volumes.append(
            _compand_frames(values, vref, vclip, decades) if stored else None
        )
        if with_surface:
            surfaces.append(
                _compand_frames(surface_values[..., 0], vref, vclip, decades)
            )
    return volumes, surfaces


def stored_magnitude(
    comps: list[NDArray[np.float32]],
    layout: lay.Layout,
    factor: int,
    k_drop: int = 0,
    rows: tuple[int, int] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Level-0 volume and surface of the stored frames of whole windows.

    Parameters
    ----------
    comps : list[NDArray[np.float32]]
        The three components (or the one magnitude) ``(nf, rows, nj, nk)`` of
        SW4 frames starting at a window start (consumed); the last window may
        be partial.
    layout : lay.Layout
        The layout (its ``time_stride`` is the window length).
    factor : int
        Decimation factor from the ``.ssi``'s nodes to level 0.
    k_drop : int, optional
        As `decimated`.
    rows : tuple of int, optional
        As `decimated`.

    Returns
    -------
    tuple[NDArray[np.float32], NDArray[np.float32]]
        As `decimated`, one frame per window: the per-node maximum of the
        source magnitude over the window (time_aggregate ``max``), then the
        decimation.
    """
    mag = _magnitude(comps)
    mag = lay.window_max(mag, range(0, mag.shape[0], layout.time_stride))
    return decimated(mag, factor, k_drop, rows)


def stored_bytes(
    codes: NDArray[np.uint8],
    chunk: Sequence[int],
    codec: str,
    code_step: int = 1,
    predict: bool = True,
) -> NDArray[np.uint8]:
    """What a coded dataset stores for `codes`: bin indices, then the predictor.

    Parameters
    ----------
    codes : NDArray[np.uint8]
        Codes whose trailing ``len(chunk)`` axes are the dataset's spatial
        axes, starting at a chunk boundary on each predicted axis.
    chunk : Sequence[int]
        The spatial chunk edges, (i, j, k) or (i, j) (clipping to the extent
        changes nothing: a predictor restarts only at multiples of the edge).
    codec : str
        The dataset's codec.
    code_step : int, optional
        `format.ATTR_CODE_STEP`.
    predict : bool, optional
        False returns the bin indices only (the predictor is applied later,
        once the chunks are whole).

    Returns
    -------
    NDArray[np.uint8]
        The stored bytes.
    """
    values = fmt.quantise_codes(codes, code_step)
    return lay.predict(values, chunk, codec) if predict else values


def _encode_block(task: _Task) -> _CodeResult:
    """Main-pass worker: the stored bytes of every level of the block's windows,
    and the block's peaks, frame maxima, V1 vectors, f_max samples and clip count."""
    cpu = time.process_time()
    t0 = task.frames[0]
    comps, lead = _read_block(task)
    nf = comps[0].shape[0]
    rows = task.rows[1] - task.rows[0]
    core = [c[:, lead : lead + rows] for c in comps]
    vectors = (
        np.stack([c[..., 0] for c in core], axis=1)
        if task.surface and len(core) == 3
        else None
    )
    samples = None
    if task.sample_local is not None:
        samples = np.stack(
            [c.reshape(nf, -1)[:, task.sample_local] for c in core], axis=-1
        )
    del core
    mag, top = stored_magnitude(
        comps, task.layout, task.factor, task.k_drop, (lead, rows)
    )
    del comps
    peak = mag.max(axis=0)
    frame_max = mag.reshape(mag.shape[0], -1).max(axis=1)
    clipped = int(np.count_nonzero(mag > task.vclip))
    surface_peak = top[..., 0].max(axis=0) if task.surface else None
    volume, surface = encode_levels(
        mag,
        task.layout,
        task.vref,
        task.vclip,
        top,
        task.decades,
        task.surface,
        task.level0_nk,
    )
    del mag, top
    volume = [
        None
        if codes is None
        else stored_bytes(
            codes,
            fmt.VOLUME_CHUNK[1:],
            task.volume_codec,
            task.code_step,
            task.predict_volume[level],
        )
        for level, codes in enumerate(volume)
    ]
    surface = [
        stored_bytes(
            codes,
            fmt.SURFACE_CHUNK[1:],
            task.surface_codec,
            task.code_step,
            task.predict_surface[level],
        )
        for level, codes in enumerate(surface)
    ]
    first = t0 // task.layout.time_stride
    return _CodeResult(
        task,
        first,
        volume,
        surface,
        time.process_time() - cpu,
        peak=peak,
        surface_peak=surface_peak,
        frame_max=frame_max,
        surface_vectors=vectors,
        samples=samples,
        clipped=clipped,
    )


def _run(task: _Task) -> _PeakResult | _CodeResult:
    """Run one task in a worker."""
    return _encode_block(task) if task.encode else _range_block(task)


def _map_blocks(
    tasks: Iterator[_Task], executor: cf.Executor | None, ahead: int
) -> Iterator[_PeakResult | _CodeResult]:
    """Run tasks with at most `ahead` unconsumed, yielding results as they finish."""
    if executor is None:
        for task in tasks:
            yield _run(task)
        return
    pending: set[cf.Future[_PeakResult | _CodeResult]] = set()
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < ahead:
            task = next(tasks, None)
            if task is None:
                exhausted = True
            else:
                pending.add(executor.submit(_run, task))
        if not pending:
            break
        done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
        for future in done:
            yield future.result()


class _MemorySampler:
    """Track the peak summed RSS of this process and its children."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.peak = 0
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self) -> int:
        """Sample now and return the current sum."""
        total = 0
        with contextlib.suppress(psutil.Error):
            me = psutil.Process()
            total = me.memory_info().rss
            for child in me.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    total += child.memory_info().rss
        self.peak = max(self.peak, total)
        return total

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample()

    def __enter__(self) -> Self:
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.sample()


@contextlib.contextmanager
def _terminate_cleanly() -> Generator[None]:
    """Turn SIGTERM into `PrepareInterruptedError` while in the main thread."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, frame: object) -> None:
        raise PrepareInterruptedError(f"Received signal {signum}; no store written.")

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


# ==========================================================================
# Inputs and helpers
# ==========================================================================


def _incomplete_components(ssi: Path, paths: Sequence[str]) -> list[str]:
    """The ``.ssi`` wavefield datasets (absolute `paths`) with missing data."""
    incomplete = []
    with h5py.File(ssi, "r") as handle:
        for name in paths:
            dataset = handle[name]
            if dataset.chunks is not None:
                expected = math.prod(
                    -(-n // c)
                    for n, c in zip(dataset.shape, dataset.chunks, strict=True)
                )
                if dataset.id.get_num_chunks() < expected:
                    incomplete.append(name)
            elif dataset.id.get_storage_size() < dataset.size * dataset.dtype.itemsize:
                incomplete.append(name)
    return incomplete


def _header_digest(ssi: Path, paths: Sequence[str]) -> str:
    """SHA-256 of the ``.ssi`` header datasets' bytes and the data shapes.

    `paths` are the first wavefield dataset of each grid used, top first (one
    path for a single-grid store, which then digests exactly as before §32).
    """
    digest = hashlib.sha256()
    with h5py.File(ssi, "r") as handle:
        for name in HEADER_DATASETS:
            digest.update(np.asarray(handle[name][()], dtype="<f8").tobytes())
        for path in paths:
            digest.update(repr(handle[path].shape).encode())
    return digest.hexdigest()


def _material(
    directory: Path, grid: NodeGrid, warnings: list[str]
) -> tuple[dict[str, NDArray[np.float32]], tuple[NDArray, NDArray, NodeGrid] | None]:
    """Material on the store's nodes, and the top grid's Vs, rho for rigidity.

    A curvilinear top grid is taken in index space (layer k of the volimage's
    top patch is layer k of the ``.ssi``).
    """
    h = grid.h_m
    out: dict[str, NDArray[np.float32]] = {}
    rigidity_input: dict[str, tuple[NDArray, NodeGrid]] = {}
    ni, nj, nk = grid.shape
    x0, y0, z0 = grid.origin_m
    i0, j0 = round(x0 / h), round(y0 / h)
    for name, mode in MATERIAL_MODES.items():
        found = sorted(directory.glob(f"*.{mode}.3Dimg"))
        if not found:
            warnings.append(
                f"No {mode} volimage in {directory}; the store has no {name}."
            )
            continue
        path = found[0]
        _, patches, _ = read_volimage(path)
        top = patches[-1]
        if not math.isclose(top.h_m, h):
            warnings.append(f"{path}'s top grid spacing {top.h_m} is not h = {h}.")
            continue
        k0 = 0 if top.z_m is not None else round((z0 - top.zmin_m) / h)
        if k0 < 0:
            warnings.append(f"{path}'s top grid does not cover the .ssi's depth.")
            continue
        values = top.data[i0 : i0 + ni, j0 : j0 + nj, k0 : k0 + nk]
        if values.shape != (ni, nj, nk):
            warnings.append(f"{path} does not cover the .ssi's window.")
            continue
        if top.z_m is None:
            top_grid = NodeGrid(h, (0.0, 0.0, top.zmin_m), top.data.shape)
            rigidity_input[name] = (np.asarray(top.data, np.float32), top_grid)
        else:
            rigidity_input[name] = (np.asarray(values, np.float32), grid)
        out[name] = np.ascontiguousarray(values, dtype=np.float32)
    rigidity = None
    if "vs" in rigidity_input and "rho" in rigidity_input:
        (vs, vs_grid), (rho, _) = rigidity_input["vs"], rigidity_input["rho"]
        rigidity = (vs, rho, vs_grid)
    return out, rigidity


def layer_depths(z: NDArray) -> NDArray[np.float64]:
    """d(k): the mean SW4 z of each layer of ``(ni, nj, nk)`` z, summed in float64.

    (A float32 mean over ~10^5 columns of z near 9 km is off by metres.)
    """
    return z.reshape(-1, z.shape[-1]).mean(axis=0, dtype=np.float64)


def block_halo(rows: tuple[int, int], factor: int, extent: int) -> tuple[int, int]:
    """Source rows ``[start, stop)`` a block of `rows` reads for decimation by `factor`.

    The filter of `layout.decimate` reaches `factor` - 1 nodes either side; a
    whole `factor` rows of halo keeps the block's first row on the decimation
    phase (blocks start at multiples of `factor`). No halo when `factor` is 1.
    """
    i0, i1 = rows
    if factor <= 1:
        return i0, i1
    return i0 - min(factor, i0), min(i1 + factor, extent)


def _layer_weight(z: np.ndarray) -> np.ndarray:
    """Per-layer weight w(k) of z = mean_k - (e - mean e) w(k), by least squares.

    `z` is ``(ni, nj, nk)`` SW4 z (m, down); e = -z[..., 0]. SW4's curvilinear
    grid is separable in this form (exact to < 1 m on the RCH case), so the viewer
    can rebuild every node's depth from the surface and this profile.
    """
    zz = z.reshape(-1, z.shape[-1]).astype(np.float64)
    ec = -zz[:, 0] - (-zz[:, 0]).mean()
    den = float((ec * ec).sum())
    if den == 0.0:
        return np.where(np.arange(zz.shape[1]) == 0, 1.0, 0.0)
    return -(ec[:, None] * (zz - zz.mean(axis=0))).sum(axis=0) / den


# ==========================================================================
# Multi-grid planning and per-grid static products (DESIGN.md §32)
# ==========================================================================


def grid_volume_finest_level(requested: int, h_m: float, top_h_m: float) -> int:
    """The finest volume level of a grid of a multi-grid store (DESIGN.md §32.3).

    The requested level N applies to the top grid; a grid whose stored spacing
    is 2^m times the top grid's starts m levels finer, never below level 0, so
    every grid's volume is stored at about the top grid's ``h 2^N`` (400 m for
    a 200 m top grid and N = 1) and a coarse grid keeps its own level 0.
    `layout.Layout.create` then clamps it to the grid's coarsest level.

    Parameters
    ----------
    requested : int
        ``PrepareOptions.volume_finest_level``.
    h_m : float
        The grid's stored level-0 spacing (m).
    top_h_m : float
        The top grid's stored level-0 spacing (m).

    Returns
    -------
    int
        ``max(0, requested - round(log2(h_m / top_h_m)))``.
    """
    return max(0, int(requested) - round(math.log2(h_m / top_h_m)))


def stored_extent(
    nodes: tuple[int, int, int], factor: int, k_drop: int
) -> tuple[int, int, int]:
    """Level-0 extents of a source grid of `nodes` (DESIGN.md §33.2).

    Stored node m is source node ``m * factor``; along k the first `k_drop`
    stored layers are dropped.
    """
    ni, nj, nk = (-(-int(n) // factor) for n in nodes)
    return ni, nj, nk - k_drop


@dataclass
class _GridPlan:
    """How one grid of the ``.ssi`` becomes stored datasets."""

    source: SsiGrid
    """The ``.ssi`` grid."""
    k_drop: int
    """Stored layers dropped at the top after decimation (1 below the top grid,
    else 0): the interface layer, and with a factor f the f - 1 source layers
    below it that it summarises (DESIGN.md §33.2)."""
    factor: int
    """Decimation factor to level 0."""
    layout: lay.Layout
    """The grid's pyramid."""
    prefix: str
    """Path prefix of its volume datasets: ``""`` single-grid, ``/grids/{n}``."""
    tolerance: float
    """Its ZFP fixed-accuracy tolerance (m/s; 0 if none)."""
    rows: int = 0
    """i rows of a block."""
    slabs: list[tuple[int, int]] = field(default_factory=list)
    """Blocks' i rows [start, stop)."""
    peak: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((0, 0, 0), np.float32)
    )
    """Level-0 per-node peak over time."""
    depth_top_m: float = 0.0
    """`format.ATTR_DEPTH_TOP_M`."""
    depth_bottom_m: float = 0.0
    """`format.ATTR_DEPTH_BOTTOM_M`."""
    slab_nk: int = 0
    """Level-0 slab layers (`format.ATTR_LEVEL0_NK`; 0 for no slab)."""
    slab_depth_m: float = math.nan
    """Depth of the deepest slab layer (`format.ATTR_SLAB_DEPTH_M`)."""

    @property
    def position(self) -> int:
        """Grid number (0 = top)."""
        return self.source.position

    @property
    def source_shape(self) -> tuple[int, int, int]:
        """Source nodes read (every layer; the drop happens after decimation)."""
        ni, nj, nk = self.source.nodes
        return ni, nj, nk

    @property
    def stored_shape(self) -> tuple[int, int, int]:
        """Level-0 nodes."""
        return stored_extent(self.source.nodes, self.factor, self.k_drop)

    @property
    def h_m(self) -> float:
        """Stored level-0 spacing (m)."""
        return self.source.h_m * self.factor

    @property
    def origin_m(self) -> tuple[float, float, float]:
        """SW4 (x, y, nominal z) of stored node [0, 0, 0] (m)."""
        x, y, z = self.source.origin_m
        return x, y, z + self.k_drop * self.factor * self.source.h_m

    def level0(self, values: NDArray) -> NDArray[np.float32]:
        """A source field ``(..., ni, nj, nk)`` on the stored level-0 nodes."""
        return lay.decimate(values, self.factor)[..., self.k_drop :]

    def level0_z(self, z: NDArray) -> NDArray:
        """Source z coordinates at the stored level-0 nodes (subsampled, not filtered)."""
        return lay.subsample(z, self.factor)[..., self.k_drop :]

    def path(self, template: str, **fields: object) -> str:
        """A per-grid dataset path: the root template, or its ``/grids/{n}`` form."""
        if not self.prefix:
            return template.format(**fields)
        grid_template = {
            fmt.VOLUME: fmt.GRIDS_VOLUME,
            fmt.PEAK: fmt.GRIDS_PEAK,
            fmt.PEAK_LEVEL0: fmt.GRIDS_PEAK_LEVEL0,
            fmt.MATERIAL_VS_CODE: fmt.GRIDS_MATERIAL_VS_CODE,
        }[template]
        return grid_template.format(grid=self.position, **fields)


def _grid_materials(
    directory: Path, plans: Sequence[_GridPlan], warnings: list[str]
) -> dict[int, dict[str, NDArray[np.float32]]]:
    """Material on every grid's source nodes (after dropped layers), by grid.

    The volimage patch of SW4 grid g is ``patches[g]`` (coarsest first); the
    window is the grid's global index start. A curvilinear patch is taken in
    index space, a Cartesian one by depth.
    """
    out: dict[int, dict[str, NDArray[np.float32]]] = {p.position: {} for p in plans}
    for name, mode in MATERIAL_MODES.items():
        found = sorted(directory.glob(f"*.{mode}.3Dimg"))
        if not found:
            warnings.append(
                f"No {mode} volimage in {directory}; the store has no {name}."
            )
            continue
        _, patches, _ = read_volimage(found[0])
        for plan in plans:
            grid = plan.source
            index = len(patches) - 1 if grid.sw4_index is None else grid.sw4_index
            if not 0 <= index < len(patches):
                warnings.append(f"{found[0]} has no patch for SW4 grid {index}.")
                continue
            patch = patches[index]
            if not math.isclose(patch.h_m, grid.h_m):
                warnings.append(
                    f"{found[0]}'s grid {index} spacing {patch.h_m} is not {grid.h_m}."
                )
                continue
            ni, nj, nk = plan.source_shape
            i0, j0 = grid.index_start[0] - 1, grid.index_start[1] - 1
            if patch.z_m is not None:
                k0 = grid.index_start[2] - 1
            else:
                k0 = round((grid.origin_m[2] - patch.zmin_m) / grid.h_m)
            values = patch.data[i0 : i0 + ni, j0 : j0 + nj, max(k0, 0) : k0 + nk]
            if k0 < 0 or values.shape != (ni, nj, nk):
                warnings.append(f"{found[0]} does not cover grid {plan.position}.")
                continue
            out[plan.position][name] = np.ascontiguousarray(values, dtype=np.float32)
        del patches
    return out


def _write_grid_vs_codes(
    file: h5py.File,
    materials: Mapping[int, Mapping[str, NDArray[np.float32]]],
    plans: Sequence[_GridPlan],
    warnings: list[str],
    codecs: Mapping[int, str],
) -> None:
    """Write every grid's Vs code pyramid and the surface Vs, on one code range.

    `codecs` maps a spatial rank (3 for the volume codes, 2 for the surface Vs)
    to its codec."""
    if not all("vs" in materials[p.position] for p in plans):
        if any("vs" in materials[p.position] for p in plans):
            warnings.append("Vs is missing for some grids; the store has no Vs.")
        return
    log_vs = {
        p.position: p.level0(
            np.log10(np.maximum(materials[p.position]["vs"], MIN_VALUE))
        )
        for p in plans
    }
    every = np.concatenate([v.reshape(-1) for v in log_vs.values()])
    vs_min, vs_max = 10.0 ** float(every.min()), 10.0 ** float(every.max())
    p1, p99 = 10.0 ** np.percentile(every, [1, 99])
    del every
    vp = [
        float(p.level0(materials[p.position]["vp"]).max())
        for p in plans
        if "vp" in materials[p.position]
    ]
    attrs = {
        fmt.ATTR_UNITS: fmt.UNITS_VELOCITY,
        "p1": float(p1),
        "p99": float(p99),
        "min": vs_min,
        "max": vs_max,
        fmt.ATTR_VP_MAX: max(vp) if len(vp) == len(plans) else math.nan,
        fmt.ATTR_FORMULA: fmt.VS_CODE_FORMULA,
    }

    def write(path: str, codes: NDArray[np.uint8], chunk_rule: Sequence[int]) -> None:
        dataset = file.create_dataset(path, **lay.coded_kwargs(codes.shape, chunk_rule))
        codec = codecs[len(chunk_rule)]
        dataset[...] = stored_bytes(codes, chunk_rule, codec)
        for key, value in attrs.items():
            dataset.attrs[key] = value
        dataset.attrs[fmt.ATTR_CODEC] = codec

    write(
        fmt.MATERIAL_VS_SURFACE_CODE,
        fmt.vs_encode(10.0 ** log_vs[plans[0].position][..., 0], vs_min, vs_max),
        fmt.SURFACE_PEAK_CHUNK,
    )
    for plan in plans:
        values = log_vs.pop(plan.position)
        layout = plan.layout
        for level in range(layout.levels):
            if level:
                step = [
                    f // q
                    for f, q in zip(
                        layout.factors[level], layout.factors[level - 1], strict=True
                    )
                ]
                values = lay.halve(values, step)
            if level >= layout.volume_finest_level or (level == 0 and plan.slab_nk):
                part = values if level else values[..., : plan.slab_nk or None]
                write(
                    plan.path(fmt.MATERIAL_VS_CODE, level=level),
                    fmt.vs_encode(10.0**part, vs_min, vs_max),
                    fmt.PEAK_CHUNK,
                )


def _layer_fit(
    z: NDArray, elevation: NDArray, weight: NDArray | None = None
) -> tuple[NDArray, NDArray, float]:
    """d(k), w(k) and the largest error of z = d(k) - (e - mean e) w(k).

    `z` is ``(ni, nj, nk)``; `elevation` ``(ni, nj)`` (NaN where unknown,
    those columns are left out). `weight` fixes w (the error of a given fit).
    """
    known = np.isfinite(elevation)
    if not known.any():
        return np.zeros(z.shape[-1]), np.zeros(z.shape[-1]), math.nan
    zz = z[known].astype(np.float64)
    e = elevation[known].astype(np.float64)
    ec = e - e.mean()
    d = zz.mean(axis=0)
    if weight is None:
        den = float((ec * ec).sum())
        weight = (
            np.where(np.arange(zz.shape[1]) == 0, 1.0, 0.0)
            if den == 0.0
            else -(ec[:, None] * (zz - d)).sum(axis=0) / den
        )
    error = float(np.abs(zz - (d - ec[:, None] * weight)).max())
    return d, np.asarray(weight, np.float64), error


def _top_surface_error(
    z_lower: NDArray, lower: SsiGrid, top_z: NDArray, top: SsiGrid
) -> float:
    """Error of the layer fit of a lower curvilinear grid on the top grid's surface.

    The top grid's free-surface elevation is sampled at the lower grid's
    source nodes (which coincide with top-grid nodes for a power-of-two
    ratio); NaN where they do not.
    """
    ratio = lower.h_m / top.h_m
    r = round(ratio)
    if r < 1 or not math.isclose(ratio, r):
        return math.nan
    ni, nj, _ = z_lower.shape
    ti = (lower.index_start[0] - 1 + np.arange(ni)) * r + 1 - top.index_start[0]
    tj = (lower.index_start[1] - 1 + np.arange(nj)) * r + 1 - top.index_start[1]
    ok_i = (ti >= 0) & (ti < top_z.shape[0])
    ok_j = (tj >= 0) & (tj < top_z.shape[1])
    surface = np.full((ni, nj), np.nan)
    surface[np.ix_(ok_i, ok_j)] = -top_z[np.ix_(ti[ok_i], tj[ok_j])][..., 0]
    return _layer_fit(z_lower, surface)[2]


def _static(
    file: h5py.File,
    path: str,
    data: Any,
    units: str,
    attrs: Mapping[str, Any] | None = None,
) -> h5py.Dataset:
    """Write a gzip dataset with its units."""
    values = np.asarray(data)
    dtype = (
        values.dtype.newbyteorder("<") if values.dtype.itemsize > 1 else values.dtype
    )
    dataset = file.create_dataset(path, **lay.static_kwargs(values.shape, dtype))
    if values.size:
        dataset[...] = values
    dataset.attrs[fmt.ATTR_UNITS] = units
    for key, value in (attrs or {}).items():
        dataset.attrs[key] = value
    return dataset


def _statistics(values: NDArray) -> dict[str, float]:
    """p50, p99, p99.9 and max over nodes."""
    flat = values.reshape(-1).astype(np.float64)
    if flat.size == 0:
        flat = np.zeros(1)
    p50, p99, p999 = np.percentile(flat, [50, 99, fmt.VREF_PERCENTILE])
    return {
        "p50": float(p50),
        "p99": float(p99),
        "p99.9": float(p999),
        "max": float(flat.max()),
    }


def _spectral_f_max(samples: NDArray[np.float32], dt: float) -> float:
    """The frequency below which F_MAX_ENERGY of the mean power spectrum lies."""
    series = samples.astype(np.float64)
    series = series - series.mean(axis=0)
    power = np.abs(np.fft.rfft(series, axis=0)) ** 2
    spectrum = power.reshape(power.shape[0], -1).mean(axis=1)
    freqs = np.fft.rfftfreq(series.shape[0], dt)
    total = spectrum.sum()
    if total <= 0:
        return 0.0
    cumulative = np.cumsum(spectrum) / total
    return float(
        freqs[min(int(np.searchsorted(cumulative, F_MAX_ENERGY)), freqs.size - 1)]
    )


class _QuantityCheck:
    """V1's running state over the free surface, fed blocks of i rows in frame order."""

    def __init__(self, shape: tuple[int, int], dt: float) -> None:
        self.dt = dt
        self.peak = np.zeros(shape)
        self.integral = np.zeros((3, *shape))
        self.integral_peak = np.zeros(shape)
        self.previous = np.zeros((3, *shape))
        self.last = np.zeros(shape)
        self.next_frame: dict[int, int] = defaultdict(int)
        self._waiting: dict[tuple[int, int], tuple[int, NDArray[np.float32]]] = {}

    def add(self, rows: tuple[int, int], first_frame: int, surface: NDArray) -> None:
        """Queue a block ``(nf, 3, rows, nj)``; consume every block of its rows now in order."""
        i0, i1 = rows
        self._waiting[(i0, first_frame)] = (i1, surface)
        rs = slice(i0, i1)
        while (i0, self.next_frame[i0]) in self._waiting:
            _, block = self._waiting.pop((i0, self.next_frame[i0]))
            for frame in block.astype(np.float64):
                self.integral[:, rs] += 0.5 * self.dt * (self.previous[:, rs] + frame)
                self.previous[:, rs] = frame
                magnitude = np.sqrt(np.sum(frame * frame, axis=0))
                self.peak[rs] = np.maximum(self.peak[rs], magnitude)
                self.last[rs] = magnitude
                self.integral_peak[rs] = np.maximum(
                    self.integral_peak[rs],
                    np.sqrt(np.sum(self.integral[:, rs] ** 2, axis=0)),
                )
            self.next_frame[i0] += block.shape[0]

    def result(self) -> dict[str, float]:
        """Median r_end and r_int over strong surface nodes."""
        strong = self.peak > V1_PEAK_FRACTION * self.peak.max()
        if not strong.any():
            return {"median_r_end": math.nan, "median_r_int": math.nan, "nodes": 0.0}
        r_end = self.last[strong] / self.peak[strong]
        end = np.sqrt(np.sum(self.integral**2, axis=0))[strong]
        r_int = end / np.where(
            self.integral_peak[strong] > 0, self.integral_peak[strong], 1
        )
        return {
            "median_r_end": float(np.median(r_end)),
            "median_r_int": float(np.median(r_int)),
            "nodes": float(strong.sum()),
        }


def _verdict(numbers: Mapping[str, float]) -> str:
    """``velocity``, ``displacement`` or ``inconclusive`` from V1's numbers."""
    r_end, r_int = numbers["median_r_end"], numbers["median_r_int"]
    if r_end < V1_VELOCITY_MAX_R_END and r_int > V1_VELOCITY_MIN_R_INT:
        return Quantity.VELOCITY.value
    if r_end > V1_DISPLACEMENT_MIN_R_END:
        return Quantity.DISPLACEMENT.value
    return "inconclusive"


def _write_rupture(
    file: h5py.File,
    fields: Path,
    case: Sw4Case,
    frame_dt: float,
    rigidity_input: tuple[NDArray, NDArray, NodeGrid] | None,
    warnings: list[str],
) -> tuple[float, float | None, float]:
    """Write ``/rupture``; return M0 (generator, SW4) and the source's end time."""
    from sim_vis_3d import rupture as rp

    rupture = rp.read_rupture(fields)
    sw4_rigidity = None
    if rigidity_input is not None:
        vs, rho, grid = rigidity_input
        try:
            sw4_rigidity = {
                seg.name: rp.rigidity_sw4(
                    seg, vs, rho, grid, case.georef, rupture.crs_wkt
                )
                for seg in rupture.segments
            }
        except ValueError as error:
            warnings.append(f"No SW4 rigidity: {error}.")
    else:
        warnings.append("No material: the store has no SW4-rigidity moment.")
    products = rp.rupture_products(
        rupture,
        case.georef,
        frame_dt_s=frame_dt,
        sw4_rigidity=sw4_rigidity,
        prefilter=case.prefilter,
    )
    group = file.create_group(fmt.RUPTURE)
    m0_sw4 = products.m0_nm.get("sw4")
    group.attrs[fmt.ATTR_CRS_WKT] = rupture.crs_wkt
    group.attrs[fmt.ATTR_HYPOCENTRE_WORLD_KM] = np.asarray(
        products.hypocentre_km, float
    )
    group.attrs[fmt.ATTR_HYPOCENTRE_SEGMENT] = rp.hypocentre_segment(rupture)
    group.attrs[fmt.ATTR_M0_GENERATOR_NM] = float(products.m0_nm["generator"])
    group.attrs[fmt.ATTR_M0_SW4_NM] = math.nan if m0_sw4 is None else float(m0_sw4)
    group.attrs[fmt.ATTR_PULSE_DT_S] = float(rupture.dt_s)
    group.attrs[fmt.ATTR_SLIP_MAX_M] = float(products.slip_max_m)
    group.attrs[fmt.ATTR_SOURCE_FORMAT_VERSION] = int(rupture.format_version)
    file.create_group(fmt.RUPTURE_SEGMENTS, track_order=True)
    file.create_group(fmt.RUPTURE_ISOCHRONES, track_order=True)
    for name, seg in products.segments.items():
        for template, values, units in (
            (fmt.SEGMENT_QUAD_VERTICES_KM, seg.quad_vertices_km, fmt.UNITS_KM),
            (fmt.SEGMENT_TRIANGLES, seg.triangles, fmt.UNITS_DIMENSIONLESS),
            (fmt.SEGMENT_CELL_IJ, seg.cell_ij, fmt.UNITS_DIMENSIONLESS),
            (fmt.SEGMENT_SLIP_M, seg.slip_m, fmt.UNITS_METRES),
            (fmt.SEGMENT_FINAL_SLIP_M, seg.final_slip_m, fmt.UNITS_METRES),
            (fmt.SEGMENT_ONSET_S, seg.onset_s, fmt.UNITS_SECONDS),
        ):
            values = np.asarray(values, fmt.DATASET_DTYPES[template])
            _static(file, template.format(segment=name), values, units)
        level_s, lines = products.isochrones[name]
        offsets = np.concatenate([[0], np.cumsum([len(line) for line in lines])])
        polylines = (
            np.concatenate(lines).astype("<f4") if lines else np.zeros((0, 3), "<f4")
        )
        _static(
            file,
            fmt.ISOCHRONE_LEVEL_S.format(segment=name),
            np.asarray(level_s, "<f8"),
            fmt.UNITS_SECONDS,
        )
        _static(
            file, fmt.ISOCHRONE_POLYLINES.format(segment=name), polylines, fmt.UNITS_KM
        )
        _static(
            file,
            fmt.ISOCHRONE_OFFSETS.format(segment=name),
            offsets.astype("<u4"),
            fmt.UNITS_DIMENSIONLESS,
        )
    _static(
        file,
        fmt.RUPTURE_SLIP_TIME_S,
        np.asarray(products.slip_time_s, "<f8"),
        fmt.UNITS_SECONDS,
    )
    _static(
        file,
        fmt.MOMENT_RATE_TIME_S,
        np.asarray(products.moment_time_s, "<f8"),
        fmt.UNITS_SECONDS,
    )
    for curve in fmt.MOMENT_RATE_CURVES:
        if curve in products.moment_rate:
            _static(
                file,
                fmt.MOMENT_RATE.format(curve=curve),
                np.asarray(products.moment_rate[curve], "<f8"),
                fmt.UNITS_MOMENT_RATE,
            )
    return (
        float(products.m0_nm["generator"]),
        None if m0_sw4 is None else float(m0_sw4),
        rp.pulse_end_s(rupture),
    )


def _to_level(values: NDArray, layout: lay.Layout, level: int) -> NDArray[np.float32]:
    """Level-0 ``(ni, nj, nk)`` values block-meaned down the pyramid to `level`."""
    out = np.asarray(values, dtype=np.float32)
    for n in range(1, level + 1):
        step = [
            f // p
            for f, p in zip(layout.factors[n], layout.factors[n - 1], strict=True)
        ]
        out = lay.halve(out, step)
    return out


def _write_vs_codes(
    file: h5py.File,
    material: Mapping[str, NDArray[np.float32]],
    layout: lay.Layout,
    factor: int = 1,
    level0_nk: int = 0,
    codecs: Mapping[int, str] | None = None,
) -> None:
    """Write the Vs code pyramid from the volume's finest level and the surface Vs.

    `codecs` maps a spatial rank (3 for the volume codes, 2 for the surface Vs)
    to its codec (by default `format.default_codec`).

    Vs is block-meaned in log10 (as `_write_material`) and stored as
    `format.vs_encode` codes between the level-0 minimum and maximum; Vp is
    kept only as its maximum (`format.ATTR_VP_MAX`) and rho not at all
    (DESIGN.md §31).
    """
    if "vs" not in material:
        return
    codecs = codecs or {3: fmt.default_codec(3), 2: fmt.default_codec(2)}
    log_vs = lay.decimate(np.log10(np.maximum(material["vs"], MIN_VALUE)), factor)
    vs_min, vs_max = 10.0 ** float(log_vs.min()), 10.0 ** float(log_vs.max())
    # Percentiles of log10 Vs (a monotone map of Vs's, to interpolation).
    p1, p99 = 10.0 ** np.percentile(log_vs, [1, 99])
    vp_max = (
        float(lay.decimate(material["vp"], factor).max())
        if "vp" in material
        else math.nan
    )
    attrs = {
        fmt.ATTR_UNITS: fmt.UNITS_VELOCITY,
        "p1": float(p1),
        "p99": float(p99),
        "min": vs_min,
        "max": vs_max,
        fmt.ATTR_VP_MAX: vp_max,
        fmt.ATTR_FORMULA: fmt.VS_CODE_FORMULA,
    }

    def write(path: str, codes: NDArray[np.uint8], chunk_rule: Sequence[int]) -> None:
        dataset = file.create_dataset(path, **lay.coded_kwargs(codes.shape, chunk_rule))
        codec = codecs[len(chunk_rule)]
        dataset[...] = stored_bytes(codes, chunk_rule, codec)
        for key, value in attrs.items():
            dataset.attrs[key] = value
        dataset.attrs[fmt.ATTR_CODEC] = codec

    write(
        fmt.MATERIAL_VS_SURFACE_CODE,
        fmt.vs_encode(10.0 ** log_vs[..., 0], vs_min, vs_max),
        fmt.SURFACE_PEAK_CHUNK,
    )
    for level in range(layout.levels):
        if level:
            step = [
                f // p
                for f, p in zip(
                    layout.factors[level], layout.factors[level - 1], strict=True
                )
            ]
            log_vs = lay.halve(log_vs, step)
        if level >= layout.volume_finest_level or (level == 0 and level0_nk):
            values = log_vs if level else log_vs[..., : level0_nk or None]
            write(
                fmt.MATERIAL_VS_CODE.format(level=level),
                fmt.vs_encode(10.0**values, vs_min, vs_max),
                fmt.PEAK_CHUNK,
            )


def _write_material(
    file: h5py.File,
    material: Mapping[str, NDArray[np.float32]],
    layout: lay.Layout,
    factor: int = 1,
) -> None:
    """Write ``/material`` decimated by `factor`, and the log-mean Vs pyramid.

    Vs is averaged in log10 (level 0 and the pyramid), Vp and rho linearly.
    Float-material form, written by ``volume_finest_level`` 0 (`_write_vs_codes`
    otherwise).
    """
    for name, source in material.items():
        values = (
            (
                10.0 ** lay.decimate(np.log10(np.maximum(source, MIN_VALUE)), factor)
            ).astype(np.float32)
            if name == "vs"
            else lay.decimate(source, factor)
        )
        units = fmt.DATASET_UNITS[fmt.MATERIAL.format(name=name)]
        p1, p99 = np.percentile(values.astype(np.float64), [1, 99])
        _static(
            file,
            fmt.MATERIAL.format(name=name),
            values,
            units,
            {
                "p1": p1,
                "p99": p99,
                "min": float(values.min()),
                "max": float(values.max()),
            },
        )
    if "vs" in material:
        log_vs = lay.decimate(np.log10(np.maximum(material["vs"], MIN_VALUE)), factor)
        for level in range(1, layout.levels):
            step = [
                f // p
                for f, p in zip(
                    layout.factors[level], layout.factors[level - 1], strict=True
                )
            ]
            log_vs = lay.halve(log_vs, step)
            _static(
                file,
                fmt.MATERIAL_VS_LEVEL.format(level=level),
                (10.0**log_vs).astype(np.float32),
                fmt.UNITS_VELOCITY,
            )


def _write_coded(
    file: h5py.File,
    path: str,
    shape: Sequence[int],
    chunk_rule: Sequence[int],
    attrs: Mapping[str, Any],
) -> h5py.Dataset:
    """Create a coded dataset with its attributes."""
    dataset = file.create_dataset(path, **lay.coded_kwargs(shape, chunk_rule))
    for key, value in attrs.items():
        dataset.attrs[key] = value
    return dataset


def group_sizes(file: h5py.File) -> dict[str, int]:
    """Stored bytes of the datasets under each top-level group.

    Parameters
    ----------
    file : h5py.File
        An open store.

    Returns
    -------
    dict[str, int]
        ``/group`` to bytes, chunk tables under ``/index``.
    """
    sizes: dict[str, int] = defaultdict(int)

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset):
            sizes["/" + name.split("/", 1)[0]] += obj.id.get_storage_size()

    file.visititems(visit)
    return dict(sorted(sizes.items()))


def grid_sizes(file: h5py.File) -> dict[int, int]:
    """Stored bytes of each grid of a multi-grid store, chunk tables included.

    Parameters
    ----------
    file : h5py.File
        An open store.

    Returns
    -------
    dict[int, int]
        Grid number to the bytes of the datasets under ``/grids/{n}`` and
        ``/index/grids/{n}``; empty for a single-grid store.
    """
    sizes: dict[int, int] = defaultdict(int)
    for root in ("grids", "index/grids"):
        if root not in file:
            continue
        for name, group in file[root].items():

            def visit(_: str, obj: object, n: int = int(name)) -> None:
                if isinstance(obj, h5py.Dataset):
                    sizes[n] += obj.id.get_storage_size()

            group.visititems(visit)
    return dict(sorted(sizes.items()))


def _fsync_dir(directory: Path) -> None:
    """Flush a directory entry to disk."""
    with contextlib.suppress(OSError):
        handle = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


def _version() -> str:
    """This package's version."""
    try:
        return importlib.metadata.version("sim-vis-3d")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


# ==========================================================================
# prepare
# ==========================================================================


def prepare(
    sw4_input: Path,
    ssi: Path,
    out: Path,
    *,
    material: Path | None = None,
    rupture_fields: Path | None = None,
    options: PrepareOptions = PrepareOptions(),
) -> PrepareReport:
    """Convert an SW4 run into a scene store.

    Parameters
    ----------
    sw4_input : Path
        The SW4 input file.
    ssi : Path
        The ``.ssi`` velocity wavefield it wrote.
    out : Path
        The store to write (``*.svs.h5``).
    material : Path or None, optional
        Directory of the material volimages (``*.s.3Dimg``, ``*.p.3Dimg``,
        ``*.rho.3Dimg``); by default SW4's output directory.
    rupture_fields : Path or None, optional
        The rupture_generator fields file of the run's rupture.
    options : PrepareOptions, optional
        How to run.

    Returns
    -------
    PrepareReport
        Sizes, timings, memory and warnings.

    Raises
    ------
    FileExistsError
        If `out` exists and `PrepareOptions.overwrite` is not set.
    PrepareError
        For inputs that cannot be converted, including a truncated ``.ssi``,
        and for a store that fails its own verification.
    PrepareInterruptedError
        On SIGTERM; no output is left behind.
    """
    out = Path(out)
    if out.exists() and not options.overwrite:
        raise FileExistsError(f"{out} exists; pass overwrite to replace it.")
    temp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    with _MemorySampler() as memory, _terminate_cleanly():
        try:
            report = _Prepare(Path(sw4_input), Path(ssi), out, temp, options).run(
                material, rupture_fields
            )
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    return dataclasses.replace(report, peak_rss_bytes=memory.peak)


class _Prepare:
    """One run of `prepare`."""

    def __init__(
        self, sw4_input: Path, ssi: Path, out: Path, temp: Path, options: PrepareOptions
    ) -> None:
        self.started = time.perf_counter()
        self.cpu_started = time.process_time()
        self.ssi, self.out, self.temp, self.options = ssi, out, temp, options
        self.warnings: list[str] = []
        self.stages: dict[str, float] = {}
        self.cpu: dict[str, float] = defaultdict(float)
        self._clock = time.perf_counter()
        self._codecs()
        self.case = read_case(sw4_input)
        self._inputs()

    def _codecs(self) -> None:
        """Check the code step and choose every dataset kind's codec (§34)."""
        options = self.options
        if options.code_step not in fmt.CODE_STEPS:
            raise PrepareError(
                f"code_step must be one of {fmt.CODE_STEPS}, not {options.code_step!r}."
            )
        if options.range_block_stride < 1:
            raise PrepareError("range_block_stride must be at least 1.")
        self.code_step = int(options.code_step)
        volume, surface = options.volume_codec, options.surface_codec
        self.codecs = {
            "volume": volume or fmt.default_codec(3, self.code_step),
            "surface": surface or fmt.default_codec(2),
            "peak": volume or fmt.default_codec(3),
            "surface_peak": surface or fmt.default_codec(2),
            "vs": volume or fmt.default_codec(3),
            "surface_vs": surface or fmt.default_codec(2),
        }
        for kind, codec in self.codecs.items():
            try:
                fmt.parse_codec(codec, 2 if kind.startswith("surface") else 3)
            except fmt.CodecError as error:
                raise PrepareError(f"{kind} codec: {error}") from error
        self.vs_codecs = {3: self.codecs["vs"], 2: self.codecs["surface_vs"]}

    def stage(self, name: str) -> None:
        """Close a stage of the wall-time report."""
        now = time.perf_counter()
        self.stages[name] = self.stages.get(name, 0.0) + now - self._clock
        self._clock = now

    def _inputs(self) -> None:
        """Read and check the ``.ssi`` header against the input file; plan the blocks."""
        case, ssi, options = self.case, self.ssi, self.options
        if options.grids not in ("all", "top"):
            raise PrepareError(f"grids must be 'all' or 'top', not {options.grids!r}.")
        try:
            self.spec = case.ssi_spec_for(ssi)
            with SsiFile(ssi, chunk_cache_mb=0) as handle:
                header = handle.header
                sources = handle.grids if options.grids == "all" else handle.grids[:1]
                self.z_coordinates = handle.z_coordinates()
                self.data_paths = [
                    path for g in sources for path in handle.data_paths(g.position)
                ]
                self.digest_paths = [handle.data_paths(g.position)[0] for g in sources]
                tolerances = [handle.input_tolerance(g.position) for g in sources]
                lower_z = {
                    g.position: z
                    for g in sources[1:]
                    if (z := handle.z_coordinates(g.position)) is not None
                }
        except (OSError, ValueError) as error:
            raise PrepareError(f"Cannot read {ssi}: {error}") from error
        self.header = header
        self.mode = header.mode
        self.multi = len(sources) > 1
        self.lower_z = lower_z
        nt, ni, nj, nk = header.shape
        if abs(header.azimuth_deg - case.georef.azimuth_deg) > AZIMUTH_TOLERANCE_DEG:
            raise PrepareError(
                f"{ssi}'s azimuth {header.azimuth_deg} differs from the input's"
                f" {case.georef.azimuth_deg}."
            )
        steps = round(case.t_end_s / header.solver_dt_s)
        truncated = []
        if steps % self.spec.dump_interval:
            self.warnings.append(
                f"{steps} solver steps are not a multiple of dumpInterval"
                f" {self.spec.dump_interval}."
            )
        if nt != steps // self.spec.dump_interval:
            truncated.append(
                f"it has {nt} frames, the input implies {steps // self.spec.dump_interval}"
            )
        incomplete = _incomplete_components(ssi, self.data_paths)
        if incomplete:
            truncated.append(f"{', '.join(incomplete)} lack written data")
        if truncated:
            message = f"{ssi} looks truncated: {'; '.join(truncated)}."
            if not options.force:
                raise PrepareError(message + " Pass force to convert it anyway.")
            self.warnings.append(message)
        quantity = options.ssi_quantity or case.ssi_quantity()
        if quantity is None:
            raise PrepareError(
                f"Cannot tell what {ssi} holds from a {case.source_kind} source;"
                " give ssi_quantity."
            )
        if Quantity(quantity) is not Quantity.VELOCITY:
            raise PrepareError(
                "The .ssi holds displacement; only velocity .ssi are supported."
            )
        self.source_dt = self.spec.dump_interval * header.solver_dt_s
        if options.floor_decades is not None and not (
            math.isfinite(options.floor_decades) and options.floor_decades > 0
        ):
            raise PrepareError(
                f"floor_decades must be positive, not {options.floor_decades}."
            )
        self.plans: list[_GridPlan] = []
        top_h = sources[0].h_m * lay.source_factor(
            sources[0].h_m, options.finest_spacing_m
        )
        for source, tolerance in zip(sources, tolerances, strict=True):
            k_drop = 1 if source.position > 0 else 0
            factor = lay.source_factor(source.h_m, options.finest_spacing_m)
            _, ni, nj, nk = source.shape
            stored_shape = stored_extent((ni, nj, nk), factor, k_drop)
            if stored_shape[2] < 1:
                raise PrepareError(
                    f"Grid {source.position} of {ssi} has no layer below its interface."
                )
            requested = options.volume_finest_level
            if source.position > 0:
                # DESIGN.md §33.3: no finer than the top grid's volume as stored.
                requested = grid_volume_finest_level(
                    self.plans[0].layout.volume_finest_level, source.h_m * factor, top_h
                )
            try:
                layout = lay.Layout.create(
                    options.preset,
                    stored_shape,
                    self.source_dt,
                    pyramid_max_values=options.pyramid_max_values,
                    volume_finest_level=requested,
                    force_levels=source.position > 0,
                )
            except ValueError as error:
                raise PrepareError(str(error)) from error
            if source.position == 0 and layout.volume_finest_level < requested:
                self.warnings.append(
                    f"The grid has {layout.levels} pyramid level(s): the volume starts"
                    f" at level {layout.volume_finest_level}, not"
                    f" {options.volume_finest_level}."
                )
            if factor > 1:
                which = f"Grid {source.position} spacing" if self.multi else "Spacing"
                self.warnings.append(
                    f"{which} {source.h_m} m is finer than {options.finest_spacing_m} m:"
                    f" level 0 is decimated by {factor} ({source.h_m * factor} m)."
                )
            self.plans.append(
                _GridPlan(
                    source=source,
                    k_drop=k_drop,
                    factor=factor,
                    layout=layout,
                    prefix=fmt.GRIDS_GROUP.format(grid=source.position)
                    if self.multi
                    else "",
                    tolerance=tolerance,
                )
            )
        self._depth_bounds()
        for plan in self.plans:
            self._plan_slab(plan)
        top = self.plans[0]
        self.factor = top.factor
        self.layout = top.layout
        self.input_tolerance = max(p.tolerance for p in self.plans)
        self.source_grid = NodeGrid(
            h_m=header.h_m, origin_m=header.origin_m, shape=top.source.nodes
        )
        self.grid = NodeGrid(
            h_m=header.h_m * top.factor,
            origin_m=header.origin_m,
            shape=top.stored_shape,
        )
        nt, ni, nj, nk = header.shape
        if self.z_coordinates is not None:
            self.warnings.append(
                "Curvilinear top grid: stored in index space with the nominal spacing."
            )
        if self.mode == "mag":
            self.warnings.append(
                "The .ssi holds |u| only (mode=mag): V1 is skipped and the spectral"
                " f_max, if used, is that of |u|."
            )

        # Blocks: SW4's time chunk (rounded up to whole windows) x a slab of i rows.
        frames = options.frames_per_block or (header.chunks[0] if header.chunks else 10)
        stride = self.layout.time_stride
        frames = stride * -(-frames // stride)
        per_worker = 0
        main = WORKER_OVERHEAD_BYTES
        for plan in self.plans:
            _, gi, gj, gk = plan.source.shape
            base = max(fmt.VOLUME_CHUNK[1], plan.layout.factors[-1][0]) * plan.factor
            chunks = plan.source.chunks
            width = chunks[1] if chunks else base
            plan.rows = min(gi, base * max(1, -(-width // base)))
            plan.slabs = [(i, min(i + plan.rows, gi)) for i in range(0, gi, plan.rows)]
            per_worker = max(
                per_worker,
                BLOCK_MEMORY_FACTOR * frames * plan.rows * gj * gk * 4
                + WORKER_OVERHEAD_BYTES,
            )
            main += 6 * gi * gj * gk + 2 * frames * gi * gj * gk // 4
        rows = top.rows
        self.rows = rows
        self.time_blocks = [(t, min(t + frames, nt)) for t in range(0, nt, frames)]
        self.slabs = top.slabs
        budget = options.memory_gb * 1e9 - main
        if budget < per_worker:
            raise PrepareError(
                f"A block of {frames} frames x {rows} rows needs about"
                f" {(per_worker + main) / 1e9:.1f} GB; memory_gb {options.memory_gb} is too"
                " small (try frames_per_block)."
            )
        blocks = len(self.time_blocks) * sum(len(p.slabs) for p in self.plans)
        self.workers = max(1, min(options.workers, blocks, int(budget // per_worker)))
        self.sample_nodes = None
        if case.prefilter is None:
            rng = np.random.default_rng(0)
            count = min(F_MAX_SAMPLE_NODES, ni * nj * nk)
            self.sample_nodes = np.sort(rng.choice(ni * nj * nk, count, replace=False))
        self.stage("inputs")

    def _plan_slab(self, plan: _GridPlan) -> None:
        """Choose a grid's level-0 slab (DESIGN.md §32.3) and set its layout's level0_nk."""
        depth = self.options.slab_depth_m
        if not depth > 0 or plan.layout.volume_finest_level == 0:
            return
        nk = plan.stored_shape[2]
        z_source = (
            self.z_coordinates
            if plan.position == 0
            else self.lower_z.get(plan.position)
        )
        if plan.source.curvilinear and z_source is not None:
            z = plan.level0_z(z_source)
            layers = layer_depths(z)
        else:
            layers = plan.origin_m[2] + np.arange(nk) * plan.h_m
        deeper = np.flatnonzero(layers > depth)
        k0 = int(deeper[0]) if deeper.size else nk
        if k0 == 0:
            return
        plan.slab_nk = k0
        plan.slab_depth_m = float(layers[k0 - 1])
        plan.layout = dataclasses.replace(plan.layout, level0_nk=k0)

    def _depth_bounds(self) -> None:
        """Each grid's depth interval (DESIGN.md §32.4); warn on mismatched interfaces."""
        plans = self.plans
        for n, plan in enumerate(plans):
            source = plan.source
            if n + 1 < len(plans):
                below = plans[n + 1].source
                plan.depth_bottom_m = below.origin_m[2]
                last = source.z_last_m
                if last is not None and not math.isclose(
                    last, below.origin_m[2], abs_tol=1e-3 * source.h_m
                ):
                    self.warnings.append(
                        f"Grid {n} ends at z = {last} m but grid {n + 1} starts at"
                        f" {below.origin_m[2]} m."
                    )
            elif source.z_last_m is not None:
                plan.depth_bottom_m = source.z_last_m
            else:
                z = self.z_coordinates if n == 0 else self.lower_z[n]
                assert z is not None
                plan.depth_bottom_m = float(z[..., -1].mean())
            plan.depth_top_m = plans[n - 1].depth_bottom_m if n else source.origin_m[2]

    def run(
        self, material_dir: Path | None, rupture_fields: Path | None
    ) -> PrepareReport:
        """Both passes, the static products, verification and the rename."""
        executor = (
            cf.ProcessPoolExecutor(
                self.workers, mp_context=multiprocessing.get_context("spawn")
            )
            if self.workers > 1
            else None
        )
        try:
            self._range(executor)
            with h5py.File(self.temp, "w", libver=fmt.LIBVER, rdcc_nbytes=0) as file:
                self._main_pass(file, executor)
                if executor is not None:
                    executor.shutdown(wait=True)
                    executor = None
                self._static_products(file, material_dir, rupture_fields)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        self._verify()
        with open(self.temp, "rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(self.temp, self.out)
        _fsync_dir(self.out.parent)
        self.stage("verify_rename")
        return self._report()

    # --- range pass ------------------------------------------------------------

    def _sample_split(self, rows: tuple[int, int]) -> tuple[NDArray, NDArray] | None:
        """Positions in the sample array and slab-local flat indices of a slab's samples."""
        if self.sample_nodes is None:
            return None
        _, nj, nk = self.source_grid.shape
        plane = nj * nk
        inside = (self.sample_nodes >= rows[0] * plane) & (
            self.sample_nodes < rows[1] * plane
        )
        where = np.flatnonzero(inside)
        return where, self.sample_nodes[where] - rows[0] * plane

    def _tasks(self, encode: bool) -> Iterator[_Task]:
        """Every block, time block by time block, then grid by grid and slab by slab
        (the range pass: every `range_stride`-th time block only)."""
        splits = (
            {rows: self._sample_split(rows) for rows in self.slabs} if encode else {}
        )
        blocks = self.time_blocks if encode else self.time_blocks[:: self.range_stride]
        for frames in blocks:
            for plan in self.plans:
                top = plan.position == 0
                predict_volume, predict_surface = self._predict_flags(plan)
                for rows in plan.slabs:
                    split = splits.get(rows) if top else None
                    yield _Task(
                        self.ssi,
                        frames,
                        rows,
                        plan.layout,
                        encode,
                        *(
                            (self.vref, self.vclip, self.decades)
                            if encode
                            else (1.0, 1.0, fmt.DECADES)
                        ),
                        sample_local=None if split is None else split[1],
                        factor=plan.factor,
                        grid=plan.position,
                        k_drop=plan.k_drop,
                        grid_rows=plan.source.nodes[0],
                        surface=top,
                        level0_nk=plan.slab_nk,
                        code_step=self.code_step,
                        volume_codec=self.codecs["volume"],
                        surface_codec=self.codecs["surface"],
                        predict_volume=predict_volume,
                        predict_surface=predict_surface,
                    )

    def _predict_flags(
        self, plan: _GridPlan
    ) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
        """Per volume and surface level, whether every slab of `plan` is whole
        chunks along i there, so the worker can apply the predictor."""

        def whole(level: int, rule: Sequence[int], shape: Sequence[int]) -> bool:
            fi = plan.layout.factors[level][0] * plan.factor
            edge = lay.clipped(rule, shape)[1]
            return all(r0 % fi == 0 and (r0 // fi) % edge == 0 for r0, _ in plan.slabs)

        layout = plan.layout
        volume = tuple(
            whole(level, fmt.VOLUME_CHUNK, (1, *layout.volume_shape(level)))
            for level in range(layout.levels)
        )
        surface = tuple(
            whole(level, fmt.SURFACE_CHUNK, (1, *layout.volume_shape(level)[:2]))
            for level in range(layout.levels)
        )
        if not volume[0]:  # pragma: no cover (slabs are multiples of the chunk edge)
            raise PrepareError("Internal error: level-0 slabs are not whole chunks.")
        return volume, surface

    def _range(self, executor: cf.Executor | None) -> None:
        """vref, vclip and the floor from the per-node peaks of every
        `range_stride`-th time block (every block with exact_range)."""
        stride = int(self.options.range_block_stride)
        sampled = (
            not self.options.exact_range
            and len(self.time_blocks) >= RANGE_MIN_SAMPLES * stride
        )
        self.range_stride = stride if sampled else 1
        peaks = [np.zeros(plan.stored_shape, dtype=np.float32) for plan in self.plans]
        for result in _map_blocks(self._tasks(False), executor, self.workers + 1):
            assert isinstance(result, _PeakResult)
            task = result.task
            plan = self.plans[task.grid]
            s0 = task.rows[0] // plan.factor
            s1 = s0 + result.peak.shape[0]
            grid = peaks[task.grid]
            np.maximum(grid[s0:s1], result.peak, out=grid[s0:s1])
            self.cpu["range_workers"] += result.cpu
        stats = _statistics(np.concatenate([p.reshape(-1) for p in peaks]))
        del peaks
        self.vref = max(stats["p99.9"], MIN_VALUE)
        self.vclip = max(fmt.VCLIP_FACTOR * stats["max"], self.vref)
        forced = self.options.floor_decades
        self.decades = (
            float(forced)
            if forced is not None
            else fmt.effective_decades(self.vref, self.input_tolerance)
        )
        if forced is None and self.input_tolerance >= self.vref:
            self.warnings.append(
                f"The .ssi's ZFP tolerance {self.input_tolerance:.3g} m/s is not below"
                f" vref {self.vref:.3g} m/s; the companding keeps"
                f" {fmt.MIN_DECADES:g} decades."
            )
        self.stage("range")

    def _finish_stats(self) -> None:
        """Statistics of the exact per-node peaks of the main pass, and the range report."""
        if self.multi:
            self.grid_stats = [_statistics(plan.peak) for plan in self.plans]
            self.stats = _statistics(
                np.concatenate([plan.peak.reshape(-1) for plan in self.plans])
            )
        else:
            self.stats = _statistics(self.peak)
        self.surface_stats = _statistics(self.surface_peak)
        vref = max(self.stats["p99.9"], MIN_VALUE)
        self.range_info = {
            "method": "exact" if self.range_stride == 1 else "sampled",
            "time_block_stride": self.range_stride,
            "vref_exact": vref,
            "vclip_exact": max(fmt.VCLIP_FACTOR * self.stats["max"], vref),
            "clipped": self.clipped,
        }
        if self.stats["max"] <= 0:
            self.warnings.append(
                "The wavefield is all zero; the companding is arbitrary."
            )

    # --- main pass -----------------------------------------------------------

    def _main_pass(self, file: h5py.File, executor: cf.Executor | None) -> None:
        """Create the coded time series and fill them block by block."""
        nt = self.header.shape[0]
        ni, nj, _ = self.source_grid.shape
        self.n_stored = len(self.layout.stored_frames(nt))
        for plan in self.plans:
            plan.peak = np.zeros(plan.stored_shape, dtype=np.float32)
        self.peak = self.plans[0].peak
        self.surface_peak = np.zeros(self.grid.shape[:2], dtype=np.float32)
        self.frame_max = np.zeros(self.n_stored, dtype=np.float32)
        self.clipped = 0
        self.check = _QuantityCheck((ni, nj), self.source_dt)
        ncomp = 1 if self.mode == "mag" else 3
        self.samples = (
            None
            if self.sample_nodes is None
            else np.zeros((nt, len(self.sample_nodes), ncomp), dtype=np.float32)
        )
        splits = {rows: self._sample_split(rows) for rows in self.slabs}
        self.coded: dict[str, tuple[h5py.Dataset, bool]] = {}
        volumes: dict[int, list[h5py.Dataset | None]] = {}
        surfaces: list[h5py.Dataset] = []
        for plan in self.plans:
            layout = plan.layout
            volumes[plan.position] = []
            for level, factors in enumerate(layout.factors):
                ni_l, nj_l, nkv = layout.volume_shape(level)
                if level < layout.volume_finest_level and not (
                    level == 0 and plan.slab_nk
                ):
                    volumes[plan.position].append(None)
                else:
                    path = plan.path(fmt.VOLUME, level=level, field="mag")
                    attrs = lay.coded_attrs(
                        self.vref,
                        self.vclip,
                        self.codecs["volume"],
                        factors,
                        self.decades,
                        self.code_step,
                    )
                    volume = _write_coded(
                        file,
                        path,
                        (self.n_stored, ni_l, nj_l, nkv),
                        fmt.VOLUME_CHUNK,
                        attrs,
                    )
                    volumes[plan.position].append(volume)
                    self.coded[path] = (volume, True)
                if plan.position:
                    continue
                path = fmt.SURFACE.format(level=level, field="mag")
                attrs = lay.coded_attrs(
                    self.vref,
                    self.vclip,
                    self.codecs["surface"],
                    (factors[0], factors[1], 1),
                    self.decades,
                    self.code_step,
                )
                surfaces.append(
                    _write_coded(
                        file,
                        path,
                        (self.n_stored, ni_l, nj_l),
                        fmt.SURFACE_CHUNK,
                        attrs,
                    )
                )
                self.coded[path] = (surfaces[-1], True)

        buffers: dict[
            tuple[int, int, int], tuple[list[NDArray[np.uint8]], set[int]]
        ] = {}
        for result in _map_blocks(self._tasks(True), executor, self.workers + 1):
            assert isinstance(result, _CodeResult)
            task = result.task
            plan = self.plans[task.grid]
            layout = plan.layout
            grid_volumes = volumes[plan.position]
            i0 = task.rows[0] // plan.factor
            first = result.first
            count = next(v for v in result.volume if v is not None).shape[0]
            self._accumulate(result, plan, i0, splits)
            level0, block0 = grid_volumes[0], result.volume[0]
            if level0 is not None and block0 is not None:
                level0[first : first + count, i0 : i0 + block0.shape[1]] = block0
            # Coarser volume levels and every surface level, buffered per time
            # block; the predictor is applied here where the worker could not.
            parts = [
                (
                    volume,
                    layout.factors[level],
                    result.volume[level],
                    None
                    if task.predict_volume[level]
                    else (fmt.VOLUME_CHUNK[1:], self.codecs["volume"]),
                )
                for level in range(1, layout.levels)
                if (volume := grid_volumes[level]) is not None
            ] + [
                (
                    surfaces[level],
                    layout.factors[level],
                    result.surface[level],
                    None
                    if task.predict_surface[level]
                    else (fmt.SURFACE_CHUNK[1:], self.codecs["surface"]),
                )
                for level in range(len(result.surface))
            ]
            key = (plan.position, first, count)
            if key not in buffers:
                held = [
                    np.zeros((count, *ds.shape[1:]), dtype=np.uint8)
                    for ds, _, _, _ in parts
                ]
                buffers[key] = (held, set())
            held, seen = buffers[key]
            for n, (_, factors, values, _) in enumerate(parts):
                assert values is not None
                r0 = i0 // factors[0]
                held[n][:, r0 : r0 + values.shape[1]] = values
            seen.add(i0)
            if len(seen) == len(plan.slabs):
                for (dataset, _, _, later), values in zip(parts, held, strict=True):
                    if later is not None:
                        values = lay.predict(values, *later)
                    dataset[first : first + count] = values
                del buffers[key]
            self.cpu["main_pass_workers"] += result.cpu
        if buffers:  # pragma: no cover (every block has every slab)
            raise PrepareError("Internal error: incomplete time blocks.")
        self._finish_stats()
        self.stage("main_pass")

    def _accumulate(
        self,
        result: _CodeResult,
        plan: _GridPlan,
        i0: int,
        splits: Mapping[tuple[int, int], tuple[NDArray, NDArray] | None],
    ) -> None:
        """Fold a block's peaks, frame maxima, V1 vectors, samples and clip count in."""
        task = result.task
        assert result.peak is not None and result.frame_max is not None
        s1 = i0 + result.peak.shape[0]
        np.maximum(plan.peak[i0:s1], result.peak, out=plan.peak[i0:s1])
        f1 = result.first + result.frame_max.shape[0]
        np.maximum(
            self.frame_max[result.first : f1],
            result.frame_max,
            out=self.frame_max[result.first : f1],
        )
        self.clipped += result.clipped
        if not task.surface:
            return
        if result.surface_peak is not None:
            np.maximum(
                self.surface_peak[i0:s1],
                result.surface_peak,
                out=self.surface_peak[i0:s1],
            )
        (t0, t1), rows = task.frames, task.rows
        if result.surface_vectors is not None:
            self.check.add(rows, t0, result.surface_vectors)
        split = splits.get(rows)
        if (
            self.samples is not None
            and split is not None
            and result.samples is not None
        ):
            self.samples[t0:t1, split[0]] = result.samples

    # --- static products -----------------------------------------------------

    def _static_products(
        self, file: h5py.File, material_dir: Path | None, rupture_fields: Path | None
    ) -> None:
        """Peaks, statistics, display, material, rupture, grid, chunk tables, root attributes."""
        case, layout = self.case, self.layout
        nt = self.header.shape[0]
        stored = layout.stored_frames(nt)
        decades = self.decades

        # Peaks: the volume peak at the volume's finest level (§31), the surface's at 0.
        for plan in self.plans:
            first_volume = plan.layout.volume_finest_level
            peak = _to_level(plan.peak, plan.layout, first_volume)
            codec = self.codecs["peak"]
            attrs = lay.coded_attrs(
                self.vref,
                self.vclip,
                codec,
                plan.layout.factors[first_volume],
                decades,
            )
            path = plan.path(fmt.PEAK, field="mag")
            dataset = _write_coded(file, path, peak.shape, fmt.PEAK_CHUNK, attrs)
            dataset[...] = stored_bytes(
                _compand_frames(peak, self.vref, self.vclip, decades),
                fmt.PEAK_CHUNK,
                codec,
            )
            del peak
            self.coded[path] = (dataset, False)
            if plan.slab_nk:
                peak = plan.peak[..., : plan.slab_nk]
                attrs = lay.coded_attrs(
                    self.vref,
                    self.vclip,
                    codec,
                    plan.layout.factors[0],
                    decades,
                )
                path = plan.path(fmt.PEAK_LEVEL0, field="mag")
                dataset = _write_coded(file, path, peak.shape, fmt.PEAK_CHUNK, attrs)
                dataset[...] = stored_bytes(
                    _compand_frames(peak, self.vref, self.vclip, decades),
                    fmt.PEAK_CHUNK,
                    codec,
                )
                self.coded[path] = (dataset, False)
        codec = self.codecs["surface_peak"]
        attrs = lay.coded_attrs(self.vref, self.vclip, codec, (1, 1, 1), decades)
        path = fmt.SURFACE_PEAK.format(field="mag")
        dataset = _write_coded(
            file, path, self.surface_peak.shape, fmt.SURFACE_PEAK_CHUNK, attrs
        )
        dataset[...] = stored_bytes(
            fmt.compand(self.surface_peak, self.vref, self.vclip, decades),
            fmt.SURFACE_PEAK_CHUNK,
            codec,
        )
        self.coded[path] = (dataset, False)

        # Statistics and display.
        group = file.require_group(fmt.STATS)
        for statistic, value in self.stats.items():
            group.attrs[fmt.STATS_KEY.format(measure="mag", statistic=statistic)] = (
                value
            )
        for statistic, value in self.surface_stats.items():
            key = fmt.SURFACE_STATS_KEY.format(measure="mag", statistic=statistic)
            group.attrs[key] = value
        _static(file, fmt.FRAME_MAX, self._stored_frame_max(), fmt.UNITS_VELOCITY)
        display = file.require_group(fmt.DISPLAY)
        for kind in fmt.STORED_DISPLAY_KINDS:
            display.attrs[fmt.DISPLAY_KEY.format(kind=kind)] = max(
                self.stats["p99.9"], MIN_VALUE
            )
            display.attrs[fmt.SURFACE_DISPLAY_KEY.format(kind=kind)] = max(
                self.surface_stats["p99.9"], MIN_VALUE
            )
        for name in fmt.LUT_NAMES:
            _static(
                file,
                fmt.LUT.format(name=name),
                colour.LUTS[name],
                fmt.UNITS_DIMENSIONLESS,
            )
        times = (stored + 1) * self.source_dt
        _static(file, fmt.TIME_FRAME_S, times, fmt.UNITS_SECONDS)
        self.stage("peaks_stats")

        # Material, rupture, V1 and f_max.
        directory = material_dir or case.output_dir
        if self.multi:
            rigidity = None
            if directory.is_dir():
                materials = _grid_materials(directory, self.plans, self.warnings)
                _write_grid_vs_codes(
                    file, materials, self.plans, self.warnings, self.vs_codecs
                )
                del materials
                _, rigidity = _material(directory, self.source_grid, [])
        else:
            material, rigidity = (
                _material(directory, self.source_grid, self.warnings)
                if directory.is_dir()
                else ({}, None)
            )
            if self.options.volume_finest_level > 0:
                _write_vs_codes(
                    file,
                    material,
                    layout,
                    self.factor,
                    self.plans[0].slab_nk,
                    self.vs_codecs,
                )
            else:
                _write_material(file, material, layout, self.factor)
            del material
        self.rupture_info = None
        source_end = 0.0
        if rupture_fields is not None:
            self.rupture_info = _write_rupture(
                file,
                Path(rupture_fields),
                case,
                self.source_dt,
                rigidity,
                self.warnings,
            )
            source_end = self.rupture_info[2]
        self.stage("rupture_material")
        quantity_check = self._quantity_check(
            source_end, float(times[-1]) if len(times) else 0.0
        )
        if case.prefilter is not None:
            self.f_max, f_source = case.prefilter.fc2_hz, "prefilter"
        else:
            assert self.samples is not None
            self.f_max, f_source = (
                _spectral_f_max(self.samples, self.source_dt),
                "spectrum",
            )
        if self.f_max * self.source_dt > F_MAX_WARN:
            self.warnings.append(
                f"f_max x frame interval = {self.f_max * self.source_dt:.3f}"
                f" > {F_MAX_WARN}: frames undersample the wavefield."
            )

        # Curvilinear grid.
        if self.z_coordinates is not None:
            z = self.plans[0].level0_z(self.z_coordinates)
            _static(
                file,
                fmt.GRID_SURFACE_ELEVATION_M,
                (-z[..., 0]).astype("<f4"),
                fmt.UNITS_METRES,
            )
            _static(
                file,
                fmt.GRID_LAYER_DEPTH_M,
                layer_depths(z).astype("<f4"),
                fmt.UNITS_METRES,
            )
            _static(
                file,
                fmt.GRID_LAYER_WEIGHT,
                _layer_weight(z).astype("<f4"),
                fmt.UNITS_DIMENSIONLESS,
            )

        if self.multi:
            self._grid_groups(file)

        # Chunk tables and root attributes.
        coded_bytes = 0
        for path, (dataset, time_axis) in self.coded.items():
            table = lay.build_chunk_table(dataset, time_axis=time_axis)
            out = file.create_dataset(lay.chunk_table_path(path), data=table)
            out.attrs[fmt.ATTR_UNITS] = fmt.UNITS_BYTES
            coded_bytes += dataset.id.get_storage_size()
        ncomp = 1 if self.mode == "mag" else 3
        self.raw_input = sum(
            nt * ncomp * math.prod(plan.source.nodes) * 4 for plan in self.plans
        )
        self.ratio = self.raw_input / max(coded_bytes, 1)
        self._root_attrs(file, quantity_check, f_source, rupture_fields)
        self.by_group = group_sizes(file)
        self.stage("static_products")

    def _grid_groups(self, file: h5py.File) -> None:
        """The ``/grids/{n}`` attributes, statistics and curvilinear fits (§32)."""
        for plan, stats in zip(self.plans, self.grid_stats, strict=True):
            group = file.require_group(fmt.GRIDS_GROUP.format(grid=plan.position))
            source = plan.source
            attrs = group.attrs
            attrs[fmt.ATTR_SW4_GRID_INDEX] = int(
                -1 if source.sw4_index is None else source.sw4_index
            )
            attrs[fmt.ATTR_H_M] = float(plan.h_m)
            attrs[fmt.ATTR_SOURCE_H_M] = float(source.h_m)
            attrs[fmt.ATTR_SOURCE_FACTORS] = np.full(3, plan.factor, np.int64)
            attrs[fmt.ATTR_SHAPE] = np.asarray(plan.stored_shape, np.int64)
            attrs[fmt.ATTR_ORIGIN_M] = np.asarray(plan.origin_m, float)
            attrs[fmt.ATTR_CURVILINEAR] = np.bool_(source.curvilinear)
            attrs[fmt.ATTR_LEVELS] = plan.layout.levels
            attrs[fmt.ATTR_VOLUME_FINEST_LEVEL] = int(plan.layout.volume_finest_level)
            attrs[fmt.ATTR_LAYOUT] = plan.layout.to_json()
            i0, j0, k0 = source.index_start
            attrs[fmt.ATTR_SOURCE_INDEX_START] = np.asarray(
                [i0, j0, k0 + plan.k_drop * plan.factor], np.int64
            )
            attrs[fmt.ATTR_SOURCE_K_DROPPED] = int(plan.k_drop)
            attrs[fmt.ATTR_DEPTH_TOP_M] = float(plan.depth_top_m)
            attrs[fmt.ATTR_DEPTH_BOTTOM_M] = float(plan.depth_bottom_m)
            attrs[fmt.ATTR_INPUT_TOLERANCE] = float(plan.tolerance)
            if plan.slab_nk:
                attrs[fmt.ATTR_LEVEL0_NK] = int(plan.slab_nk)
                attrs[fmt.ATTR_SLAB_DEPTH_M] = float(plan.slab_depth_m)
            for statistic, value in stats.items():
                attrs[fmt.STATS_KEY.format(measure="mag", statistic=statistic)] = value
            if not source.curvilinear:
                z_first = plan.origin_m[2]
                attrs[fmt.ATTR_Z_FIRST_M] = float(z_first)
                attrs[fmt.ATTR_Z_LAST_M] = float(
                    z_first + (plan.stored_shape[2] - 1) * plan.h_m
                )
                continue
            z_source = (
                self.z_coordinates
                if plan.position == 0
                else self.lower_z[plan.position]
            )
            assert z_source is not None
            z = plan.level0_z(z_source)
            z_source = z_source[..., plan.k_drop * plan.factor :]
            surface = -z[..., 0]
            weight = _layer_weight(z)
            _, _, error = _layer_fit(z, surface, weight)
            if plan.position == 0:
                attrs[fmt.ATTR_SURFACE_ELEVATION] = fmt.GRID_SURFACE_ELEVATION_M
            else:
                path = fmt.GRIDS_SURFACE_ELEVATION_M.format(grid=plan.position)
                _static(file, path, surface.astype("<f4"), fmt.UNITS_METRES)
                attrs[fmt.ATTR_SURFACE_ELEVATION] = path
                assert self.z_coordinates is not None
                attrs[fmt.ATTR_TOP_SURFACE_FIT_ERROR_M] = _top_surface_error(
                    z_source, source, self.z_coordinates, self.plans[0].source
                )
            attrs[fmt.ATTR_LAYER_FIT_ERROR_M] = float(error)
            _static(
                file,
                fmt.GRIDS_LAYER_DEPTH_M.format(grid=plan.position),
                layer_depths(z).astype("<f4"),
                fmt.UNITS_METRES,
            )
            _static(
                file,
                fmt.GRIDS_LAYER_WEIGHT.format(grid=plan.position),
                weight.astype("<f4"),
                fmt.UNITS_DIMENSIONLESS,
            )

    def _quantity_check(self, source_end: float, t_last: float) -> dict[str, Any]:
        """Run V1 and return the root attribute's object."""
        result: dict[str, Any] = {
            "declared": Quantity.VELOCITY.value,
            "source_end_s": source_end,
        }
        self.numbers: dict[str, float] = {}
        if self.mode == "mag":
            return result | {"verdict": "skipped"}
        tail = t_last - source_end
        if tail < self.options.quantity_check_tail_s:
            self.warnings.append(
                f"V1 skipped: {tail:.1f} s of record after the source ends, fewer than"
                f" {self.options.quantity_check_tail_s} s."
            )
            return result | {"verdict": "skipped"}
        self.numbers = self.check.result()
        verdict = _verdict(self.numbers)
        result |= self.numbers | {"verdict": verdict}
        if verdict == Quantity.DISPLACEMENT.value:
            message = (
                f"V1: the .ssi behaves as displacement (median r_end"
                f" {self.numbers['median_r_end']:.3f}, r_int"
                f" {self.numbers['median_r_int']:.3f}), but is declared velocity."
            )
            if not self.options.force:
                raise QuantityCheckError(message + " Pass force to override.")
            self.warnings.append(message)
        elif verdict == "inconclusive":
            self.warnings.append(f"V1 is inconclusive: {self.numbers}.")
        return result

    def _root_attrs(
        self,
        file: h5py.File,
        quantity_check: Mapping[str, Any],
        f_source: str,
        rupture_fields: Path | None,
    ) -> None:
        """Write every root attribute."""
        case, layout, header = self.case, self.layout, self.header
        root = file.attrs
        root[fmt.ATTR_FORMAT_VERSION] = (
            fmt.FORMAT_VERSION if self.multi else fmt.FORMAT_VERSION_SINGLE_GRID
        )
        root[fmt.ATTR_CREATED_BY] = f"sim_vis_3d {_version()} prepare"
        root[fmt.ATTR_CREATED_UTC] = datetime.datetime.now(datetime.UTC).isoformat()
        root[fmt.ATTR_SOURCE_SSI] = str(self.ssi.resolve())
        root[fmt.ATTR_SOURCE_INPUT] = str(case.input_path.resolve())
        root[fmt.ATTR_SOURCE_FIELDS] = (
            str(Path(rupture_fields).resolve()) if rupture_fields else ""
        )
        root[fmt.ATTR_SSI_HEADER_SHA256] = _header_digest(self.ssi, self.digest_paths)
        root[fmt.ATTR_H_M] = float(self.grid.h_m)
        root[fmt.ATTR_SOURCE_H_M] = float(self.source_grid.h_m)
        root[fmt.ATTR_SOURCE_FACTORS] = np.full(3, self.factor, np.int64)
        root[fmt.ATTR_ORIGIN_M] = np.asarray(self.grid.origin_m, float)
        root[fmt.ATTR_SHAPE] = np.asarray(self.grid.shape, np.int64)
        root[fmt.ATTR_LEVELS] = layout.levels
        root[fmt.ATTR_VOLUME_FINEST_LEVEL] = int(layout.volume_finest_level)
        root[fmt.ATTR_AZIMUTH_DEG] = float(case.georef.azimuth_deg)
        root[fmt.ATTR_LON_LAT_ORIGIN] = np.asarray(
            [case.georef.lon, case.georef.lat], float
        )
        root[fmt.ATTR_PROJECTION] = case.georef.projection
        root[fmt.ATTR_DUMP_INTERVAL] = int(self.spec.dump_interval)
        root[fmt.ATTR_SOLVER_DT_S] = float(header.solver_dt_s)
        root[fmt.ATTR_TIME_STRIDE] = int(layout.time_stride)
        root[fmt.ATTR_TIME_AGGREGATE] = layout.time_aggregate
        root[fmt.ATTR_INPUT_TOLERANCE] = float(self.input_tolerance)
        root[fmt.ATTR_FRAME_DT_S] = float(self.source_dt * layout.time_stride)
        root[fmt.ATTR_CURVILINEAR] = np.bool_(self.z_coordinates is not None)
        root[fmt.ATTR_F_MAX_HZ] = float(self.f_max)
        root[fmt.ATTR_F_MAX_SOURCE] = f_source
        root[fmt.ATTR_QUANTITY_CHECK] = json.dumps(quantity_check)
        root[fmt.ATTR_WORLD_FRAME] = fmt.WORLD_FRAME
        root[fmt.ATTR_LAYOUT] = layout.to_json()
        root[fmt.ATTR_PREPARE_OPTIONS] = json.dumps(
            dataclasses.asdict(self.options), default=str, sort_keys=True
        )
        root[fmt.ATTR_COMPRESSION_RATIO] = float(self.ratio)
        if self.plans[0].slab_nk:
            root[fmt.ATTR_LEVEL0_NK] = int(self.plans[0].slab_nk)
            root[fmt.ATTR_SLAB_DEPTH_M] = float(self.plans[0].slab_depth_m)
        if self.multi:
            root[fmt.ATTR_GRID_COUNT] = len(self.plans)
            root[fmt.ATTR_INTERFACE_LAYER] = fmt.INTERFACE_LAYER_UPPER

    # --- verification and report ------------------------------------------------

    def _stored_frame_max(self) -> NDArray[np.float32]:
        """Maximum of each stored frame's level-0 volume (top grid; every grid's
        maximum for a multi-grid store)."""
        return self.frame_max

    def _verify(self) -> None:
        """Recompute the strongest stored frame's codes; check chunk tables and schema."""
        from sim_vis_3d.store.viewstore import ViewStore

        layout = self.layout
        nt = self.header.shape[0]
        n = int(np.argmax(self._stored_frame_max()))
        table = fmt.code_table(self.code_step)
        start = int(layout.window_starts(nt)[n])
        stop = int(layout.stored_frames(nt)[n]) + 1
        with ViewStore(self.temp) as store:
            for plan in self.plans:
                with SsiFile(self.ssi, chunk_cache_mb=0) as ssi:
                    comps = ssi.read_data(slice(start, stop), grid=plan.position)
                mag, top = stored_magnitude(
                    comps, plan.layout, plan.factor, plan.k_drop
                )
                expected_volume, expected_surface = encode_levels(
                    mag,
                    plan.layout,
                    self.vref,
                    self.vclip,
                    top,
                    self.decades,
                    plan.position == 0,
                    plan.slab_nk,
                )
                grid = plan.position if self.multi else None
                for level in range(plan.layout.levels):
                    stored = expected_volume[level]
                    path = plan.path(fmt.VOLUME, level=level, field="mag")
                    if (stored is None) != (path not in store.coded_paths()):
                        raise PrepareError(f"Verification failed: {path} presence.")
                    if stored is not None and not np.array_equal(
                        store.volume_codes(n, level, grid=grid),
                        table[fmt.quantise_codes(stored[0], self.code_step)],
                    ):
                        raise PrepareError(
                            f"Verification failed: {path} frame {n} differs from the"
                            " .ssi's codes."
                        )
                    if plan.position == 0 and not np.array_equal(
                        store.surface_codes(slice(n, n + 1), level)[0],
                        table[
                            fmt.quantise_codes(
                                expected_surface[level][0], self.code_step
                            )
                        ],
                    ):
                        raise PrepareError(
                            f"Verification failed: surface level {level} frame {n}."
                        )
            problems = store.check_chunk_tables(samples=32)
        if problems:
            raise PrepareError(
                "Chunk tables disagree with HDF5: " + "; ".join(problems)
            )
        problems = validate_store(self.temp)
        if problems:
            raise PrepareError(
                "The store fails its schema: " + "; ".join(problems[:10])
            )

    def _report(self) -> PrepareReport:
        """The report of a finished run."""
        self.cpu["main"] = time.process_time() - self.cpu_started
        total_cpu = sum(self.cpu.values())
        info = self.rupture_info
        return PrepareReport(
            output=self.out,
            seconds=time.perf_counter() - self.started,
            bytes_written=self.out.stat().st_size,
            compression_ratio=self.ratio,
            f_max_hz=float(self.f_max),
            quantity_check=self.numbers,
            m0_generator_nm=None if info is None else info[0],
            m0_sw4_nm=None if info is None else info[1],
            warnings=tuple(self.warnings),
            preset=self.layout.preset,
            levels=self.layout.levels,
            volume_finest_level=self.layout.volume_finest_level,
            vref=self.vref,
            vclip=self.vclip,
            decades=self.decades,
            floor=self.vref * 10.0**-self.decades,
            input_tolerance=self.input_tolerance,
            raw_input_bytes=self.raw_input,
            bytes_by_group=self.by_group,
            stage_seconds=dict(self.stages),
            cpu_seconds=dict(self.cpu),
            workers=self.workers,
            rows_per_block=self.rows,
            mb_raw_per_cpu_s=self.raw_input / 1e6 / total_cpu
            if total_cpu > 0
            else math.nan,
            code_step=self.code_step,
            codecs=dict(self.codecs),
            range=dict(self.range_info),
        )


def report_json(report: PrepareReport) -> str:
    """A report as indented JSON.

    Parameters
    ----------
    report : PrepareReport
        The report.

    Returns
    -------
    str
        JSON text.
    """
    return json.dumps(dataclasses.asdict(report), default=str, indent=2)
