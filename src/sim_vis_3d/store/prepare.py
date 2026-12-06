"""``prepare``: convert one SW4 run into a display store (DESIGN.md section 5).

Every grid of the ``.ssi`` becomes a ``/grids/{n}`` group with its own
decimation, pyramid, slab and volume finest level; a lower grid's copy of
each interface layer is dropped. A range pass over sampled time blocks sets the
companding (vref, vclip, floor); one streaming main pass then codes every
stored frame. Blocks are SW4's time chunk times a slab of i rows, all j and k,
read by worker processes with at most ``workers + 1`` in flight, so memory
depends on the cross-section, not the frame count. The store is written to a
temporary file, verified, fsynced and renamed; any error or SIGTERM removes it.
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
from collections import Counter, defaultdict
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
from sim_vis_3d.store.verify import verify_store
from sim_vis_3d.sw4.case import Sw4Case, read_case
from sim_vis_3d.sw4.ssi import HEADER_DATASETS, SsiFile, SsiGrid
from sim_vis_3d.sw4.volimage import VolimagePatch, read_volimage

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
"""The range estimate samples time blocks only when it gets at least this many."""

AZIMUTH_TOLERANCE_DEG: Final = 1e-4
"""Largest difference between the ``.ssi``'s float32 azimuth and the input's."""

MATERIAL_MODES: Final = {"vs": "s", "vp": "p", "rho": "rho"}
"""SW4 volimage mode of each material property."""

VOLUME_FINEST_LEVEL: Final = 1
"""Finest pyramid level of the top grid's stored volume, peak and Vs (clamped
to the coarsest level; the surface always starts at level 0)."""


class PrepareError(ValueError):
    """The inputs cannot be converted (bad input or data; CLI exit code 2)."""


class PrepareInterruptedError(Exception):
    """``prepare`` received SIGTERM or SIGINT; nothing was written."""


@dataclass(frozen=True)
class PrepareOptions:
    """How `prepare` runs."""

    preset: str = lay.Preset.DEFAULT.value
    """`layout.Preset` value."""
    pyramid_max_values: int = fmt.PYRAMID_MAX_VALUES
    """The coarsest pyramid level is the first with at most this many nodes."""
    finest_spacing_m: float = 200.0
    """Finest stored spacing (m); a finer input is decimated by a power of two."""
    workers: int = 8
    """Worker processes; 0 or 1 runs everything in this process."""
    memory_gb: float = 8.0
    """Memory cap for all processes (GB); fewer workers are used if needed."""
    overwrite: bool = False
    frames_per_block: int | None = None
    """Frames per block; by default the ``.ssi``'s time chunk (10 if contiguous)."""
    slab_depth_m: float = 3000.0
    """Layers no deeper than this (m below the free surface; mean z for
    curvilinear grids) also keep level 0; 0 turns the slab off."""
    code_step: int = 3
    """`format.ATTR_CODE_STEP` of the time series (3 or 1 = lossless codes)."""
    range_block_stride: int = 8
    """Time-block stride of the range estimate (every block for a short run)."""


@dataclass(frozen=True)
class PrepareReport:
    """What `prepare` did."""

    output: Path
    seconds: float
    bytes_written: int
    compression_ratio: float  # raw float32 bytes of the .ssi over coded bytes
    f_max_hz: float
    m0_generator_nm: float | None
    m0_sw4_nm: float | None
    warnings: tuple[str, ...]
    preset: str
    levels: int  # of the top grid, as volume_finest_level
    volume_finest_level: int
    vref: float
    vclip: float
    decades: float
    input_tolerance: float  # the .ssi's ZFP tolerance (m/s; 0 if none)
    raw_input_bytes: int
    bytes_by_group: Mapping[str, int]
    stage_seconds: Mapping[str, float]
    cpu_seconds: Mapping[str, float]  # worker blocks by pass, and the main process
    workers: int
    code_step: int
    codecs: Mapping[str, str]
    # How vref and vclip were chosen, the exact values from the main pass and
    # the count of level-0 values above vclip.
    range: Mapping[str, float | int | str]
    peak_rss_bytes: int = 0

    @property
    def floor(self) -> float:
        """Companding floor vref 10^-decades (m/s)."""
        return self.vref * 10.0**-self.decades

    @property
    def mb_raw_per_cpu_s(self) -> float:
        """`raw_input_bytes` in MB over all CPU seconds."""
        total = sum(self.cpu_seconds.values())
        return self.raw_input_bytes / 1e6 / total if total > 0 else math.nan


# ==========================================================================
# Blocks
# ==========================================================================


@dataclass(frozen=True)
class _GridSpec:
    """How a worker turns blocks of one grid into stored values."""

    layout: lay.Layout
    grid: int
    factor: int
    k_drop: int
    grid_rows: int
    slab_nk: int
    predict_volume: tuple[bool, ...]
    """Per level: whether slabs are whole chunks, so the worker can predict."""
    predict_surface: tuple[bool, ...]

    @property
    def surface(self) -> bool:
        return self.grid == 0


@dataclass(frozen=True)
class _Coding:
    """The main pass's companding and code step."""

    vref: float
    vclip: float
    decades: float
    code_step: int


@dataclass(frozen=True)
class _Task:
    """One block for a worker; no `coding` for the range pass."""

    ssi: Path
    frames: tuple[int, int]
    rows: tuple[int, int]
    spec: _GridSpec
    coding: _Coding | None
    sample_local: NDArray[np.intp] | None = None
    """Slab-local flat node indices of the f_max samples."""


@dataclass
class _Result:
    """What a worker returns for one block (only `peak` from the range pass)."""

    task: _Task
    cpu: float
    peak: NDArray[np.float32]
    codes: dict[str, NDArray[np.uint8]] = field(default_factory=dict)
    """Stored bytes of the block by dataset path."""
    surface_peak: NDArray[np.float32] | None = None
    frame_max: NDArray[np.float32] | None = None
    samples: NDArray[np.float32] | None = None
    clipped: int = 0


def _stores(layout: lay.Layout, slab_nk: int, level: int) -> bool:
    """Whether a grid stores volume `level` (level 0 also over a slab)."""
    return level >= layout.volume_finest_level or (level == 0 and slab_nk > 0)


def _read_block(task: _Task) -> tuple[list[NDArray[np.float32]], int]:
    """The components of a block with its halo, and the halo rows before it."""
    (t0, t1), (i0, _) = task.frames, task.rows
    start, stop = block_halo(task.rows, task.spec.factor, task.spec.grid_rows)
    with SsiFile(task.ssi, chunk_cache_mb=0) as ssi:
        comps = ssi.read_data(slice(t0, t1), slice(start, stop), grid=task.spec.grid)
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


def _block_rows(factor: int, rows: tuple[int, int] | None) -> slice:
    """Level-0 rows of a block of ``(lead halo rows, n rows)``."""
    if rows is None:
        return slice(None)
    lead, n = rows
    return slice(lead // factor, lead // factor + -(-n // factor))


def decimated(
    mag: NDArray[np.float32],
    factor: int,
    k_drop: int = 0,
    rows: tuple[int, int] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Decimate source magnitudes to the level-0 volume and free surface.

    Parameters
    ----------
    mag : NDArray[np.float32]
        ``(nf, rows, nj, nk)`` magnitudes on the ``.ssi``'s nodes, every layer.
    factor : int
        Decimation factor (1 for none).
    k_drop : int, optional
        Stored layers dropped at the top after decimation.
    rows : tuple of int, optional
        ``(lead, n)``: `mag` has `lead` halo rows before the block's `n` rows;
        the halo feeds the filter and is cut from the result.

    Returns
    -------
    tuple[NDArray[np.float32], NDArray[np.float32]]
        The volume decimated in i, j and k, and the surface
        ``(nf, rows_0, nj_0, 1)`` decimated in i and j only.
    """
    keep = _block_rows(factor, rows)
    surface = lay.decimate(mag[..., 0:1], factor, k=False)[..., keep, :, :]
    return lay.decimate(mag, factor)[..., keep, :, k_drop:], surface


def _range_block(task: _Task) -> _Result:
    """Range-pass worker: per-node peaks of the level-0 volume over the block."""
    cpu = time.process_time()
    comps, lead = _read_block(task)
    spec = task.spec
    keep = _block_rows(spec.factor, (lead, task.rows[1] - task.rows[0]))
    mag = lay.decimate(_magnitude(comps), spec.factor)[..., keep, :, spec.k_drop :]
    return _Result(task, time.process_time() - cpu, mag.max(axis=0))


def _compand_frames(values: NDArray, coding: _Coding) -> NDArray[np.uint8]:
    """`format.compand` one index of axis 0 at a time (bounded float64 temporaries)."""
    out = np.empty(values.shape, dtype=np.uint8)
    for n in range(values.shape[0]):
        out[n] = fmt.compand(values[n], coding.vref, coding.vclip, coding.decades)
    return out


def _stored_levels(
    layout: lay.Layout, slab_nk: int, values: NDArray
) -> Iterator[tuple[int, NDArray[np.float32]]]:
    """Each stored volume level of level-0 `values`, level 0 cut to its layers."""
    for level, part in enumerate(layout.pyramid(values)):
        if _stores(layout, slab_nk, level):
            yield level, part[..., : layout.level0_nk] if level == 0 else part


def _encode_levels(
    mag: NDArray[np.float32],
    surface: NDArray[np.float32],
    spec: _GridSpec,
    coding: _Coding,
) -> tuple[dict[int, NDArray[np.uint8]], list[NDArray[np.uint8]]]:
    """Codes of every stored volume level by level, and of every surface level."""
    layout = spec.layout
    volumes = {
        level: _compand_frames(part, coding)
        for level, part in _stored_levels(layout, spec.slab_nk, mag)
    }
    surfaces = (
        [_compand_frames(s[..., 0], coding) for s in layout.pyramid(surface, k=False)]
        if spec.surface
        else []
    )
    return volumes, surfaces


def _stored_magnitude(
    comps: list[NDArray[np.float32]],
    spec: _GridSpec,
    rows: tuple[int, int] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """As `decimated`, one frame per window (its maximum), consuming `comps`."""
    mag = _magnitude(comps)
    mag = lay.window_max(mag, range(0, mag.shape[0], spec.layout.time_stride))
    return decimated(mag, spec.factor, spec.k_drop, rows)


def _stored_bytes(
    codes: NDArray[np.uint8],
    chunk: Sequence[int],
    codec: str,
    code_step: int = 1,
    predict: bool = True,
) -> NDArray[np.uint8]:
    """Bin indices of `codes`, then the predictor unless `predict` is False."""
    values = fmt.quantise_codes(codes, code_step)
    return lay.predict(values, chunk, codec) if predict else values


def _encode_block(task: _Task) -> _Result:
    """Main-pass worker: stored bytes of every level, peaks, frame maxima, samples."""
    cpu = time.process_time()
    spec, coding = task.spec, task.coding
    assert coding is not None
    comps, lead = _read_block(task)
    nf = comps[0].shape[0]
    rows = task.rows[1] - task.rows[0]
    samples = None
    if task.sample_local is not None:
        samples = np.stack(
            [
                c[:, lead : lead + rows].reshape(nf, -1)[:, task.sample_local]
                for c in comps
            ],
            axis=-1,
        )
    mag, top = _stored_magnitude(comps, spec, (lead, rows))
    del comps
    peak = mag.max(axis=0)
    frame_max = mag.reshape(mag.shape[0], -1).max(axis=1)
    clipped = int(np.count_nonzero(mag > coding.vclip))
    surface_peak = top[..., 0].max(axis=0) if spec.surface else None
    volume, surface = _encode_levels(mag, top, spec, coding)
    del mag, top
    step, volume_codec = coding.code_step, fmt.default_codec(3, coding.code_step)
    codes = {
        fmt.GRIDS_VOLUME.format(grid=spec.grid, level=level): _stored_bytes(
            c, fmt.VOLUME_CHUNK[1:], volume_codec, step, spec.predict_volume[level]
        )
        for level, c in volume.items()
    } | {
        fmt.SURFACE.format(level=level): _stored_bytes(
            c,
            fmt.SURFACE_CHUNK[1:],
            fmt.default_codec(2),
            step,
            spec.predict_surface[level],
        )
        for level, c in enumerate(surface)
    }
    return _Result(
        task,
        time.process_time() - cpu,
        peak,
        codes,
        surface_peak=surface_peak,
        frame_max=frame_max,
        samples=samples,
        clipped=clipped,
    )


def _run(task: _Task) -> _Result:
    return _range_block(task) if task.coding is None else _encode_block(task)


def _map_blocks(
    tasks: Iterator[_Task], executor: cf.Executor | None, ahead: int
) -> Iterator[_Result]:
    """Run tasks with at most `ahead` unconsumed, yielding results as they finish."""
    if executor is None:
        for task in tasks:
            _check_interrupted()
            yield _run(task)
        return
    pending: set[cf.Future[_Result]] = set()

    def first_done() -> Iterator[_Result]:
        nonlocal pending
        while True:  # wait in slices so a SIGTERM is seen while workers run
            _check_interrupted()
            done, pending = cf.wait(pending, 0.2, cf.FIRST_COMPLETED)
            if done:
                break
        for future in done:
            _check_interrupted()
            yield future.result()

    for task in tasks:
        if len(pending) >= ahead:
            yield from first_done()
        pending.add(executor.submit(_run, task))
    while pending:
        yield from first_done()


class _MemorySampler:
    """Track the peak summed RSS of this process and its children."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.peak = 0
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self) -> int:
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


_INTERRUPTED = threading.Event()
"""Set by the SIGTERM handler; `_check_interrupted` turns it into an error."""


def _check_interrupted() -> None:
    """Raise `PrepareInterruptedError` if a SIGTERM has been received."""
    if _INTERRUPTED.is_set():
        raise PrepareInterruptedError("Received SIGTERM; no store written.")


@contextlib.contextmanager
def _terminate_cleanly() -> Generator[None]:
    """Record SIGTERM for `_check_interrupted` while in the main thread.

    The handler only sets a flag: an exception raised from a signal handler is
    lost when the signal is handled inside a GC or weakref callback. A second
    SIGTERM raises directly and restores the default action, so a third kills.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, frame: object) -> None:
        if not _INTERRUPTED.is_set():
            _INTERRUPTED.set()
            return
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        raise PrepareInterruptedError(f"Received signal {signum}; no store written.")

    _INTERRUPTED.clear()
    previous = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
        _INTERRUPTED.clear()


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
                expected = math.prod(lay.level_extent(dataset.shape, dataset.chunks))
                if dataset.id.get_num_chunks() < expected:
                    incomplete.append(name)
            elif dataset.id.get_storage_size() < dataset.size * dataset.dtype.itemsize:
                incomplete.append(name)
    return incomplete


def _header_digest(ssi: Path, paths: Sequence[str]) -> str:
    """SHA-256 of the header datasets and the shapes of `paths` (one per grid)."""
    digest = hashlib.sha256()
    with h5py.File(ssi, "r") as handle:
        for name in HEADER_DATASETS:
            digest.update(np.asarray(handle[name][()], dtype="<f8").tobytes())
        for path in paths:
            digest.update(repr(handle[path].shape).encode())
    return digest.hexdigest()


_Volimages = dict[str, tuple[Path, list[VolimagePatch]]]


def _read_volimages(directory: Path) -> _Volimages:
    """The first volimage of each material property found in `directory`."""
    out: _Volimages = {}
    for name, mode in MATERIAL_MODES.items():
        found = sorted(directory.glob(f"*.{mode}.3Dimg"))
        if found:
            out[name] = (found[0], read_volimage(found[0])[1])
    return out


def _rigidity(
    volimages: _Volimages, grid: NodeGrid
) -> tuple[NDArray, NDArray, NodeGrid] | None:
    """The top patch's Vs, rho and grid (curvilinear: index space over `grid`), or None."""
    h = grid.h_m
    ni, nj, nk = grid.shape
    x0, y0, _ = grid.origin_m
    i0, j0 = round(x0 / h), round(y0 / h)
    found: dict[str, tuple[NDArray, NodeGrid]] = {}
    for name in ("vs", "rho"):
        if name not in volimages:
            return None
        top = volimages[name][1][-1]
        if not math.isclose(top.h_m, h):
            return None
        if top.z_m is None:
            top_grid = NodeGrid(h, (0.0, 0.0, top.zmin_m), top.data.shape)
            found[name] = (np.asarray(top.data, np.float32), top_grid)
            continue
        values = top.data[i0 : i0 + ni, j0 : j0 + nj, :nk]
        if values.shape != (ni, nj, nk):
            return None
        found[name] = (np.asarray(values, np.float32), grid)
    (vs, vs_grid), (rho, _) = found["vs"], found["rho"]
    return vs, rho, vs_grid


def layer_depths(z: NDArray) -> NDArray[np.float64]:
    """Compute d(k), the mean SW4 z of each layer of ``(ni, nj, nk)`` z, in float64.

    A float32 mean over ~10^5 columns of z near 9 km is off by metres.
    """
    return z.reshape(-1, z.shape[-1]).mean(axis=0, dtype=np.float64)


def block_halo(rows: tuple[int, int], factor: int, extent: int) -> tuple[int, int]:
    """Get the source rows ``[start, stop)`` a block reads for decimation by `factor`.

    The filter of `layout.decimate` reaches `factor` - 1 nodes either side; a
    whole `factor` rows of halo keeps the block on the decimation phase.
    """
    i0, i1 = rows
    if factor <= 1:
        return i0, i1
    return i0 - min(factor, i0), min(i1 + factor, extent)


# ==========================================================================
# Grid planning and per-grid static products
# ==========================================================================


def grid_volume_finest_level(requested: int, h_m: float, top_h_m: float) -> int:
    """Get the finest volume level of a grid below the top one.

    A grid whose stored spacing `h_m` is 2^m times the top grid's starts m
    levels finer than the top grid's `requested` level (never below 0), so
    every grid's volume is stored at about the top grid's ``h 2^N``.
    """
    return max(0, int(requested) - round(math.log2(h_m / top_h_m)))


def _stored_extent(
    nodes: tuple[int, int, int], factor: int, k_drop: int
) -> tuple[int, int, int]:
    """The level-0 extents of a source grid (stored node m is source node m f)."""
    ni, nj, nk = lay.level_extent(nodes, (factor,) * 3)
    return ni, nj, nk - k_drop


@dataclass
class _GridPlan:
    """How one grid of the ``.ssi`` becomes stored datasets."""

    source: SsiGrid
    k_drop: int
    """Stored layers dropped at the top (1 below the top grid: the interface)."""
    factor: int
    layout: lay.Layout
    tolerance: float
    z: NDArray | None
    """Source z of a curvilinear grid."""
    rows: int = 0
    """i rows of a block."""
    slabs: list[tuple[int, int]] = field(default_factory=list)
    peak: NDArray[np.float32] = field(init=False)
    """Level-0 per-node peak (a view of `_Prepare.peaks`)."""
    depth_top_m: float = 0.0
    depth_bottom_m: float = 0.0
    slab_nk: int = 0
    """Level-0 slab layers (0 for no slab)."""
    slab_depth_m: float = math.nan

    @property
    def position(self) -> int:
        return self.source.position

    @property
    def stored_shape(self) -> tuple[int, int, int]:
        return _stored_extent(self.source.nodes, self.factor, self.k_drop)

    @property
    def h_m(self) -> float:
        return self.source.h_m * self.factor

    @property
    def origin_m(self) -> tuple[float, float, float]:
        x, y, z = self.source.origin_m
        return x, y, z + self.k_drop * self.factor * self.source.h_m

    def stores(self, level: int) -> bool:
        return _stores(self.layout, self.slab_nk, level)

    def level0(self, values: NDArray) -> NDArray[np.float32]:
        """A source field ``(..., ni, nj, nk)`` on the stored level-0 nodes."""
        return lay.decimate(values, self.factor)[..., self.k_drop :]

    def level0_z(self) -> NDArray:
        """Source z at the stored level-0 nodes (subsampled, not filtered)."""
        assert self.z is not None
        return lay.subsample(self.z, self.factor)[..., self.k_drop :]

    def path(self, template: str, **fields: object) -> str:
        return template.format(grid=self.position, **fields)


def _grid_materials(
    directory: Path,
    volimages: _Volimages,
    plans: Sequence[_GridPlan],
    warnings: list[str],
) -> dict[int, dict[str, NDArray[np.float32]]]:
    """Material on every grid's source nodes, by grid, from SW4 grid g's patch g."""
    out: dict[int, dict[str, NDArray[np.float32]]] = {p.position: {} for p in plans}
    for name, mode in MATERIAL_MODES.items():
        if name not in volimages:
            warnings.append(
                f"No {mode} volimage in {directory}; the store has no {name}."
            )
            continue
        path, patches = volimages[name]
        for plan in plans:
            grid = plan.source
            index = len(patches) - 1 if grid.sw4_index is None else grid.sw4_index
            if not 0 <= index < len(patches):
                warnings.append(f"{path} has no patch for SW4 grid {index}.")
                continue
            patch = patches[index]
            if not math.isclose(patch.h_m, grid.h_m):
                warnings.append(
                    f"{path}'s grid {index} spacing {patch.h_m} is not {grid.h_m}."
                )
                continue
            ni, nj, nk = grid.nodes
            i0, j0 = grid.index_start[0] - 1, grid.index_start[1] - 1
            if patch.z_m is not None:
                k0 = grid.index_start[2] - 1
            else:
                k0 = round((grid.origin_m[2] - patch.zmin_m) / grid.h_m)
            values = patch.data[i0 : i0 + ni, j0 : j0 + nj, max(k0, 0) : k0 + nk]
            if k0 < 0 or values.shape != (ni, nj, nk):
                warnings.append(f"{path} does not cover grid {plan.position}.")
                continue
            out[plan.position][name] = np.ascontiguousarray(values, dtype=np.float32)
    return out


def _write_grid_vs_codes(
    file: h5py.File,
    materials: Mapping[int, Mapping[str, NDArray[np.float32]]],
    plans: Sequence[_GridPlan],
    warnings: list[str],
) -> None:
    """Write every grid's Vs code pyramid and the surface Vs, on one code range."""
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
        codec = fmt.default_codec(len(chunk_rule))
        dataset[...] = _stored_bytes(codes, chunk_rule, codec)
        dataset.attrs.update(attrs)
        dataset.attrs[fmt.ATTR_CODEC] = codec

    write(
        fmt.MATERIAL_VS_SURFACE_CODE,
        fmt.vs_encode(10.0 ** log_vs[plans[0].position][..., 0], vs_min, vs_max),
        fmt.SURFACE_PEAK_CHUNK,
    )
    for plan in plans:
        levels = _stored_levels(plan.layout, plan.slab_nk, log_vs.pop(plan.position))
        for level, part in levels:
            write(
                plan.path(fmt.GRIDS_MATERIAL_VS_CODE, level=level),
                fmt.vs_encode(10.0**part, vs_min, vs_max),
                fmt.PEAK_CHUNK,
            )


def _layer_fit(
    z: NDArray, elevation: NDArray, weight: NDArray | None = None
) -> tuple[NDArray, NDArray, float]:
    """d(k), w(k) and the largest error of the fit z = d(k) - (e - mean e) w(k) over finite e."""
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


def _layer_weight(z: NDArray) -> NDArray:
    """w(k) of the layer fit on z's own surface ``e = -z[..., 0]``."""
    return _layer_fit(z, -z[..., 0])[1]


def _top_surface_error(
    z_lower: NDArray, lower: SsiGrid, top_z: NDArray, top: SsiGrid
) -> float:
    """Error of a lower curvilinear grid's layer fit on the top grid's surface (NaN if off-node)."""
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
    return dataset


def _statistics(values: NDArray) -> dict[str, float]:
    """p50, p99, p99.9 and max over nodes."""
    p50, p99, p999 = np.percentile(values, [50, 99, fmt.VREF_PERCENTILE])
    return {
        "p50": float(p50),
        "p99": float(p99),
        "p99.9": float(p999),
        "max": float(values.max()),
    }


def _companding(stats: Mapping[str, float]) -> tuple[float, float]:
    """vref and vclip of peak statistics."""
    vref = max(stats["p99.9"], MIN_VALUE)
    return vref, max(fmt.VCLIP_FACTOR * stats["max"], vref)


def _fold_max(into: NDArray, values: NDArray, start: int) -> None:
    """Raise ``into[start : start + len(values)]`` to `values` where larger."""
    part = into[start : start + values.shape[0]]
    np.maximum(part, values, out=part)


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
        for template, values, units in (
            (fmt.ISOCHRONE_LEVEL_S, np.asarray(level_s, "<f8"), fmt.UNITS_SECONDS),
            (fmt.ISOCHRONE_POLYLINES, polylines, fmt.UNITS_KM),
            (fmt.ISOCHRONE_OFFSETS, offsets.astype("<u4"), fmt.UNITS_DIMENSIONLESS),
        ):
            _static(file, template.format(segment=name), values, units)
    for path, values, units in (
        (fmt.RUPTURE_SLIP_TIME_S, products.slip_time_s, fmt.UNITS_SECONDS),
        (fmt.MOMENT_RATE_TIME_S, products.moment_time_s, fmt.UNITS_SECONDS),
        (fmt.MOMENT_RATE, products.moment_rate, fmt.UNITS_MOMENT_RATE),
    ):
        _static(file, path, np.asarray(values, "<f8"), units)
    return (
        float(products.m0_nm["generator"]),
        None if m0_sw4 is None else float(m0_sw4),
        rp.pulse_end_s(rupture),
    )


def _write_coded(
    file: h5py.File,
    path: str,
    shape: Sequence[int],
    chunk_rule: Sequence[int],
    attrs: Mapping[str, Any],
) -> h5py.Dataset:
    """Create a coded dataset (`layout.coded_kwargs`) with its attributes."""
    dataset = file.create_dataset(path, **lay.coded_kwargs(shape, chunk_rule))
    dataset.attrs.update(attrs)
    return dataset


def group_sizes(file: h5py.File) -> dict[str, int]:
    """Sum the stored bytes of the datasets under each top-level group (``/index`` too)."""
    sizes: dict[str, int] = defaultdict(int)

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset):
            sizes["/" + name.split("/", 1)[0]] += obj.id.get_storage_size()

    file.visititems(visit)
    return dict(sorted(sizes.items()))


def grid_sizes(file: h5py.File) -> dict[int, int]:
    """Sum the stored bytes under ``/grids/{n}`` and ``/index/grids/{n}`` by grid."""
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
    with contextlib.suppress(OSError):
        handle = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


def _version() -> str:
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
        Directory of the material volimages; by default SW4's output directory.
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
        if options.code_step not in fmt.CODE_STEPS:
            raise PrepareError(
                f"code_step must be one of {fmt.CODE_STEPS}, not {options.code_step!r}."
            )
        if options.range_block_stride < 1:
            raise PrepareError("range_block_stride must be at least 1.")
        self.code_step = int(options.code_step)
        self.case = read_case(sw4_input)
        self._inputs()

    @property
    def top(self) -> _GridPlan:
        return self.plans[0]

    def stage(self, name: str) -> None:
        """Close a stage of the wall-time report."""
        now = time.perf_counter()
        self.stages[name] = self.stages.get(name, 0.0) + now - self._clock
        self._clock = now

    def _inputs(self) -> None:
        """Read and check the ``.ssi`` header against the input file; plan the blocks."""
        case, ssi = self.case, self.ssi
        try:
            self.spec = case.ssi_spec_for(ssi)
            with SsiFile(ssi, chunk_cache_mb=0) as handle:
                header = handle.header
                sources = handle.grids
                z = [handle.z_coordinates(g.position) for g in sources]
                self.data_paths = [
                    path for g in sources for path in handle.data_paths(g.position)
                ]
                self.digest_paths = [handle.data_paths(g.position)[0] for g in sources]
                tolerances = [handle.input_tolerance(g.position) for g in sources]
        except (OSError, ValueError) as error:
            raise PrepareError(f"Cannot read {ssi}: {error}") from error
        self.header = header
        nt = header.shape[0]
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
            raise PrepareError(f"{ssi} looks truncated: {'; '.join(truncated)}.")
        quantity = case.ssi_quantity()
        if quantity is None:
            raise PrepareError(
                f"Cannot tell what {ssi} holds from a {case.source_kind} source."
            )
        if quantity is not Quantity.VELOCITY:
            raise PrepareError(
                "The .ssi holds displacement; only velocity .ssi are supported."
            )
        self.source_dt = self.spec.dump_interval * header.solver_dt_s
        self.ncomp = 1 if header.mode == "mag" else 3
        self.plans: list[_GridPlan] = []
        for source, tolerance, z_source in zip(sources, tolerances, z, strict=True):
            self.plans.append(self._plan_grid(source, tolerance, z_source))
        self._depth_bounds()
        for plan in self.plans:
            self._plan_slab(plan)
        top = self.top
        self.input_tolerance = max(p.tolerance for p in self.plans)
        self.raw_input = sum(
            nt * self.ncomp * math.prod(p.source.nodes) * 4 for p in self.plans
        )
        self.grid = NodeGrid(
            h_m=header.h_m * top.factor,
            origin_m=header.origin_m,
            shape=top.stored_shape,
        )
        if top.z is not None:
            self.warnings.append(
                "Curvilinear top grid: stored in index space with the nominal spacing."
            )
        if header.mode == "mag":
            self.warnings.append(
                "The .ssi holds |u| only (mode=mag): the spectral f_max, if used,"
                " is that of |u|."
            )
        self._plan_blocks(nt)
        self.specs = [self._grid_spec(plan) for plan in self.plans]
        self._plan_samples()
        self.stage("inputs")

    def _plan_grid(
        self, source: SsiGrid, tolerance: float, z: NDArray | None
    ) -> _GridPlan:
        """A grid's decimation and layout; below the top, no finer than its volume."""
        options = self.options
        k_drop = 1 if source.position > 0 else 0
        factor = lay.source_factor(source.h_m, options.finest_spacing_m)
        stored_shape = _stored_extent(source.nodes, factor, k_drop)
        if stored_shape[2] < 1:
            raise PrepareError(
                f"Grid {source.position} of {self.ssi} has no layer below its interface."
            )
        requested = VOLUME_FINEST_LEVEL
        if source.position > 0:
            requested = grid_volume_finest_level(
                self.top.layout.volume_finest_level, source.h_m * factor, self.top.h_m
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
                f" at level {layout.volume_finest_level}, not {VOLUME_FINEST_LEVEL}."
            )
        if factor > 1:
            self.warnings.append(
                f"Grid {source.position} spacing {source.h_m} m is finer than {options.finest_spacing_m} m:"
                f" level 0 is decimated by {factor} ({source.h_m * factor} m)."
            )
        return _GridPlan(source, k_drop, factor, layout, tolerance, z)

    def _plan_blocks(self, nt: int) -> None:
        """SW4's time chunk (whole windows) x i-row slabs, and the workers memory allows."""
        options, top = self.options, self.top
        chunks = self.header.chunks
        frames = options.frames_per_block or (chunks[0] if chunks else 10)
        stride = top.layout.time_stride
        frames = stride * -(-frames // stride)
        per_worker = 0
        main = WORKER_OVERHEAD_BYTES
        for plan in self.plans:
            gi, gj, gk = plan.source.nodes
            base = max(fmt.VOLUME_CHUNK[1], plan.layout.factors[-1][0]) * plan.factor
            width = plan.source.chunks[1] if plan.source.chunks else base
            plan.rows = min(gi, base * max(1, -(-width // base)))
            plan.slabs = [(i, min(i + plan.rows, gi)) for i in range(0, gi, plan.rows)]
            per_worker = max(
                per_worker,
                BLOCK_MEMORY_FACTOR * frames * plan.rows * gj * gk * 4
                + WORKER_OVERHEAD_BYTES,
            )
            main += 6 * gi * gj * gk + 2 * frames * gi * gj * gk // 4
        self.time_blocks = [(t, min(t + frames, nt)) for t in range(0, nt, frames)]
        budget = options.memory_gb * 1e9 - main
        if budget < per_worker:
            raise PrepareError(
                f"A block of {frames} frames x {top.rows} rows needs about"
                f" {(per_worker + main) / 1e9:.1f} GB; memory_gb {options.memory_gb} is too"
                " small (try frames_per_block)."
            )
        blocks = len(self.time_blocks) * sum(len(p.slabs) for p in self.plans)
        self.workers = max(1, min(options.workers, blocks, int(budget // per_worker)))

    def _plan_samples(self) -> None:
        """Without a prefilter, the f_max sample nodes of the top grid, by slab."""
        self.splits: dict[tuple[int, int], tuple[slice, NDArray]] = {}
        self.n_samples = 0
        if self.case.prefilter is not None:
            return
        ni, nj, nk = self.top.source.nodes
        rng = np.random.default_rng(0)
        count = min(F_MAX_SAMPLE_NODES, ni * nj * nk)
        nodes = np.sort(rng.choice(ni * nj * nk, count, replace=False))
        self.n_samples = count
        for r0, r1 in self.top.slabs:
            a, b = np.searchsorted(nodes, [r0 * nj * nk, r1 * nj * nk])
            self.splits[r0, r1] = (slice(a, b), nodes[a:b] - r0 * nj * nk)

    def _plan_slab(self, plan: _GridPlan) -> None:
        """Choose a grid's level-0 slab and set its layout's level0_nk."""
        depth = self.options.slab_depth_m
        if not depth > 0 or plan.layout.volume_finest_level == 0:
            return
        nk = plan.stored_shape[2]
        if plan.z is not None:
            layers = layer_depths(plan.level0_z())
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
        """Each grid's depth interval; warn on mismatched interfaces."""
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
                assert plan.z is not None
                plan.depth_bottom_m = float(plan.z[..., -1].mean())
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
                _check_interrupted()
                self._static_products(file, material_dir, rupture_fields)
        finally:
            if executor is not None:
                # Interrupted: start no more blocks, and remove the temp file
                # before the exit waits for the blocks in flight. (Terminating
                # workers mid-write can deadlock the pool's result reader.)
                executor.shutdown(not _INTERRUPTED.is_set(), cancel_futures=True)
        _check_interrupted()
        self._verify()
        with open(self.temp, "rb+") as handle:
            os.fsync(handle.fileno())
        _check_interrupted()
        os.replace(self.temp, self.out)
        _fsync_dir(self.out.parent)
        self.stage("verify_rename")
        return self._report()

    # --- passes --------------------------------------------------------------

    def _grid_spec(self, plan: _GridPlan) -> _GridSpec:
        predict_volume, predict_surface = self._predict_flags(plan)
        return _GridSpec(
            plan.layout,
            plan.position,
            plan.factor,
            plan.k_drop,
            plan.source.nodes[0],
            plan.slab_nk,
            predict_volume,
            predict_surface,
        )

    def _tasks(self, coding: _Coding | None) -> Iterator[_Task]:
        """Blocks by time block, grid and slab (range pass: every `range_stride`-th)."""
        blocks = self.time_blocks
        if coding is None:
            blocks = blocks[:: self.range_stride]
        for frames in blocks:
            for plan, spec in zip(self.plans, self.specs, strict=True):
                for rows in plan.slabs:
                    split = self.splits.get(rows) if spec.surface and coding else None
                    yield _Task(
                        self.ssi,
                        frames,
                        rows,
                        spec,
                        coding,
                        None if split is None else split[1],
                    )

    def _predict_flags(
        self, plan: _GridPlan
    ) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
        """Per volume and surface level, whether every slab is whole chunks along i."""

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
        return volume, surface

    def _range(self, executor: cf.Executor | None) -> None:
        """vref, vclip and the floor from the per-node peaks of sampled time blocks."""
        stride = int(self.options.range_block_stride)
        sampled = len(self.time_blocks) >= RANGE_MIN_SAMPLES * stride
        self.range_stride = stride if sampled else 1
        # Every grid's peak is a view of one buffer, so statistics need no copy.
        sizes = [math.prod(plan.stored_shape) for plan in self.plans]
        self.peaks = np.zeros(sum(sizes), dtype=np.float32)
        for plan, part in zip(
            self.plans, np.split(self.peaks, np.cumsum(sizes)[:-1]), strict=True
        ):
            plan.peak = part.reshape(plan.stored_shape)
        for result in _map_blocks(self._tasks(None), executor, self.workers + 1):
            plan = self.plans[result.task.spec.grid]
            _fold_max(plan.peak, result.peak, result.task.rows[0] // plan.factor)
            self.cpu["range_workers"] += result.cpu
        vref, vclip = _companding(_statistics(self.peaks))
        self.coding = _Coding(
            vref,
            vclip,
            fmt.effective_decades(vref, self.input_tolerance),
            self.code_step,
        )
        if self.input_tolerance >= vref:
            self.warnings.append(
                f"The .ssi's ZFP tolerance {self.input_tolerance:.3g} m/s is not below"
                f" vref {vref:.3g} m/s; the companding keeps"
                f" {fmt.MIN_DECADES:g} decades."
            )
        self.stage("range")

    def _finish_stats(self) -> None:
        """Statistics of the exact per-node peaks of the main pass, and the range report."""
        self.grid_stats = [_statistics(plan.peak) for plan in self.plans]
        self.stats = _statistics(self.peaks)
        self.surface_stats = _statistics(self.surface_peak)
        self.vref_exact, vclip = _companding(self.stats)
        self.range_info = {
            "method": "exact" if self.range_stride == 1 else "sampled",
            "time_block_stride": self.range_stride,
            "vref_exact": self.vref_exact,
            "vclip_exact": vclip,
            "clipped": self.clipped,
        }
        if self.stats["max"] <= 0:
            self.warnings.append(
                "The wavefield is all zero; the companding is arbitrary."
            )

    def _coded(
        self,
        file: h5py.File,
        path: str,
        shape: Sequence[int],
        chunk: Sequence[int],
        codec: str,
        factors: Sequence[int],
        *,
        time_axis: bool = True,
    ) -> h5py.Dataset:
        """Create a coded dataset (code step 1 without a time axis) and list it for its chunk table."""
        c = self.coding
        step = c.code_step if time_axis else 1
        attrs = lay.coded_attrs(c.vref, c.vclip, codec, factors, c.decades, step)
        dataset = _write_coded(file, path, shape, chunk, attrs)
        self.coded[path] = (dataset, time_axis)
        return dataset

    def _main_pass(self, file: h5py.File, executor: cf.Executor | None) -> None:
        """Create the coded time series and fill them block by block."""
        nt = self.header.shape[0]
        n_stored = len(self.top.layout.stored_frames(nt))
        self.peaks.fill(0)
        self.surface_peak = np.zeros(self.grid.shape[:2], dtype=np.float32)
        self.frame_max = np.zeros(n_stored, dtype=np.float32)
        self.clipped = 0
        self.samples = np.zeros((nt, self.n_samples, self.ncomp), dtype=np.float32)
        volume_codec, surface_codec = (
            fmt.default_codec(3, self.code_step),
            fmt.default_codec(2),
        )
        self.coded: dict[str, tuple[h5py.Dataset, bool]] = {}
        # Level-0 volumes are written block by block. Every other series is
        # assembled per time block: (dataset, i factor, predictor still to apply).
        direct: dict[str, h5py.Dataset] = {}
        assembled: dict[str, tuple[h5py.Dataset, int, tuple | None]] = {}
        for plan, spec in zip(self.plans, self.specs, strict=True):
            for level, factors in enumerate(plan.layout.factors):
                ni, nj, nk = plan.layout.volume_shape(level)
                if plan.stores(level):
                    path = plan.path(fmt.GRIDS_VOLUME, level=level)
                    shape = (n_stored, ni, nj, nk)
                    dataset = self._coded(
                        file, path, shape, fmt.VOLUME_CHUNK, volume_codec, factors
                    )
                    if level == 0:
                        direct[path] = dataset
                    else:
                        later = (fmt.VOLUME_CHUNK[1:], volume_codec)
                        predicted = spec.predict_volume[level]
                        assembled[path] = (
                            dataset,
                            factors[0],
                            None if predicted else later,
                        )
                if spec.surface:
                    path = fmt.SURFACE.format(level=level)
                    dataset = self._coded(
                        file,
                        path,
                        (n_stored, ni, nj),
                        fmt.SURFACE_CHUNK,
                        surface_codec,
                        (factors[0], factors[1], 1),
                    )
                    later = (fmt.SURFACE_CHUNK[1:], surface_codec)
                    predicted = spec.predict_surface[level]
                    assembled[path] = (
                        dataset,
                        factors[0],
                        None if predicted else later,
                    )

        buffers: dict[tuple[int, int], dict[str, NDArray[np.uint8]]] = defaultdict(dict)
        arrived: Counter[tuple[int, int]] = Counter()
        for result in _map_blocks(self._tasks(self.coding), executor, self.workers + 1):
            plan = self.plans[result.task.spec.grid]
            i0 = result.task.rows[0] // plan.factor
            first = result.task.frames[0] // plan.layout.time_stride
            self._accumulate(result, i0, first)
            key = (plan.position, first)
            held = buffers[key]
            for path, values in result.codes.items():
                count, rows = values.shape[:2]
                if path in direct:
                    direct[path][first : first + count, i0 : i0 + rows] = values
                    continue
                dataset, fi, _ = assembled[path]
                if path not in held:
                    held[path] = np.zeros((count, *dataset.shape[1:]), dtype=np.uint8)
                held[path][:, i0 // fi : i0 // fi + rows] = values
            arrived[key] += 1
            if arrived[key] == len(plan.slabs):
                for path, values in buffers.pop(key).items():
                    dataset, _, later = assembled[path]
                    if later is not None:
                        values = lay.predict(values, *later)
                    dataset[first : first + values.shape[0]] = values
            self.cpu["main_pass_workers"] += result.cpu
        self._finish_stats()
        self.stage("main_pass")

    def _accumulate(self, result: _Result, i0: int, first: int) -> None:
        """Fold a block's peaks, frame maxima, samples and clip count in."""
        assert result.frame_max is not None
        _fold_max(self.plans[result.task.spec.grid].peak, result.peak, i0)
        _fold_max(self.frame_max, result.frame_max, first)
        self.clipped += result.clipped
        if result.surface_peak is not None:
            _fold_max(self.surface_peak, result.surface_peak, i0)
        if result.samples is not None:
            t0, t1 = result.task.frames
            self.samples[t0:t1, self.splits[result.task.rows][0]] = result.samples

    # --- static products -----------------------------------------------------

    def _write_peak(
        self, file: h5py.File, path: str, values: NDArray, factors: Sequence[int]
    ) -> None:
        chunk = fmt.PEAK_CHUNK if values.ndim == 3 else fmt.SURFACE_PEAK_CHUNK
        codec = fmt.default_codec(values.ndim)
        dataset = self._coded(
            file, path, values.shape, chunk, codec, factors, time_axis=False
        )
        dataset[...] = _stored_bytes(_compand_frames(values, self.coding), chunk, codec)

    def _static_products(
        self, file: h5py.File, material_dir: Path | None, rupture_fields: Path | None
    ) -> None:
        """Peaks, statistics, display, material, rupture, grid, chunk tables, root attributes."""
        case = self.case
        nt = self.header.shape[0]
        stored = self.top.layout.stored_frames(nt)

        # Peaks: the volume's finest level and the level-0 slab; the surface at 0.
        for plan in self.plans:
            finest = plan.layout.volume_finest_level
            for level, part in _stored_levels(plan.layout, plan.slab_nk, plan.peak):
                factors = plan.layout.factors[level]
                if level == finest:
                    self._write_peak(file, plan.path(fmt.GRIDS_PEAK), part, factors)
                    break
                self._write_peak(file, plan.path(fmt.GRIDS_PEAK_LEVEL0), part, factors)
        self._write_peak(file, fmt.SURFACE_PEAK, self.surface_peak, (1, 1, 1))

        # Statistics and display.
        group = file.require_group(fmt.STATS)
        for statistic, value in self.stats.items():
            group.attrs[fmt.STATS_KEY.format(measure="mag", statistic=statistic)] = (
                value
            )
            key = fmt.SURFACE_STATS_KEY.format(measure="mag", statistic=statistic)
            group.attrs[key] = self.surface_stats[statistic]
        _static(file, fmt.FRAME_MAX, self.frame_max, fmt.UNITS_VELOCITY)
        display = file.require_group(fmt.DISPLAY)
        surface_vref = _companding(self.surface_stats)[0]
        for kind in fmt.STORED_DISPLAY_KINDS:
            display.attrs[fmt.DISPLAY_KEY.format(kind=kind)] = self.vref_exact
            display.attrs[fmt.SURFACE_DISPLAY_KEY.format(kind=kind)] = surface_vref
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

        # Material, rupture and f_max.
        directory = material_dir or case.output_dir
        rigidity = None
        if directory.is_dir():
            volimages = _read_volimages(directory)
            materials = _grid_materials(directory, volimages, self.plans, self.warnings)
            _write_grid_vs_codes(file, materials, self.plans, self.warnings)
            del materials
            source_grid = NodeGrid(
                self.header.h_m, self.header.origin_m, self.top.source.nodes
            )
            rigidity = _rigidity(volimages, source_grid)
            del volimages
        else:
            self.warnings.append(f"No material directory {directory}.")
        self.rupture_info = None
        if rupture_fields is not None:
            self.rupture_info = _write_rupture(
                file,
                Path(rupture_fields),
                case,
                self.source_dt,
                rigidity,
                self.warnings,
            )
        self.stage("rupture_material")
        if case.prefilter is not None:
            self.f_max, f_source = case.prefilter.fc2_hz, "prefilter"
        else:
            self.f_max = _spectral_f_max(self.samples, self.source_dt)
            f_source = "spectrum"
        if self.f_max * self.source_dt > F_MAX_WARN:
            self.warnings.append(
                f"f_max x frame interval = {self.f_max * self.source_dt:.3f}"
                f" > {F_MAX_WARN}: frames undersample the wavefield."
            )

        self._grid_groups(file)

        # Chunk tables and root attributes.
        coded_bytes = 0
        for path, (dataset, time_axis) in self.coded.items():
            table = lay.build_chunk_table(dataset, time_axis=time_axis)
            out = file.create_dataset(lay.chunk_table_path(path), data=table)
            out.attrs[fmt.ATTR_UNITS] = fmt.UNITS_BYTES
            coded_bytes += dataset.id.get_storage_size()
        self.ratio = self.raw_input / max(coded_bytes, 1)
        self._root_attrs(file, f_source, rupture_fields)
        self.by_group = group_sizes(file)
        self.stage("static_products")

    def _grid_groups(self, file: h5py.File) -> None:
        """The ``/grids/{n}`` attributes, statistics and curvilinear fits."""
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
            if plan.z is None:
                z_first = plan.origin_m[2]
                attrs[fmt.ATTR_Z_FIRST_M] = float(z_first)
                attrs[fmt.ATTR_Z_LAST_M] = float(
                    z_first + (plan.stored_shape[2] - 1) * plan.h_m
                )
                continue
            z = plan.level0_z()
            surface, depths, weight = -z[..., 0], layer_depths(z), _layer_weight(z)
            attrs[fmt.ATTR_LAYER_FIT_ERROR_M] = _layer_fit(z, surface, weight)[2]
            # The top grid's relief is also at the root (``/grid/*``).
            if plan.position == 0:
                surface_path = fmt.GRID_SURFACE_ELEVATION_M
                profiles = [(fmt.GRID_LAYER_DEPTH_M, fmt.GRID_LAYER_WEIGHT)]
            else:
                surface_path = plan.path(fmt.GRIDS_SURFACE_ELEVATION_M)
                profiles = []
                assert self.top.z is not None
                attrs[fmt.ATTR_TOP_SURFACE_FIT_ERROR_M] = _top_surface_error(
                    plan.z[..., plan.k_drop * plan.factor :],
                    source,
                    self.top.z,
                    self.top.source,
                )
            attrs[fmt.ATTR_SURFACE_ELEVATION] = surface_path
            _static(file, surface_path, surface.astype("<f4"), fmt.UNITS_METRES)
            profiles.append(
                (plan.path(fmt.GRIDS_LAYER_DEPTH_M), plan.path(fmt.GRIDS_LAYER_WEIGHT))
            )
            for depth_path, weight_path in profiles:
                _static(file, depth_path, depths.astype("<f4"), fmt.UNITS_METRES)
                _static(
                    file, weight_path, weight.astype("<f4"), fmt.UNITS_DIMENSIONLESS
                )

    def _root_attrs(
        self,
        file: h5py.File,
        f_source: str,
        rupture_fields: Path | None,
    ) -> None:
        case, layout, header, top = self.case, self.top.layout, self.header, self.top
        root = file.attrs
        root[fmt.ATTR_FORMAT_VERSION] = fmt.FORMAT_VERSION
        root[fmt.ATTR_CREATED_BY] = f"sim_vis_3d {_version()} prepare"
        root[fmt.ATTR_CREATED_UTC] = datetime.datetime.now(datetime.UTC).isoformat()
        root[fmt.ATTR_SOURCE_SSI] = str(self.ssi.resolve())
        root[fmt.ATTR_SOURCE_INPUT] = str(case.input_path.resolve())
        root[fmt.ATTR_SOURCE_FIELDS] = (
            str(Path(rupture_fields).resolve()) if rupture_fields else ""
        )
        root[fmt.ATTR_SSI_HEADER_SHA256] = _header_digest(self.ssi, self.digest_paths)
        root[fmt.ATTR_H_M] = float(self.grid.h_m)
        root[fmt.ATTR_SOURCE_H_M] = float(header.h_m)
        root[fmt.ATTR_SOURCE_FACTORS] = np.full(3, top.factor, np.int64)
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
        root[fmt.ATTR_CURVILINEAR] = np.bool_(top.z is not None)
        root[fmt.ATTR_F_MAX_HZ] = float(self.f_max)
        root[fmt.ATTR_F_MAX_SOURCE] = f_source
        root[fmt.ATTR_WORLD_FRAME] = fmt.WORLD_FRAME
        root[fmt.ATTR_LAYOUT] = layout.to_json()
        root[fmt.ATTR_PREPARE_OPTIONS] = json.dumps(
            dataclasses.asdict(self.options), default=str, sort_keys=True
        )
        root[fmt.ATTR_COMPRESSION_RATIO] = float(self.ratio)
        root[fmt.ATTR_GRID_COUNT] = len(self.plans)
        root[fmt.ATTR_INTERFACE_LAYER] = fmt.INTERFACE_LAYER_UPPER

    # --- verification and report ------------------------------------------------

    def _verify(self) -> None:
        """Recompute the strongest stored frame's codes in every grid; check the schema."""
        from sim_vis_3d.store.viewstore import ViewStore

        layout = self.top.layout
        nt = self.header.shape[0]
        n = int(np.argmax(self.frame_max))
        table = fmt.code_table(self.code_step)
        start = int(layout.window_starts(nt)[n])
        stop = int(layout.stored_frames(nt)[n]) + 1

        def same(stored: NDArray, codes: NDArray) -> bool:
            return np.array_equal(
                stored, table[fmt.quantise_codes(codes, self.code_step)]
            )

        with (
            ViewStore(self.temp) as store,
            SsiFile(self.ssi, chunk_cache_mb=0) as ssi,
        ):
            for plan, spec in zip(self.plans, self.specs, strict=True):
                comps = ssi.read_data(slice(start, stop), grid=plan.position)
                mag, top = _stored_magnitude(comps, spec)
                volume, surface = _encode_levels(mag, top, spec, self.coding)
                for level in range(plan.layout.levels):
                    path = plan.path(fmt.GRIDS_VOLUME, level=level)
                    if (level in volume) != (path in store.coded_paths()):
                        raise PrepareError(f"Verification failed: {path} presence.")
                    if level in volume and not same(
                        store.volume_codes(n, level, grid=plan.position),
                        volume[level][0],
                    ):
                        raise PrepareError(
                            f"Verification failed: {path} frame {n} differs from the"
                            " .ssi's codes."
                        )
                    if spec.surface and not same(
                        store.surface_codes(slice(n, n + 1), level)[0],
                        surface[level][0],
                    ):
                        raise PrepareError(
                            f"Verification failed: surface level {level} frame {n}."
                        )
        problems = verify_store(self.temp)
        if problems:
            raise PrepareError(
                "The store fails its schema: " + "; ".join(problems[:10])
            )

    def _report(self) -> PrepareReport:
        self.cpu["main"] = time.process_time() - self.cpu_started
        info, layout, coding = self.rupture_info, self.top.layout, self.coding
        return PrepareReport(
            output=self.out,
            seconds=time.perf_counter() - self.started,
            bytes_written=self.out.stat().st_size,
            compression_ratio=self.ratio,
            f_max_hz=float(self.f_max),
            m0_generator_nm=None if info is None else info[0],
            m0_sw4_nm=None if info is None else info[1],
            warnings=tuple(self.warnings),
            preset=layout.preset,
            levels=layout.levels,
            volume_finest_level=layout.volume_finest_level,
            vref=coding.vref,
            vclip=coding.vclip,
            decades=coding.decades,
            input_tolerance=self.input_tolerance,
            raw_input_bytes=self.raw_input,
            bytes_by_group=self.by_group,
            stage_seconds=dict(self.stages),
            cpu_seconds=dict(self.cpu),
            workers=self.workers,
            code_step=self.code_step,
            codecs={
                "volume": fmt.default_codec(3, self.code_step),
                "surface": fmt.default_codec(2),
                "peak": fmt.default_codec(3),
                "surface_peak": fmt.default_codec(2),
                "vs": fmt.default_codec(3),
                "surface_vs": fmt.default_codec(2),
            },
            range=dict(self.range_info),
        )


def report_json(report: PrepareReport) -> str:
    """Format a report as indented JSON (derived values included)."""
    record = dataclasses.asdict(report) | {
        "floor": report.floor,
        "mb_raw_per_cpu_s": report.mb_raw_per_cpu_s,
    }
    return json.dumps(record, default=str, indent=2)
