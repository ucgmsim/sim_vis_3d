"""SW4 ``ssioutput`` files (``*.ssi``): the 3D wavefield of SW4's grids.

Layout (from ``ESSI3D.C``/``ESSI3DHDF5.C``): little-endian datasets at the
root. Header datasets are float64 (`HEADER_DATASETS`). ``vel_{0,1,2} ijk
layout`` are SW4 x (along the azimuth), y (azimuth + 90 degrees) and z (down),
shape ``(nt, ni, nj, nk)`` with k fastest; despite the name they hold SW4's
solution u (see `sim_vis_3d.sw4.case`). ``z coordinates`` (ni, nj, nk) exists
only with topography. Compressed datasets are chunked ``(bufferInterval, cx,
cy, nk)`` and usually use H5Z-ZFP (filter 32013).

Frame n (0-based) is SW4 step (n + 1) x dumpInterval, which the file does not
record: frame n is at ``time_start - dt + (n + 1) dumpInterval dt``.

With ``ssioutput grids=all`` (ucgmsim/sw4 PR 49) the root still holds the top
grid and every other grid g is a group ``grid<g>`` with the same datasets.
Grid attributes (all 1-D arrays) give the SW4 index (0 = coarsest, deepest),
global 1-based ``index start``, ``origin`` (nominal z when curvilinear) and,
for Cartesian grids, ``z first``/``z last``. Interface layers are written in
both neighbouring grids. With ``mode=mag`` one dataset ``mag ijk layout`` of
|u| replaces the components.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Final, Self

import h5py
import hdf5plugin  # noqa: F401  (registers the ZFP filter SW4 compresses with)
import numpy as np
from numpy.typing import NDArray

COMPONENT_DATASETS = ("vel_0 ijk layout", "vel_1 ijk layout", "vel_2 ijk layout")
"""SW4's dataset names of the x, y and z components."""

MAG_DATASET = "mag ijk layout"
"""SW4's dataset of |u| written by ``ssioutput mode=mag`` instead of the components."""

Z_COORDINATES = "z coordinates"
"""SW4's dataset of curvilinear node depths, present only with topography."""

HEADER_DATASETS = (
    "ESSI xyz grid spacing",
    "ESSI xyz origin",
    "Grid azimuth",
    "Grid lon-lat origin",
    "time start",
    "timestep",
)
"""SW4's header datasets, all float64."""

FILTER_NAMES = {32013: "H5Z-ZFP", 32017: "SZ", 1: "deflate", 4: "szip"}
"""Names of the HDF5 filters SW4 can compress ``.ssi`` files with, for errors."""


@dataclass(frozen=True)
class SsiGrid:
    """One grid of an ``.ssi`` file."""

    position: int
    """Position in `SsiFile.grids`: 0 for the top grid, increasing downwards."""
    sw4_index: int | None
    """SW4's grid index (0 = coarsest, deepest); None in a plain top-grid file."""
    group: str
    """HDF5 group of its datasets: ``"/"`` for the top grid, else ``"/grid<g>"``."""
    h_m: float
    shape: tuple[int, int, int, int]
    """``(nt, ni, nj, nk)``."""
    chunks: tuple[int, int, int, int] | None
    index_start: tuple[int, int, int]
    """Global 1-based (i, j, k) of element [0, 0, 0] in SW4's grid."""
    origin_m: tuple[float, float, float]
    """SW4 (x, y, z) of element [0, 0, 0]; nominal z if curvilinear."""
    curvilinear: bool
    z_first_m: float | None
    """z of the first layer written, Cartesian grids only."""
    z_last_m: float | None
    """z of the last layer written, Cartesian grids only."""

    @property
    def nodes(self) -> tuple[int, int, int]:
        """Return ``(ni, nj, nk)``."""
        _, ni, nj, nk = self.shape
        return ni, nj, nk


@dataclass(frozen=True)
class SsiHeader:
    """Everything about an ``.ssi`` file except its samples."""

    h_m: float
    origin_m: tuple[float, float, float]
    """SW4 (x, y, z) of node (0, 0, 0)."""
    azimuth_deg: float
    """Bearing of SW4's x axis, degrees clockwise from north."""
    solver_dt_s: float
    time_start_s: float
    """Time of the first solver step, normally one time step; not frame 0's time."""
    shape: tuple[int, int, int, int]
    """``(nt, ni, nj, nk)``."""
    chunks: tuple[int, int, int, int] | None
    filters: tuple[int, ...]
    """HDF5 filter ids of the component datasets, in pipeline order."""
    has_z_coordinates: bool
    mode: str = "vel"
    """``vel`` (three components) or ``mag`` (|u| only)."""


def _four(values: Sequence[int]) -> tuple[int, int, int, int]:
    a, b, c, d = (int(v) for v in values)
    return a, b, c, d


ZFP_FILTER_ID: Final = 32013
"""HDF5 filter id of H5Z-ZFP."""

_ZFP_MIN_EXP: Final = -1074
_ZFP_SHORT_ACCURACY: Final = (2177, 4094)
"""Range of zfp's 12-bit short mode codes for fixed accuracy."""


def zfp_accuracy(cd_values: Sequence[int]) -> float:
    """Return the absolute error bound of an H5Z-ZFP dataset's stored parameters.

    ``cd_values`` hold a version word, then zfp's header (32-bit magic ``zfp``
    + codec, 52 bits of field metadata, then the 12-bit short mode) as
    little-endian 32-bit words of an LSB-first bit stream. Fixed accuracy has
    mode code ``minexp - ZFP_MIN_EXP + 2177`` and error bound ``2^minexp``.

    Returns
    -------
    float
        ``2^minexp`` for fixed accuracy; 0 for any other mode or unrecognised
        parameters (including the generic ``[mode, 0, ...]`` form).
    """
    if len(cd_values) < 4:
        return 0.0
    stream = 0
    for n, word in enumerate(cd_values[1:4]):
        stream |= (int(word) & 0xFFFFFFFF) << (32 * n)
    if stream & 0xFFFFFF != int.from_bytes(b"zfp", "little"):
        return 0.0
    mode = (stream >> 84) & 0xFFF
    low, high = _ZFP_SHORT_ACCURACY
    if not low <= mode <= high:
        return 0.0
    return math.ldexp(1.0, mode - low + _ZFP_MIN_EXP)


def _attr(obj: h5py.Group, name: str) -> NDArray:
    return np.atleast_1d(np.asarray(obj.attrs[name]))


def _dataset_tolerance(dataset: h5py.Dataset) -> float:
    plist = dataset.id.get_create_plist()
    tolerance = 0.0
    for n in range(plist.get_nfilters()):
        code, _, values, _ = plist.get_filter(n)
        if code == ZFP_FILTER_ID:
            tolerance = max(tolerance, zfp_accuracy(values))
    return tolerance


def _check_filters(dataset: h5py.Dataset, path: Path) -> tuple[int, ...]:
    """Return the dataset's filter ids; raise a clear error if HDF5 lacks one."""
    plist = dataset.id.get_create_plist()
    filters = tuple(plist.get_filter(n)[0] for n in range(plist.get_nfilters()))
    for code in filters:
        if not h5py.h5z.filter_avail(code):
            name = FILTER_NAMES.get(code, f"HDF5 filter {code}")
            raise OSError(
                f"{path} is compressed with {name} (filter id {code}), which this"
                " HDF5 cannot decompress. Install hdf5plugin (it provides H5Z-ZFP),"
                " or set HDF5_PLUGIN_PATH to a directory holding the filter."
            )
    return filters


class SsiFile:
    """An open, read-only SW4 ``.ssi`` file; a context manager. Not fork-safe.

    Parameters
    ----------
    path : Path
        The ``.ssi`` file.
    chunk_cache_mb : int, optional
        HDF5 chunk cache per dataset (MiB). SW4's chunks span
        ``bufferInterval`` frames, so a cache holding a whole plane's chunks
        decodes each once across successive reads. Each component has its own
        cache, so the worst case is three times this.

    Raises
    ------
    ValueError
        If the file lacks a dataset SW4 writes, or its components differ in
        shape.
    OSError
        If HDF5 lacks the file's filter, or the filter fails to decode it (for
        example an H5Z-ZFP built with a different bit-stream word size).
    """

    header: SsiHeader

    def __init__(self, path: Path, *, chunk_cache_mb: int = 512) -> None:
        """Open the file and read its header."""
        self.path = Path(path)
        self._handle = h5py.File(
            self.path,
            "r",
            rdcc_nbytes=chunk_cache_mb * 2**20,
            rdcc_nslots=10007,
            # Not 1.0: with w0 = 1, HDF5 2.0 never evicts a partly read chunk
            # and the cache outgrows rdcc_nbytes without bound.
            rdcc_w0=0.75,
        )
        try:
            self.header = self._read_header()
            self.grids = self._read_grids()
            """The grids, top first and downwards (one for a plain top-grid file)."""
            self._datasets = [
                [self._handle[name] for name in self.data_paths(grid.position)]
                for grid in self.grids
            ]
            self._probe()
        except BaseException:
            self._handle.close()
            raise

    @property
    def mode(self) -> str:
        """Return ``vel`` (three components) or ``mag`` (|u| only)."""
        return self.header.mode

    def data_paths(self, grid: int = 0) -> list[str]:
        """Return the absolute HDF5 paths of a grid's wavefield datasets.

        Parameters
        ----------
        grid : int, optional
            Position in `grids`.
        """
        group = "" if grid == 0 else self.grids[grid].group
        names = (MAG_DATASET,) if self.mode == "mag" else COMPONENT_DATASETS
        return [f"{group}/{name}" for name in names]

    def _read_header(self) -> SsiHeader:
        mode = "mag" if MAG_DATASET in self._handle else "vel"
        data_names = (MAG_DATASET,) if mode == "mag" else COMPONENT_DATASETS
        missing = [
            name for name in (*HEADER_DATASETS, *data_names) if name not in self._handle
        ]
        if missing:
            raise ValueError(
                f"{self.path} is not an SW4 ssioutput file: it lacks {', '.join(missing)}."
            )
        values = {
            name: np.asarray(self._handle[name][()], dtype=np.float64)
            for name in HEADER_DATASETS
        }
        components = [self._handle[name] for name in data_names]
        shapes = {dataset.shape for dataset in components}
        if len(shapes) != 1 or len(components[0].shape) != 4:
            raise ValueError(
                f"{self.path}'s components are not all 4-D of one shape: {sorted(shapes)}."
            )
        chunks = components[0].chunks
        origin = values["ESSI xyz origin"]
        return SsiHeader(
            h_m=float(values["ESSI xyz grid spacing"][0]),
            origin_m=(float(origin[0]), float(origin[1]), float(origin[2])),
            azimuth_deg=float(values["Grid azimuth"][0]),
            solver_dt_s=float(values["timestep"][0]),
            time_start_s=float(values["time start"][0]),
            shape=_four(components[0].shape),
            chunks=None if chunks is None else _four(chunks),
            filters=_check_filters(components[0], self.path),
            has_z_coordinates=Z_COORDINATES in self._handle,
            mode=mode,
        )

    def _grid(self, position: int, group: h5py.Group, top: bool) -> SsiGrid:
        names = (MAG_DATASET,) if self.mode == "mag" else COMPONENT_DATASETS
        missing = [name for name in names if name not in group]
        if missing:
            raise ValueError(f"{self.path}:{group.name} lacks {', '.join(missing)}.")
        datasets = [group[name] for name in names]
        shapes = {dataset.shape for dataset in datasets}
        if len(shapes) != 1 or len(datasets[0].shape) != 4:
            raise ValueError(
                f"{self.path}:{group.name}'s data are not 4-D of one shape: {sorted(shapes)}."
            )
        for dataset in datasets:
            _check_filters(dataset, self.path)
        if datasets[0].shape[0] != self.header.shape[0]:
            raise ValueError(
                f"{self.path}:{group.name} has {datasets[0].shape[0]} frames, the top"
                f" grid {self.header.shape[0]}."
            )
        curvilinear = bool(_attr(group, "curvilinear")[0])
        if curvilinear and Z_COORDINATES not in group:
            raise ValueError(f"{self.path}:{group.name} is curvilinear without z.")
        start = _attr(group, "index start")
        count = _attr(group, "index count")
        origin = _attr(group, "origin").astype(np.float64)
        shape = _four(datasets[0].shape)
        if tuple(int(c) for c in count) != shape[1:]:
            raise ValueError(
                f"{self.path}:{group.name} index count {count} is not its shape {shape}."
            )
        chunks = datasets[0].chunks
        return SsiGrid(
            position=position,
            sw4_index=int(_attr(group, "grid index")[0]),
            group="/" if top else group.name,
            h_m=float(_attr(group, "grid spacing")[0]),
            shape=shape,
            chunks=None if chunks is None else _four(chunks),
            index_start=(int(start[0]), int(start[1]), int(start[2])),
            origin_m=(float(origin[0]), float(origin[1]), float(origin[2])),
            curvilinear=curvilinear,
            z_first_m=None if curvilinear else float(_attr(group, "z first")[0]),
            z_last_m=None if curvilinear else float(_attr(group, "z last")[0]),
        )

    def _read_grids(self) -> list[SsiGrid]:
        header, handle = self.header, self._handle
        if "number of grids" not in handle.attrs:
            nk = header.shape[3]
            x0, y0, z0 = header.origin_m
            h = header.h_m
            flat = not header.has_z_coordinates
            return [
                SsiGrid(
                    position=0,
                    sw4_index=None,
                    group="/",
                    h_m=h,
                    shape=header.shape,
                    chunks=header.chunks,
                    index_start=(round(x0 / h) + 1, round(y0 / h) + 1, 1),
                    origin_m=header.origin_m,
                    curvilinear=header.has_z_coordinates,
                    z_first_m=z0 if flat else None,
                    z_last_m=z0 + (nk - 1) * h if flat else None,
                )
            ]
        indices = [int(g) for g in _attr(handle, "grids")]
        top = int(_attr(handle, "top grid")[0])
        if top not in indices or len(indices) != int(
            _attr(handle, "number of grids")[0]
        ):
            raise ValueError(
                f"{self.path}'s grid attributes are inconsistent: grids {indices},"
                f" top grid {top}."
            )
        grids = [self._grid(0, handle, top=True)]
        if grids[0].sw4_index != top:
            raise ValueError(
                f"{self.path}'s root grid index is not the top grid {top}."
            )
        lower = sorted((g for g in indices if g != top), reverse=True)
        for position, g in enumerate(lower, start=1):
            name = f"grid{g}"
            if name not in handle:
                raise ValueError(f"{self.path} lists grid {g} but has no group {name}.")
            grids.append(self._grid(position, handle[name], top=False))
        return grids

    def _probe(self) -> None:
        """Decode one value, so a filter that cannot decode the file fails here."""
        dataset = self._datasets[0][0]
        if dataset.size:
            try:
                dataset[0, 0, 0, 0]
            except OSError as error:
                filters = ", ".join(
                    FILTER_NAMES.get(code, str(code)) for code in self.header.filters
                )
                raise OSError(
                    f"{self.path} could not be decoded with this HDF5's {filters}"
                    f" filter ({error}). SW4 writes ZFP streams with 8-bit words;"
                    " the H5Z-ZFP reading them must use the same word size, as"
                    " hdf5plugin's does."
                ) from error

    def read_data(
        self,
        frames: slice,
        i: slice = slice(None),
        j: slice = slice(None),
        k: slice = slice(None),
        *,
        grid: int = 0,
    ) -> list[NDArray[np.float32]]:
        """Read a box of every wavefield dataset of a grid.

        Parameters
        ----------
        i, j, k : slice, optional
            Node ranges along SW4 x, y and z.
        grid : int, optional
            Position in `grids`.

        Returns
        -------
        list[NDArray[np.float32]]
            The three components (``vel``) or the magnitude (``mag``), each
            ``(nf, ni', nj', nk')``.
        """
        return [
            np.asarray(dataset[frames, i, j, k], dtype=np.float32)
            for dataset in self._datasets[grid]
        ]

    def input_tolerance(self, grid: int | None = None) -> float:
        """Return the absolute error bound of the wavefield data (m/s for velocity).

        Parameters
        ----------
        grid : int or None, optional
            Position in `grids`; None takes the largest over every grid.

        Returns
        -------
        float
            The largest `zfp_accuracy` of the H5Z-ZFP filters; 0 if
            uncompressed or not fixed-accuracy.
        """
        chosen = range(len(self.grids)) if grid is None else [grid]
        return max(
            (
                _dataset_tolerance(dataset)
                for g in chosen
                for dataset in self._datasets[g]
            ),
            default=0.0,
        )

    def z_coordinates(self, grid: int = 0) -> NDArray[np.float64] | None:
        """Read the curvilinear depth of every node of a grid.

        Parameters
        ----------
        grid : int, optional
            Position in `grids`.

        Returns
        -------
        NDArray[np.float64] or None
            ``(ni, nj, nk)`` SW4 z (m, down), or None for a Cartesian grid.
        """
        if not self.grids[grid].curvilinear:
            return None
        group = "" if grid == 0 else self.grids[grid].group
        return np.asarray(
            self._handle[f"{group}/{Z_COORDINATES}"][()], dtype=np.float64
        )

    def close(self) -> None:
        """Close the file."""
        self._handle.close()

    def __enter__(self) -> Self:
        """Return this open file."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the file."""
        self.close()
