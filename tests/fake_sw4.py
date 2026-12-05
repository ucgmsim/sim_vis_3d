"""Write a small SW4 case in the layout SW4 writes, for tests.

Each writer copies SW4's own (``/home/jake/src/sw4/src``, ucgmsim fork), not
this package's readers, so tests can use these files as an independent
oracle:

- ``.ssi`` (`write_ssi`): ``ESSI3D.C`` and ``ESSI3DHDF5.C``. Six header
  datasets of float64 at the root, then ``vel_0 ijk layout``, ``vel_1 ijk
  layout`` and ``vel_2 ijk layout`` of shape ``(nt, ni, nj, nk)`` (k fastest),
  and with topography ``z coordinates`` of shape ``(ni, nj, nk)``. No groups and
  no attributes. Uncompressed datasets are contiguous; compressed ones are
  chunked ``(bufferInterval, cx, cy, nk)``, with cx, cy the largest window any
  MPI rank holds, rounded down to a multiple of 4 when above 4
  (``init_write_vel``).
- volimage (`write_volimage`): ``Image3D::write_image``. A 61-byte header, a
  40-byte record per patch (grid), then each patch's values with i fastest,
  then the z of every curvilinear patch when ``gridinfo`` is 1.
- USGS text receivers (`write_usgs`): ``TimeSeries::write_usgs_format``, in
  SW4's x, y, z components (the default ``nsew=0``).
- The input file (`write_sw4_input`): the commands `write_fake_case` needs.

What SW4 writes depends on its source (DESIGN.md §5.1): with a slip-rate
rupture its solution u, which it calls displacement, is ground velocity. So the
fake case writes the plane-wave `analytic.velocity` for ``source="rupture"``,
and the step-like `analytic.step_displacement` for a point source with a
step-like time function, as SW4 would.
"""

import dataclasses
import itertools
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import analytic
import h5py
import hdf5plugin
import numpy as np
import numpy.typing as npt

VEL_DATASETS = ("vel_0 ijk layout", "vel_1 ijk layout", "vel_2 ijk layout")
"""SW4's names of the x, y and z components in an ``.ssi`` file."""

RANKS = (2, 3)
"""MPI ranks along SW4 x and y in the fake run; they set SW4's chunk shape."""

VOLIMAGE_MODES = {"rho": 4, "p": 7, "s": 8}
"""SW4's ``Image3DMode`` codes of the volimage modes the fake case writes."""

ZFP_ACCURACY_M_S = 1e-6
"""ZFP accuracy of the lossy fake ``.ssi`` (m/s)."""

RECEIVER_NODES = {"RECA_disp": (10, 25, 0), "RECB_disp": (31, 7, 12)}
"""Receivers of the fake case, by file name, at these ``.ssi`` nodes (i, j, k)."""

Field = Callable[
    [npt.ArrayLike, npt.ArrayLike, npt.ArrayLike, npt.ArrayLike],
    npt.NDArray[np.float64],
]
"""An analytic field: (t, x, y, z) -> (..., 3) in SW4 components."""


@dataclasses.dataclass(frozen=True)
class FakeCase:
    """The files `write_fake_case` wrote and how."""

    input_path: Path
    """The SW4 input file."""
    output_dir: Path
    """SW4's output directory (its ``fileio path``)."""
    ssi_path: Path
    """The ``.ssi`` wavefield file."""
    volimages: Mapping[str, Path]
    """The volimage files, by mode (``s``, ``p``, ``rho``)."""
    receivers: Mapping[str, Path]
    """The USGS receiver files, by station name."""
    field: Field
    """The analytic field written to the ``.ssi`` and receivers."""
    zfp: Literal["reversible", "accuracy"] | None
    """The ZFP mode of the ``.ssi``, or None if uncompressed."""
    topography: bool
    """Whether the top grid is curvilinear."""
    patches: int
    """Number of volimage patches (grids)."""
    precision: int
    """Bytes per value in the ``.ssi`` and volimages (4 or 8)."""
    buffer_interval: int
    """Frames SW4 buffered per write: the time edge of compressed chunks."""
    chunks: tuple[int, int, int, int] | None
    """Chunk shape of the ``.ssi`` datasets, or None if contiguous."""


def sw4_box_indices(
    lo_m: float, hi_m: float, h_m: float, n_global: int
) -> tuple[int, int]:
    """Return the 1-based node range SW4 writes for an ``ssioutput`` box edge.

    This is ``ESSI3D::setup``: start = floor(lo / h) + 1, end = ceil(hi / h) + 1,
    each clamped to [1, n_global].

    Parameters
    ----------
    lo_m, hi_m : float
        The box's ends (m).
    h_m : float
        Grid spacing (m).
    n_global : int
        Nodes along the axis in the whole grid.

    Returns
    -------
    tuple[int, int]
        First and last 1-based node index, inclusive.
    """
    start = math.floor(lo_m / h_m) + 1
    end = math.ceil(hi_m / h_m) + 1
    return max(1, min(start, n_global)), max(1, min(end, n_global))


def rank_ranges(n_global: int, n_ranks: int) -> list[tuple[int, int]]:
    """Split 1-based nodes 1..n_global into contiguous, balanced rank ranges.

    Parameters
    ----------
    n_global : int
        Nodes along the axis.
    n_ranks : int
        Ranks along the axis.

    Returns
    -------
    list[tuple[int, int]]
        Each rank's first and last node, inclusive.
    """
    edges = np.linspace(0, n_global, n_ranks + 1).round().astype(int)
    return [(int(a) + 1, int(b)) for a, b in itertools.pairwise(edges)]


def sw4_chunk_shape(
    box: Sequence[tuple[int, int]],
    n_global: Sequence[int],
    nk: int,
    buffer_interval: int,
) -> tuple[int, int, int, int]:
    """Return the chunk shape SW4 gives a compressed ``.ssi`` dataset.

    ``ESSI3DHDF5::init_write_vel``: the maximum over ranks of each rank's
    window of the box, along x and y, rounded down to a multiple of 4 when
    above 4; all of k; and ``bufferInterval`` frames.

    Parameters
    ----------
    box : Sequence[tuple[int, int]]
        The box's 1-based node range along x and y.
    n_global : Sequence[int]
        Nodes along x and y in the whole grid.
    nk : int
        Nodes along z in the box.
    buffer_interval : int
        SW4's effective ``bufferInterval``.

    Returns
    -------
    tuple[int, int, int, int]
        The chunk shape ``(t, i, j, k)``.
    """
    edges = []
    for (lo, hi), n, ranks in zip(box, n_global, RANKS, strict=True):
        widest = max(
            max(0, min(hi, end) - max(lo, start) + 1)
            for start, end in rank_ranges(n, ranks)
        )
        edges.append(widest // 4 * 4 if widest > 4 else widest)
    return buffer_interval, edges[0], edges[1], nk


def write_ssi(
    path: Path,
    values: npt.NDArray[np.floating],
    *,
    h_m: float,
    origin_m: Sequence[float],
    azimuth_deg: float,
    lon_lat: Sequence[float],
    dt_s: float,
    chunks: tuple[int, int, int, int] | None = None,
    compression: Mapping[str, object] | None = None,
    precision: int = 4,
    z_coordinates: npt.NDArray[np.floating] | None = None,
) -> Path:
    """Write an SW4 ``ssioutput`` file.

    Parameters
    ----------
    path : Path
        The ``.ssi`` file.
    values : np.ndarray
        ``(nt, ni, nj, nk, 3)`` solution, in SW4 components x, y, z.
    h_m : float
        Grid spacing (m).
    origin_m : Sequence[float]
        SW4 (x, y, z) of node (0, 0, 0) (m).
    azimuth_deg : float
        Grid azimuth (degrees).
    lon_lat : Sequence[float]
        Longitude and latitude of SW4 (x, y) = (0, 0).
    dt_s : float
        Solver time step (s); also the ``time start`` SW4 records.
    chunks : tuple[int, int, int, int] | None
        Chunk shape; None for SW4's contiguous, uncompressed layout.
    compression : Mapping[str, object] | None
        An hdf5plugin filter, used with `chunks`.
    precision : int
        4 for float32, 8 for float64.
    z_coordinates : np.ndarray | None
        ``(ni, nj, nk)`` z of the curvilinear top grid's nodes, or None.

    Returns
    -------
    Path
        The written file.
    """
    dtype = np.dtype("<f4") if precision == 4 else np.dtype("<f8")
    with h5py.File(path, "w", libver="latest") as handle:
        for name, data in (
            ("Grid lon-lat origin", lon_lat),
            ("Grid azimuth", [azimuth_deg]),
            ("ESSI xyz grid spacing", [h_m]),
            ("ESSI xyz origin", origin_m),
            ("time start", [dt_s]),
            ("timestep", [dt_s]),
        ):
            handle.create_dataset(name, data=np.asarray(data, dtype="<f8"))
        for component, name in enumerate(VEL_DATASETS):
            kwargs: dict[str, object] = {}
            if chunks is not None:
                kwargs = {"chunks": chunks, **(compression or {})}
            handle.create_dataset(
                name, data=np.asarray(values[..., component], dtype=dtype), **kwargs
            )
        if z_coordinates is not None:
            handle.create_dataset(
                "z coordinates", data=np.asarray(z_coordinates, dtype=dtype)
            )
    return path


@dataclasses.dataclass(frozen=True)
class Patch:
    """One volimage patch (grid) to write."""

    h_m: float
    """Grid spacing (m)."""
    zmin_m: float
    """SW4's ``m_zmin`` of the grid (m)."""
    data: npt.NDArray[np.floating]
    """Values ``[i, j, k]``."""
    z_m: npt.NDArray[np.floating] | None = None
    """Curvilinear z ``[i, j, k]`` (m), for the curvilinear grid only."""


def write_volimage(
    path: Path,
    mode: int,
    patches: Sequence[Patch],
    *,
    precision: int = 4,
    time_s: float = 0.0,
) -> Path:
    """Write an SW4 volimage (``.3Dimg``) file.

    Parameters
    ----------
    path : Path
        The file.
    mode : int
        SW4's ``Image3DMode`` code.
    patches : Sequence[Patch]
        The grids, coarsest (deepest) first and the top grid last.
    precision : int
        4 for float32, 8 for float64.
    time_s : float
        The image's simulation time (s).

    Returns
    -------
    Path
        The written file.
    """
    gridinfo = int(any(patch.z_m is not None for patch in patches))
    value = "<f4" if precision == 4 else "<f8"
    created = b"Sat Dec  5 08:32:31 2026\n"
    with path.open("wb") as handle:
        handle.write(struct.pack("<ii", precision, len(patches)))
        handle.write(struct.pack("<d", time_s))
        handle.write(struct.pack("<i", -1))
        handle.write(struct.pack("<d", -1.0))
        handle.write(struct.pack("<ii", mode, gridinfo))
        handle.write(created[:25])
        for patch in patches:
            ni, nj, nk = patch.data.shape
            handle.write(struct.pack("<dd", patch.h_m, patch.zmin_m))
            handle.write(struct.pack("<6i", 1, ni, 1, nj, 1, nk))
        for patch in patches:
            # i fastest: Fortran order over [i, j, k].
            handle.write(np.asarray(patch.data, dtype=value).tobytes(order="F"))
        for patch in patches:
            if patch.z_m is not None:
                handle.write(np.asarray(patch.z_m, dtype=value).tobytes(order="F"))
    return path


def write_usgs(
    path: Path,
    station: str,
    times_s: npt.NDArray[np.floating],
    values: npt.NDArray[np.floating],
    variables: Literal["displacement", "velocity"] = "displacement",
) -> Path:
    """Write an SW4 USGS text receiver file in SW4's x, y, z components.

    Parameters
    ----------
    path : Path
        The file.
    station : str
        The station (file) name.
    times_s : np.ndarray
        ``(n,)`` sample times (s).
    values : np.ndarray
        ``(n, 3)`` samples, SW4 components x, y, z.
    variables : {"displacement", "velocity"}
        The receiver's ``variables`` setting, which names the columns.

    Returns
    -------
    Path
        The written file.
    """
    unit = "m" if variables == "displacement" else "m/s"
    lines = [
        "# Author: SW4",
        "# Scenario: test",
        "# Date: UTC  12/04/2026:19:25:48.000",
        "# Bandwith (Hz): 1.234000e+00",
        f"# Station: {station}",
        "# Target location (WGS84 longitude, latitude) (deg): 1.720000e+02 -4.350000e+01",
        "# Actual location (WGS84 longitude, latitude) (deg): 1.720000e+02 -4.350000e+01",
        "# Distance from target to actual location (m): 0.000000e+00",
        "# nColumns: 4",
        "# Column 1: Time (s)",
        f"# Column 2: X {variables} ({unit})",
        f"# Column 3: Y {variables} ({unit})",
        f"# Column 4: Z {variables} ({unit})",
    ]
    for t, row in zip(times_s, values, strict=True):
        lines.append(f"{t:e}" + "".join(f" {v:24.17e}" for v in row))
    path.write_text("\n".join(lines) + "\n")
    return path


def write_sw4_input(path: Path, commands: Sequence[str]) -> Path:
    """Write an SW4 input file, one command per line, after a comment header.

    Parameters
    ----------
    path : Path
        The input file.
    commands : Sequence[str]
        The command lines.

    Returns
    -------
    Path
        The written file.
    """
    header = ["# Fake SW4 case for sim_vis_3d tests.", ""]
    path.write_text("\n".join([*header, *commands, ""]))
    return path


def _cycle_name(cycle: int) -> str:
    """SW4's zero-padded cycle (``Image3D::compute_file_suffix``)."""
    digits = len(str(analytic.N_STEPS))
    return str(cycle).rjust(digits, "0")


def write_fake_case(
    directory: Path,
    *,
    zfp: Literal["reversible", "accuracy"] | None = None,
    topography: bool = False,
    source: Literal["rupture", "point_step", "point_pulse"] = "rupture",
    field: Literal["velocity", "step"] | None = None,
    patches: int = 1,
    precision: int = 4,
    buffer_interval: int = 10,
) -> FakeCase:
    """Write a complete fake SW4 case: input, ``.ssi``, volimages, receivers.

    The ``.ssi`` covers `analytic`'s NI x NJ x NK nodes from `analytic.ORIGIN_M`
    over NT frames, inside a domain of `analytic.DOMAIN_M`.

    Parameters
    ----------
    directory : Path
        Where to write; the input file is ``case.in`` and outputs go in
        ``output/``.
    zfp : {"reversible", "accuracy"} | None
        ZFP mode of the ``.ssi`` (``zfp-reversible=1`` or
        ``zfp-accuracy=ZFP_ACCURACY_M_S``), or None for uncompressed.
    topography : bool
        Write a curvilinear top grid (``z coordinates`` and a curvilinear
        volimage patch). Implies two patches.
    source : {"rupture", "point_step", "point_pulse"}
        The source command: ``rupturehdf5``, or a point ``source`` with a
        step-like (``GaussianInt``) or pulse-like (``Gaussian``) time function.
    field : {"velocity", "step"} | None
        The field to write; by default what SW4 would write for `source`:
        the plane-wave velocity for a rupture or a pulse, the step-like
        displacement for a step.
    patches : int
        Volimage patches: 1 (one grid) or 2 (mesh refinement at
        `analytic.REFINEMENT_Z_M`).
    precision : int
        4 or 8 bytes per value.
    buffer_interval : int
        ``bufferInterval`` of the ``ssioutput`` command.

    Returns
    -------
    FakeCase
        What was written.
    """
    if topography:
        patches = 2
    if field is None:
        field = "step" if source == "point_step" else "velocity"
    function: Field = (
        analytic.step_displacement if field == "step" else analytic.velocity
    )
    output = directory / "output"
    output.mkdir(parents=True, exist_ok=True)

    h = analytic.H_M
    x0, y0, z0 = analytic.ORIGIN_M
    ni, nj, nk = analytic.NI, analytic.NJ, analytic.NK
    window = (x0, x0 + (ni - 1) * h, y0, y0 + (nj - 1) * h, z0 + (nk - 1) * h)
    n_global = [round(extent / h) + 1 for extent in analytic.DOMAIN_M]
    box = [
        sw4_box_indices(window[0], window[1], h, n_global[0]),
        sw4_box_indices(window[2], window[3], h, n_global[1]),
    ]
    assert [b - a + 1 for a, b in box] == [ni, nj]

    # Nodes of the .ssi and the top grid.
    i, j, k = np.meshgrid(np.arange(ni), np.arange(nj), np.arange(nk), indexing="ij")
    x, y, z = analytic.node_xyz(i, j, k)
    nk_top = round(analytic.REFINEMENT_Z_M / h) + 1
    z_coordinates = None
    if topography:
        z = analytic.curvilinear_z(x, y, k, nk_top)
        z_coordinates = z
    t = analytic.frame_times()[:, None, None, None]
    values = function(t, x, y, z)

    compression: dict[str, object] | None = None
    compression_option = ""
    effective_buffer = buffer_interval
    if zfp is not None:
        if zfp == "reversible":
            compression = dict(hdf5plugin.Zfp(reversible=True))
            compression_option = " zfp-reversible=1"
        else:
            compression = dict(hdf5plugin.Zfp(accuracy=ZFP_ACCURACY_M_S))
            compression_option = f" zfp-accuracy={ZFP_ACCURACY_M_S:g}"
        if effective_buffer == 1:
            effective_buffer = 100  # parseInputFile.C: compression forces 100
    chunks = (
        None
        if zfp is None
        else sw4_chunk_shape(box, n_global[:2], nk, effective_buffer)
    )
    ssi_path = write_ssi(
        output / "vol.ssi",
        values,
        h_m=h,
        origin_m=analytic.ORIGIN_M,
        azimuth_deg=analytic.AZIMUTH_DEG,
        lon_lat=analytic.LON_LAT,
        dt_s=analytic.SOLVER_DT_S,
        chunks=chunks,
        compression=compression,
        precision=precision,
        z_coordinates=z_coordinates,
    )

    # Volimages: the whole domain, coarsest grid first.
    volimages = {}
    for mode, material in analytic_material().items():
        grids = _volimage_patches(material, patches, topography, n_global)
        path = output / f"material.cycle={_cycle_name(0)}.{mode}.3Dimg"
        volimages[mode] = write_volimage(
            path, VOLIMAGE_MODES[mode], grids, precision=precision
        )

    # Receivers at every solver step from t = 0.
    receivers = {}
    times = np.arange(analytic.N_STEPS + 1) * analytic.SOLVER_DT_S
    rec_lines = []
    for name, (ri, rj, rk) in RECEIVER_NODES.items():
        rx, ry, rz = analytic.node_xyz(ri, rj, rk)
        if topography:
            rk = 0
            rz = analytic.curvilinear_z(rx, ry, 0, nk_top)
            where = f"x={float(rx):g} y={float(ry):g} depth=0"
        else:
            where = f"x={float(rx):g} y={float(ry):g} z={float(rz):g}"
        rec_lines.append(
            f"rec {where} file={name} usgsformat=1 sacformat=0 variables=displacement"
        )
        receivers[name] = write_usgs(
            output / f"{name}.txt",
            name,
            times,
            function(times[:, None], rx, ry, rz)[:, 0],
        )

    lon, lat = analytic.LON_LAT
    commands = [
        "fileio path=output verbose=2",
        (
            "grid proj=tmerc ellps=GRS80 lon_p=173.0 lat_p=0.0 scale=0.9996"
            f" x={analytic.DOMAIN_M[0]:g} y={analytic.DOMAIN_M[1]:g}"
            f" z={analytic.DOMAIN_M[2]:g} h={h:g} az={analytic.AZIMUTH_DEG:g}"
            f" lon={lon:g} lat={lat:g}"
        ),
        f"time t={analytic.T_END_S:g}",
    ]
    if patches == 2:
        commands.append(f"refinement zmax={analytic.REFINEMENT_Z_M:g}")
    if topography:
        commands.append(
            f"topography input=gaussian zmax={analytic.REFINEMENT_Z_M:g} order=3"
            " gaussianAmp=300 gaussianXc=10000 gaussianYc=9000"
            " gaussianLx=2121.3 gaussianLy=2121.3"
        )
    if source == "rupture":
        commands.append("rupturehdf5 file=inputs/rupture_sw4.h5")
        commands.append("prefilter order=4 passes=2 fc2=0.558235 type=lowpass")
    else:
        kind = "GaussianInt" if source == "point_step" else "Gaussian"
        commands.append(
            "source x=10000 y=10000 z=2000 m0=1e15 mxx=1 myy=1 mzz=1"
            f" t0=1.0 freq=6.0 type={kind}"
        )
    commands.append(
        f"ssioutput file=vol precision={precision}"
        f" dumpInterval={analytic.DUMP_INTERVAL} bufferInterval={buffer_interval}"
        f" xmin={window[0]:g} xmax={window[1]:g} ymin={window[2]:g}"
        f" ymax={window[3]:g} depth={window[4]:g}{compression_option}"
    )
    for mode in volimages:
        precision_name = "float" if precision == 4 else "double"
        commands.append(
            f"volimage mode={mode} file=material cycle=0 precision={precision_name}"
        )
    commands.extend(rec_lines)
    input_path = write_sw4_input(directory / "case.in", commands)
    return FakeCase(
        input_path=input_path,
        output_dir=output,
        ssi_path=ssi_path,
        volimages=volimages,
        receivers=receivers,
        field=function,
        zfp=zfp,
        topography=topography,
        patches=patches,
        precision=precision,
        buffer_interval=effective_buffer,
        chunks=chunks,
    )


def analytic_material() -> dict[str, Callable[..., npt.NDArray[np.float64]]]:
    """Return the material functions the fake volimages hold, by SW4 mode name.

    Returns
    -------
    dict[str, Callable]
        ``s`` (Vs), ``p`` (Vp) and ``rho``, each a function of SW4 x, y, z.
    """
    return {"s": analytic.vs, "p": analytic.vp, "rho": analytic.rho}


def _volimage_patches(
    function: Callable[..., npt.NDArray[np.float64]],
    patches: int,
    topography: bool,
    n_global: Sequence[int],
) -> list[Patch]:
    """The volimage grids of the fake case, coarsest first, holding `function`."""
    h = analytic.H_M
    nx, ny, nz = n_global
    if patches == 1:
        i, j, k = np.meshgrid(
            np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
        )
        return [Patch(h, 0.0, function(i * h, j * h, k * h))]
    # Coarse Cartesian grid below the refinement interface, at twice the spacing.
    zr = analytic.REFINEMENT_Z_M
    coarse = 2 * h
    nkc = round((analytic.DOMAIN_M[2] - zr) / coarse) + 1
    nxc, nyc = (nx - 1) // 2 + 1, (ny - 1) // 2 + 1
    i, j, k = np.meshgrid(np.arange(nxc), np.arange(nyc), np.arange(nkc), indexing="ij")
    grids = [Patch(coarse, zr, function(i * coarse, j * coarse, zr + k * coarse))]
    # Top grid, Cartesian or curvilinear.
    nk_top = round(zr / h) + 1
    i, j, k = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nk_top), indexing="ij"
    )
    if topography:
        z = analytic.curvilinear_z(i * h, j * h, k, nk_top)
        grids.append(Patch(h, float(z.min()), function(i * h, j * h, z), z_m=z))
    else:
        grids.append(Patch(h, 0.0, function(i * h, j * h, k * h)))
    return grids


# ==========================================================================
# All grids (ssioutput grids=all, ucgmsim/sw4 PR 49)
# ==========================================================================

MAG_DATASET = "mag ijk layout"
"""SW4's ``mode=mag`` dataset name."""


@dataclasses.dataclass(frozen=True)
class GridSpec:
    """One SW4 grid of a fake all-grid stack, listed from the top down."""

    h_m: float
    """Grid spacing (m)."""
    z_bottom_m: float
    """z of the grid's bottom interface (m, flat)."""
    curvilinear: bool = False
    """Whether the grid is curvilinear (it then follows the topography)."""


DEFAULT_STACK = (
    GridSpec(200.0, 1000.0, curvilinear=True),
    GridSpec(400.0, 2600.0),
    GridSpec(800.0, 5800.0),
)
"""A curvilinear 200 m top grid over a hill, then Cartesian 400 m and 800 m
grids (2:1 refinement at both interfaces)."""

ALLGRIDS_WINDOW = (6100.0, 13900.0, 6100.0, 13100.0)
"""``xmin, xmax, ymin, ymax`` of the fake all-grid ``ssioutput`` (m): snapped per
grid, it gives each grid a different lateral window (the 800 m grid starts at
x = 5600 m, the others at 6000 m)."""

ALLGRIDS_TIME_SHIFT_S = 2.0
"""The fake all-grid field is `analytic.velocity` at t + this, so a few frames
already hold the wave."""


@dataclasses.dataclass(frozen=True)
class WrittenGrid:
    """What `write_fake_allgrids_case` wrote for one grid."""

    sw4_index: int
    h_m: float
    curvilinear: bool
    index_start: tuple[int, int, int]
    origin_m: tuple[float, float, float]
    shape: tuple[int, int, int]
    z_m: npt.NDArray[np.float64]
    """``(ni, nj, nk)`` true z of every written node (m)."""
    x_m: npt.NDArray[np.float64]
    """``(ni,)`` x of the written nodes (m)."""
    y_m: npt.NDArray[np.float64]
    """``(nj,)`` y of the written nodes (m)."""


@dataclasses.dataclass(frozen=True)
class FakeAllGridsCase:
    """The files `write_fake_allgrids_case` wrote and how."""

    input_path: Path
    output_dir: Path
    ssi_path: Path
    volimages: Mapping[str, Path]
    grids: Sequence[WrittenGrid]
    """Top first, downwards."""
    mode: str
    nt: int
    times_s: npt.NDArray[np.float64]
    """``(nt,)`` frame times (s) the field was evaluated at, before the shift."""


def _interfaces(
    stack: Sequence[GridSpec], x: npt.ArrayLike, y: npt.ArrayLike, topography: bool
) -> list[npt.NDArray[np.float64]]:
    """z of the top surface of every grid and of the bottom of the last."""
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    hill = analytic.topography_z(x, y) if topography else np.zeros_like(x)
    surfaces: list[npt.NDArray[np.float64]] = [np.asarray(hill, np.float64)]
    for n, spec in enumerate(stack):
        below_curvilinear = n + 1 < len(stack) and stack[n + 1].curvilinear
        surfaces.append(
            np.asarray(
                spec.z_bottom_m + (0.5 * hill if below_curvilinear else 0.0 * hill),
                np.float64,
            )
        )
    return surfaces


def _grid_z(
    stack: Sequence[GridSpec],
    n: int,
    x: npt.NDArray,
    y: npt.NDArray,
    k: npt.NDArray,
    nk: int,
    topography: bool,
) -> npt.NDArray[np.float64]:
    """True z of nodes of grid `n` (k counted from the grid's top)."""
    spec = stack[n]
    top_nominal = 0.0 if n == 0 else stack[n - 1].z_bottom_m
    if not spec.curvilinear:
        return np.broadcast_to(
            top_nominal + k * spec.h_m, np.broadcast_shapes(x.shape, k.shape)
        ).astype(np.float64)
    surfaces = _interfaces(stack, x, y, topography)
    upper, lower = surfaces[n], surfaces[n + 1]
    return upper + (k / (nk - 1)) * (lower - upper)


def write_fake_allgrids_case(
    directory: Path,
    *,
    stack: Sequence[GridSpec] = DEFAULT_STACK,
    topography: bool = True,
    mode: Literal["vel", "mag"] = "vel",
    zfp: bool = False,
    nt: int = 8,
    depth_m: float | None = None,
    buffer_interval: int = 4,
    with_volimages: bool = True,
) -> FakeAllGridsCase:
    """Write a fake SW4 run with an ``ssioutput grids=all`` file.

    The layout follows the SW4 user guide of ucgmsim/sw4 PR 49: the top grid at
    the root (with the root's grid attributes), every other grid g in group
    ``grid<g>`` (g = SW4 index, 0 the coarsest and deepest), each window
    snapped to the grid's own nodes, interface layers written in both grids.

    Parameters
    ----------
    directory : Path
        Where to write (``case.in`` and ``output/``).
    stack : Sequence[GridSpec], optional
        The grids from the top down.
    topography : bool, optional
        A Gaussian hill (`analytic.topography_z`) on the free surface; needs
        a curvilinear top grid.
    mode : {"vel", "mag"}, optional
        Three components or |u| only.
    zfp : bool, optional
        Compress with ZFP accuracy `ZFP_ACCURACY_M_S`, chunked as SW4 does.
    nt : int, optional
        Frames.
    depth_m : float or None, optional
        ``ssioutput depth``; the bottom of the stack by default.
    buffer_interval : int, optional
        SW4's ``bufferInterval`` (the time edge of compressed chunks).
    with_volimages : bool, optional
        Also write the s, p and rho volimages of every grid.

    Returns
    -------
    FakeAllGridsCase
        What was written.
    """
    output = directory / "output"
    output.mkdir(parents=True, exist_ok=True)
    depth = stack[-1].z_bottom_m if depth_m is None else depth_m
    domain = (analytic.DOMAIN_M[0], analytic.DOMAIN_M[1], stack[-1].z_bottom_m)
    xmin, xmax, ymin, ymax = ALLGRIDS_WINDOW
    times = (np.arange(nt, dtype=np.float64) + 1) * analytic.FRAME_DT_S
    n_grids = len(stack)
    written: list[WrittenGrid] = []
    data: list[npt.NDArray[np.float64]] = []
    for n, spec in enumerate(stack):
        h = spec.h_m
        top_nominal = 0.0 if n == 0 else stack[n - 1].z_bottom_m
        nk_grid = round((spec.z_bottom_m - top_nominal) / h) + 1
        n_global = [round(extent / h) + 1 for extent in domain[:2]]
        box = [
            sw4_box_indices(xmin, xmax, h, n_global[0]),
            sw4_box_indices(ymin, ymax, h, n_global[1]),
        ]
        k_count = nk_grid
        for kk in range(nk_grid):
            if top_nominal + kk * h >= depth:
                k_count = kk + 1
                break
        if top_nominal >= depth:
            break
        ni, nj = (b - a + 1 for a, b in box)
        x = (box[0][0] - 1 + np.arange(ni, dtype=np.float64)) * h
        y = (box[1][0] - 1 + np.arange(nj, dtype=np.float64)) * h
        gx, gy, gk = np.meshgrid(x, y, np.arange(k_count), indexing="ij")
        z = _grid_z(stack, n, gx, gy, gk.astype(np.float64), nk_grid, topography)
        values = analytic.velocity(
            times[:, None, None, None] + ALLGRIDS_TIME_SHIFT_S, gx, gy, z
        )
        if mode == "mag":
            values = np.sqrt(np.sum(values**2, axis=-1, keepdims=True))
        data.append(values)
        written.append(
            WrittenGrid(
                sw4_index=n_grids - 1 - n,
                h_m=h,
                curvilinear=spec.curvilinear,
                index_start=(box[0][0], box[1][0], 1),
                origin_m=(float(x[0]), float(y[0]), top_nominal),
                shape=(ni, nj, k_count),
                z_m=np.ascontiguousarray(z),
                x_m=x,
                y_m=y,
            )
        )

    dtype = np.dtype("<f4")
    compression = dict(hdf5plugin.Zfp(accuracy=ZFP_ACCURACY_M_S)) if zfp else None
    names = (MAG_DATASET,) if mode == "mag" else VEL_DATASETS
    ssi_path = output / "vol.ssi"
    top = written[0]
    with h5py.File(ssi_path, "w", libver="latest") as handle:
        for name, values in (
            ("Grid lon-lat origin", analytic.LON_LAT),
            ("Grid azimuth", [analytic.AZIMUTH_DEG]),
            ("ESSI xyz grid spacing", [top.h_m]),
            ("ESSI xyz origin", top.origin_m),
            ("time start", [analytic.SOLVER_DT_S]),
            ("timestep", [analytic.SOLVER_DT_S]),
        ):
            handle.create_dataset(name, data=np.asarray(values, dtype="<f8"))
        handle.attrs["number of grids"] = np.asarray([len(written)], np.int32)
        handle.attrs["grids"] = np.asarray(
            sorted(g.sw4_index for g in written), np.int32
        )
        handle.attrs["top grid"] = np.asarray([top.sw4_index], np.int32)
        handle.attrs["grid layout"] = np.bytes_(
            "SW4 grid g=0 is the coarsest/deepest (fake, sim_vis_3d tests)."
        )
        for grid, values in zip(written, data, strict=True):
            group = (
                handle if grid is top else handle.create_group(f"grid{grid.sw4_index}")
            )
            group.attrs["grid index"] = np.asarray([grid.sw4_index], np.int32)
            group.attrs["grid spacing"] = np.asarray([grid.h_m], np.float64)
            group.attrs["index start"] = np.asarray(grid.index_start, np.int32)
            group.attrs["index count"] = np.asarray(grid.shape, np.int32)
            group.attrs["origin"] = np.asarray(grid.origin_m, np.float64)
            group.attrs["curvilinear"] = np.asarray([int(grid.curvilinear)], np.int32)
            if not grid.curvilinear:
                group.attrs["z first"] = np.asarray([grid.z_m[0, 0, 0]], np.float64)
                group.attrs["z last"] = np.asarray([grid.z_m[0, 0, -1]], np.float64)
            kwargs: dict[str, object] = {}
            if compression is not None:
                ni, nj, nk = grid.shape
                kwargs = {
                    "chunks": (min(buffer_interval, nt), min(ni, 16), min(nj, 12), nk),
                    **compression,
                }
            for c, name in enumerate(names):
                group.create_dataset(
                    name, data=np.asarray(values[..., c], dtype=dtype), **kwargs
                )
            if grid.curvilinear:
                group.create_dataset("z coordinates", data=grid.z_m.astype(dtype))

    volimages: dict[str, Path] = {}
    if with_volimages:
        for mode_name, material in analytic_material().items():
            patches = []
            for n in reversed(range(n_grids)):
                spec = stack[n]
                h = spec.h_m
                top_nominal = 0.0 if n == 0 else stack[n - 1].z_bottom_m
                nk_grid = round((spec.z_bottom_m - top_nominal) / h) + 1
                nx, ny = (round(extent / h) + 1 for extent in domain[:2])
                gx, gy, gk = np.meshgrid(
                    np.arange(nx) * h,
                    np.arange(ny) * h,
                    np.arange(nk_grid, dtype=np.float64),
                    indexing="ij",
                )
                z = _grid_z(stack, n, gx, gy, gk, nk_grid, topography)
                patches.append(
                    Patch(
                        h,
                        float(z.min()) if spec.curvilinear else top_nominal,
                        material(gx, gy, z),
                        z_m=z if spec.curvilinear else None,
                    )
                )
            path = output / f"material.cycle={_cycle_name(0)}.{mode_name}.3Dimg"
            volimages[mode_name] = write_volimage(
                path, VOLIMAGE_MODES[mode_name], patches
            )

    lon, lat = analytic.LON_LAT
    commands = [
        "fileio path=output verbose=2",
        (
            "grid proj=tmerc ellps=GRS80 lon_p=173.0 lat_p=0.0 scale=0.9996"
            f" x={domain[0]:g} y={domain[1]:g} z={domain[2]:g}"
            f" h={stack[-1].h_m:g} az={analytic.AZIMUTH_DEG:g} lon={lon:g} lat={lat:g}"
        ),
        f"time t={nt * analytic.FRAME_DT_S:g}",
        *(f"refinement zmax={spec.z_bottom_m:g}" for spec in stack[:-1]),
        "rupturehdf5 file=inputs/rupture_sw4.h5",
        "prefilter order=4 passes=2 fc2=0.558235 type=lowpass",
        (
            f"ssioutput file=vol grids=all mode={mode} precision=4"
            f" dumpInterval={analytic.DUMP_INTERVAL} bufferInterval={buffer_interval}"
            f" xmin={xmin:g} xmax={xmax:g} ymin={ymin:g} ymax={ymax:g} depth={depth:g}"
            + (f" zfp-accuracy={ZFP_ACCURACY_M_S:g}" if zfp else "")
        ),
    ]
    if topography:
        commands.insert(
            3,
            f"topography input=gaussian zmax={stack[0].z_bottom_m:g} order=3"
            " gaussianAmp=300 gaussianXc=10000 gaussianYc=9000"
            " gaussianLx=2121.3 gaussianLy=2121.3",
        )
    for mode_name in volimages:
        commands.append(
            f"volimage mode={mode_name} file=material cycle=0 precision=float"
        )
    input_path = write_sw4_input(directory / "case.in", commands)
    return FakeAllGridsCase(
        input_path=input_path,
        output_dir=output,
        ssi_path=ssi_path,
        volimages=volimages,
        grids=written,
        mode=mode,
        nt=nt,
        times_s=times,
    )
