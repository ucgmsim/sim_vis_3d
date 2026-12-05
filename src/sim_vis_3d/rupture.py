"""Rupture products from a rupture_generator fields file (DESIGN.md §6).

``prepare`` reads the fields file that rupture_generator wrote for the run, and
turns it into what the scene store holds under ``/rupture``: each segment as
unshared quads in world kilometres with per-cell slip so far on the store's
slip-frame times, the moment rate under each rigidity, the hypocentre and the
isochrones of rupture onset. A reader of the store, Python or not, uses these
as they are.

The fields file is read with xarray directly, so this package does not depend
on rupture_generator (a setuptools-rust build). Its layout, from
``rupture_generator/formats/fields.py`` (``format_version`` 1):

- root attributes ``format_version``, ``crs`` (WKT) and, when there is one,
  the hypocentre as ``hypocentre_segment``, ``hypocentre_strike_km`` and
  ``hypocentre_dip_km``; the root variable ``segment`` names the segments in
  drawing order, the order the SRF and so SW4 take them in;
- one group per segment, with cell fields on ``(dip, strike)`` (``occupied``,
  ``slip_m``, ``onset_s``, ``rake_deg``, ``area_km2``, ``shear_speed_km_s``,
  ``density_g_cm3``, ``pulse_offset``, ``pulse_samples``), the nodes
  ``nodes_km`` on ``(node_dip, node_strike, axis)`` as east, north and depth
  (down) in kilometres in the root CRS, the pulses ``slip_rate_m_s`` on
  ``sample`` and the pulse interval in the attribute ``dt_s``. Cell (a, b)
  slips at ``slip_rate_m_s[pulse_offset[a, b]:][:pulse_samples[a, b]]``, one
  sample every ``dt_s`` from its ``onset_s``.

Parts are ported from ``rupture_generator/view.py`` (slip so far by prefix
sums, the isochrone contouring and its round contour levels) and
``rupture_generator/formats/srf.py`` (the hypocentre on its chart); each port
says so where it is.

Positions follow DESIGN.md §3: fields-file CRS to SW4's projection with
pyproj, de-rotated into SW4's frame, then the world frame X = y/1000,
Y = x/1000, Z = -z/1000 (km), so points below the free surface have
negative Z.
"""

from __future__ import annotations

import itertools
import math
import tomllib
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from sim_vis_3d.geometry import NodeGrid, Sw4Georef, sw4_to_world_km
from sim_vis_3d.store.api import RuptureProducts, SegmentQuads
from sim_vis_3d.sw4.case import PrefilterSpec
from sim_vis_3d.sw4.filter import precursor_s, sw4_prefilter
from sim_vis_3d.sw4.filter import prefilter_moment_rate as sw4_prefilter_moment_rate

FIELDS_FORMAT_VERSION: Final = 1
"""The fields-file ``format_version`` this module reads; others are refused."""

M_PER_KM: Final = 1000.0
"""Metres per kilometre."""

M2_PER_KM2: Final = 1.0e6
"""Square metres per square kilometre."""

PA_PER_KM_S_SQUARED_G_CM3: Final = 1.0e9
"""Pascals per (g cm^-3)(km s^-1)^2: rigidity from a 1-D velocity model's units."""

CONTOUR_STEPS_S: Final = (
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    60.0,
    120.0,
    300.0,
)
"""Isochrone spacings on offer (s), from ``rupture_generator/view.py``: round
numbers, so the gap between two lines needs no arithmetic."""

TARGET_CONTOURS: Final = 10
"""Most isochrones a fault carries before they stop being separable, from
``rupture_generator/view.py``."""

_SAMPLES_PER_BLOCK: Final = 1 << 22
"""Pulse samples binned at once by `moment_rate`, which bounds its memory."""


class FieldsFileError(ValueError):
    """A file is not a fields file this module can read."""


@dataclass(frozen=True)
class RuptureSegment:
    """One segment of a rupture, as the fields file stores it.

    Cell arrays are ``(nd, ns)`` over (dip, strike), in the file's units, and
    hold the file's values at unoccupied cells too; only occupied cells are
    used.
    """

    name: str
    """The segment's name, which is also its group in the fields file."""
    nodes_km: NDArray[np.float64]
    """Cell corners ``(nd + 1, ns + 1, 3)``: east, north (km, file CRS) and
    depth (km, positive down)."""
    occupied: NDArray[np.bool_]
    """Whether each cell is on the fault ``(nd, ns)``."""
    slip_m: NDArray[np.float64]
    """Final slip of each cell (m)."""
    onset_s: NDArray[np.float64]
    """Rupture onset of each cell (s); SW4 time, as SW4 takes it for TINIT."""
    rake_deg: NDArray[np.float64]
    """Rake of each cell (degrees)."""
    area_km2: NDArray[np.float64]
    """Area of each cell (km^2)."""
    shear_speed_km_s: NDArray[np.float64]
    """The generator's shear speed at each cell (km/s)."""
    density_g_cm3: NDArray[np.float64]
    """The generator's density at each cell (g/cm^3)."""
    pulse_offset: NDArray[np.int64]
    """Index of each cell's first pulse sample in `slip_rate_m_s`."""
    pulse_samples: NDArray[np.int64]
    """Number of pulse samples of each cell; 0 for a cell with no pulse."""
    slip_rate_m_s: NDArray[np.float32]
    """Every pulse end to end, C order over (dip, strike) (m/s)."""
    dt_s: float
    """Interval between pulse samples (s)."""

    @property
    def shape(self) -> tuple[int, int]:
        """The segment's cells along dip and along strike.

        Returns
        -------
        tuple[int, int]
            ``(nd, ns)``.
        """
        return (int(self.occupied.shape[0]), int(self.occupied.shape[1]))

    @property
    def cell_ij(self) -> NDArray[np.int64]:
        """The (dip, strike) index of each occupied cell.

        Returns
        -------
        NDArray[np.int64]
            ``(Nc, 2)``, in C order over (dip, strike).
        """
        return np.argwhere(self.occupied)


@dataclass(frozen=True)
class Rupture:
    """A rupture read from a fields file."""

    segments: tuple[RuptureSegment, ...]
    """The segments, in the file's segment order (SW4's source order)."""
    crs_wkt: str
    """WKT of the CRS the nodes' east and north are in."""
    hypocentre: tuple[str, float, float] | None
    """The hypocentre as (segment, distance along strike, distance down dip),
    distances in km along the chart's top row and first column, or None."""
    format_version: int = FIELDS_FORMAT_VERSION
    """The file's ``format_version``."""
    run_record: str | None = None
    """The generator's run record (TOML), if the file holds one."""

    @property
    def dt_s(self) -> float:
        """The pulse interval, which every segment shares.

        Returns
        -------
        float
            The interval (s).
        """
        return self.segments[0].dt_s

    def segment(self, name: str) -> RuptureSegment:
        """Find a segment by name.

        Parameters
        ----------
        name : str
            The segment's name.

        Returns
        -------
        RuptureSegment
            The segment.

        Raises
        ------
        KeyError
            If the rupture has no such segment.
        """
        for seg in self.segments:
            if seg.name == name:
                return seg
        raise KeyError(f"the rupture has no segment {name!r}")

    def recorded_magnitude(self) -> float | None:
        """Read the target magnitude from the run record.

        Returns
        -------
        float or None
            ``[source] magnitude`` of the run record, or None if the file
            has no record or the record no single magnitude (a per-fault
            source, say).
        """
        if self.run_record is None:
            return None
        source = tomllib.loads(self.run_record).get("source", {})
        magnitude = source.get("magnitude")
        return None if magnitude is None else float(magnitude)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def read_rupture(path: Path) -> Rupture:
    """Read a rupture_generator fields file.

    Parameters
    ----------
    path : Path
        The fields file (``.h5`` or ``.nc``).

    Returns
    -------
    Rupture
        The rupture.

    Raises
    ------
    FieldsFileError
        If the file has no ``format_version``, another version than
        `FIELDS_FORMAT_VERSION`, lacks a variable this module needs, or its
        segments' pulse intervals differ.
    """
    path = Path(path)
    with xr.open_datatree(path, engine="h5netcdf") as tree:
        root = tree.dataset
        if "format_version" not in root.attrs:
            raise FieldsFileError(f"{path} has no format_version; not a fields file")
        version = int(root.attrs["format_version"])
        if version != FIELDS_FORMAT_VERSION:
            raise FieldsFileError(
                f"{path} is a version {version} fields file; this reads version"
                f" {FIELDS_FORMAT_VERSION}"
            )
        try:
            names = [str(name) for name in root["segment"].values]
            segments = tuple(_read_segment(name, tree[name].dataset) for name in names)
            crs_wkt = str(root.attrs["crs"])
        except KeyError as error:
            raise FieldsFileError(
                f"{path} has no {error}; not a fields file"
            ) from error
        hypocentre = (
            (
                str(root.attrs["hypocentre_segment"]),
                float(root.attrs["hypocentre_strike_km"]),
                float(root.attrs["hypocentre_dip_km"]),
            )
            if "hypocentre_segment" in root.attrs
            else None
        )
        record = root.attrs.get("run_record")
    if not segments:
        raise FieldsFileError(f"{path} has no segments")
    intervals = {seg.dt_s for seg in segments}
    if len(intervals) != 1:
        raise FieldsFileError(
            f"{path}'s segments have different pulse intervals {sorted(intervals)} s"
        )
    return Rupture(
        segments=segments,
        crs_wkt=crs_wkt,
        hypocentre=hypocentre,
        format_version=version,
        run_record=None if record is None else str(record),
    )


def _read_segment(name: str, group: xr.Dataset) -> RuptureSegment:
    """One segment's group as a `RuptureSegment`."""

    def _cells(variable: str) -> NDArray[np.float64]:
        """One cell field, as float64."""
        return np.asarray(group[variable].values, dtype=np.float64)

    return RuptureSegment(
        name=name,
        nodes_km=np.asarray(group["nodes_km"].values, dtype=np.float64),
        occupied=np.asarray(group["occupied"].values).astype(bool),
        slip_m=_cells("slip_m"),
        onset_s=_cells("onset_s"),
        rake_deg=_cells("rake_deg"),
        area_km2=_cells("area_km2"),
        shear_speed_km_s=_cells("shear_speed_km_s"),
        density_g_cm3=_cells("density_g_cm3"),
        pulse_offset=np.asarray(group["pulse_offset"].values, dtype=np.int64),
        pulse_samples=np.asarray(group["pulse_samples"].values, dtype=np.int64),
        slip_rate_m_s=np.asarray(group["slip_rate_m_s"].values, dtype=np.float32),
        dt_s=float(group.attrs["dt_s"]),
    )


# --------------------------------------------------------------------------
# Positions and quads
# --------------------------------------------------------------------------


def file_to_world_km(
    points_km: NDArray, georef: Sw4Georef, crs_wkt: str
) -> NDArray[np.float64]:
    """Take fields-file points to the world frame.

    Parameters
    ----------
    points_km : NDArray
        ``(..., 3)`` east, north (km, in `crs_wkt`) and depth (km, down).
    georef : Sw4Georef
        SW4's georeference.
    crs_wkt : str
        The fields file's CRS.

    Returns
    -------
    NDArray[np.float64]
        ``(..., 3)`` world X, Y, Z (km), Z negative below the surface.
    """
    points = np.asarray(points_km, dtype=np.float64)
    flat = points.reshape(-1, 3)
    x_m, y_m = georef.crs_to_sw4(flat[:, 0] * M_PER_KM, flat[:, 1] * M_PER_KM, crs_wkt)
    sw4 = np.stack(
        [np.asarray(x_m, float), np.asarray(y_m, float), flat[:, 2] * M_PER_KM],
        axis=-1,
    )
    return np.asarray(sw4_to_world_km(sw4), dtype=np.float64).reshape(points.shape)


def segment_nodes_world_km(
    seg: RuptureSegment, georef: Sw4Georef, crs_wkt: str
) -> NDArray[np.float64]:
    """Place a segment's nodes in the world frame.

    Parameters
    ----------
    seg : RuptureSegment
        The segment.
    georef : Sw4Georef
        SW4's georeference.
    crs_wkt : str
        The fields file's CRS.

    Returns
    -------
    NDArray[np.float64]
        ``(nd + 1, ns + 1, 3)`` world positions (km).
    """
    return file_to_world_km(seg.nodes_km, georef, crs_wkt)


def segment_quads(
    seg: RuptureSegment, georef: Sw4Georef, crs_wkt: str
) -> tuple[NDArray[np.float32], NDArray[np.uint32], NDArray[np.uint32]]:
    """Build a segment's unshared quads, one per occupied cell.

    As ``rupture_generator/view.py`` draws a fault: each occupied cell (a, b)
    has its own 4 vertices, at the true nodes (a, b), (a, b+1), (a+1, b+1)
    and (a+1, b), so neighbouring quads share positions but not vertices and
    each cell takes one flat colour. Each quad is the triangles (0, 1, 2) and
    (0, 2, 3) of its vertices, so every triangle winds the same way.

    Parameters
    ----------
    seg : RuptureSegment
        The segment.
    georef : Sw4Georef
        SW4's georeference.
    crs_wkt : str
        The fields file's CRS.

    Returns
    -------
    quad_vertices_km : NDArray[np.float32]
        ``(4 Nc, 3)`` world positions (km).
    triangles : NDArray[np.uint32]
        ``(2 Nc, 3)`` vertex indices, cell n's two triangles at rows 2n and
        2n + 1.
    cell_ij : NDArray[np.uint32]
        ``(Nc, 2)`` (dip, strike) index of each occupied cell, C order.
    """
    nodes = segment_nodes_world_km(seg, georef, crs_wkt)
    ij = seg.cell_ij
    a, b = ij[:, 0], ij[:, 1]
    corners = np.stack(
        [nodes[a, b], nodes[a, b + 1], nodes[a + 1, b + 1], nodes[a + 1, b]], axis=1
    )
    first = 4 * np.arange(len(ij), dtype=np.uint32)[:, None, None]
    triangles = (first + np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)).reshape(
        -1, 3
    )
    return (
        corners.reshape(-1, 3).astype(np.float32),
        triangles.astype(np.uint32),
        ij.astype(np.uint32),
    )


# --------------------------------------------------------------------------
# Slip history
# --------------------------------------------------------------------------


def _occupied_pulses(
    seg: RuptureSegment,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Pulse offsets, sample counts and onsets of the occupied cells, C order."""
    occupied = seg.occupied
    samples = np.where(occupied, seg.pulse_samples, 0)[occupied]
    offsets = np.clip(seg.pulse_offset[occupied], 0, seg.slip_rate_m_s.size)
    return offsets, samples, seg.onset_s[occupied]


def pulse_end_s(rupture: Rupture) -> float:
    """Find when the last pulse ends.

    Parameters
    ----------
    rupture : Rupture
        The rupture.

    Returns
    -------
    float
        The latest onset + samples x dt over cells with a pulse (s), or 0 if
        no cell has one.
    """
    end = 0.0
    for seg in rupture.segments:
        _, samples, onsets = _occupied_pulses(seg)
        slipping = samples > 0
        if slipping.any():
            end = max(
                end, float(np.max(onsets[slipping] + samples[slipping] * seg.dt_s))
            )
    return end


def slip_times(rupture: Rupture, frame_dt_s: float) -> NDArray[np.float64]:
    """Make the store's slip-frame times.

    Parameters
    ----------
    rupture : Rupture
        The rupture.
    frame_dt_s : float
        The frame interval (s).

    Returns
    -------
    NDArray[np.float64]
        ``(nr,)`` times 0, frame_dt, ..., up to the end of the last pulse
        rounded up to a frame (s).
    """
    frames = math.ceil(pulse_end_s(rupture) / frame_dt_s - 1e-9)
    return np.arange(max(frames, 0) + 1, dtype=np.float64) * frame_dt_s


def slip_so_far(seg: RuptureSegment, times_s: NDArray) -> NDArray[np.float32]:
    """Integrate each occupied cell's pulse up to each time.

    A port of ``rupture_generator/view.py``'s ``_slip_by``: one running sum,
    in double precision, over every pulse laid end to end; a cell's slip at
    time t is the difference across its own pulse up to the samples at or
    before t, times dt. Sample m of a cell counts from onset + m dt, so the
    slip is non-decreasing in time for non-negative slip rates and, once a
    pulse has ended, equals dt times the pulse's sum.

    Parameters
    ----------
    seg : RuptureSegment
        The segment.
    times_s : NDArray
        ``(nr,)`` times (s).

    Returns
    -------
    NDArray[np.float32]
        ``(nr, Nc)`` slip so far (m) of each occupied cell, C order.
    """
    offsets, lengths, onsets = _occupied_pulses(seg)
    integral = np.empty(seg.slip_rate_m_s.size + 1)
    integral[0] = 0.0
    np.cumsum(seg.slip_rate_m_s, dtype=np.float64, out=integral[1:])
    before = integral[offsets]
    times = np.asarray(times_s, dtype=np.float64)
    slip = np.empty((times.size, offsets.size), dtype=np.float32)
    for frame, time_s in enumerate(times):
        samples = np.floor((time_s - onsets) / seg.dt_s) + 1.0
        taken = np.clip(samples, 0, lengths).astype(np.int64)
        slip[frame] = (integral[offsets + taken] - before) * seg.dt_s
    return slip


# --------------------------------------------------------------------------
# Rigidity and moment
# --------------------------------------------------------------------------


def rigidity_generator(seg: RuptureSegment) -> NDArray[np.float64]:
    """Compute the generator's rigidity, rho Vs^2, from its 1-D medium.

    Parameters
    ----------
    seg : RuptureSegment
        The segment.

    Returns
    -------
    NDArray[np.float64]
        ``(nd, ns)`` rigidity (Pa).
    """
    return seg.density_g_cm3 * seg.shear_speed_km_s**2 * PA_PER_KM_S_SQUARED_G_CM3


def cell_centres_km(seg: RuptureSegment) -> NDArray[np.float64]:
    """Average each cell's corners, as rupture_generator's chart does.

    Parameters
    ----------
    seg : RuptureSegment
        The segment.

    Returns
    -------
    NDArray[np.float64]
        ``(nd, ns, 3)`` east, north (km, file CRS) and depth (km, down).
    """
    p = seg.nodes_km
    return 0.25 * (p[:-1, :-1] + p[:-1, 1:] + p[1:, 1:] + p[1:, :-1])


def rigidity_sw4(
    seg: RuptureSegment,
    vs: NDArray,
    rho: NDArray,
    grid: NodeGrid,
    georef: Sw4Georef,
    crs_wkt: str,
) -> NDArray[np.float64]:
    """Look up SW4's model rigidity, rho Vs^2, at the node nearest each cell.

    SW4 rescales each source by its own model's rigidity, so this is the
    rigidity whose moment SW4 radiates (DESIGN.md §6). The nearest node is
    taken on the Cartesian levels z0 + k h, also for a curvilinear grid.

    Parameters
    ----------
    seg : RuptureSegment
        The segment.
    vs : NDArray
        ``(ni, nj, nk)`` shear speed on `grid` (m/s).
    rho : NDArray
        ``(ni, nj, nk)`` density on `grid` (kg/m^3).
    grid : NodeGrid
        The nodes `vs` and `rho` sit on.
    georef : Sw4Georef
        SW4's georeference.
    crs_wkt : str
        The fields file's CRS.

    Returns
    -------
    NDArray[np.float64]
        ``(nd, ns)`` rigidity (Pa); NaN at unoccupied cells.

    Raises
    ------
    ValueError
        If the arrays are not `grid`'s shape, or an occupied cell's centre lies
        more than half a spacing outside the grid.
    """
    vs = np.asarray(vs)
    rho = np.asarray(rho)
    if vs.shape != tuple(grid.shape) or rho.shape != tuple(grid.shape):
        raise ValueError(
            f"vs {vs.shape} and rho {rho.shape} are not the grid's {grid.shape}"
        )
    centres = cell_centres_km(seg)[seg.occupied]
    x_m, y_m = georef.crs_to_sw4(
        centres[:, 0] * M_PER_KM, centres[:, 1] * M_PER_KM, crs_wkt
    )
    sw4 = np.stack(
        [np.asarray(x_m, float), np.asarray(y_m, float), centres[:, 2] * M_PER_KM],
        axis=-1,
    )
    index = np.rint((sw4 - np.asarray(grid.origin_m)) / grid.h_m).astype(np.int64)
    outside = np.any((index < 0) | (index >= np.asarray(grid.shape)), axis=-1)
    if outside.any():
        raise ValueError(
            f"{seg.name}: {int(outside.sum())} cell centres lie outside the material"
            f" grid (first at SW4 {sw4[outside][0].round(1)} m)"
        )
    i, j, k = index.T
    mu = np.full(seg.shape, np.nan)
    mu[seg.occupied] = (
        np.asarray(rho[i, j, k], float) * np.asarray(vs[i, j, k], float) ** 2
    )
    return mu


def seismic_moment(rupture: Rupture, rigidity: Mapping[str, NDArray]) -> float:
    """Sum mu A slip over the occupied cells of every segment.

    Parameters
    ----------
    rupture : Rupture
        The rupture.
    rigidity : Mapping[str, NDArray]
        ``(nd, ns)`` rigidity (Pa) of each segment, by name.

    Returns
    -------
    float
        The seismic moment (N m), from the file's final slip.
    """
    return float(
        sum(
            np.sum(
                (rigidity[seg.name] * seg.area_km2 * M2_PER_KM2 * seg.slip_m)[
                    seg.occupied
                ]
            )
            for seg in rupture.segments
        )
    )


def moment_magnitude(moment_nm: float) -> float:
    """Convert a seismic moment to moment magnitude, as rupture_generator does.

    Parameters
    ----------
    moment_nm : float
        The seismic moment (N m).

    Returns
    -------
    float
        Mw = (log10(M0 / 1e-7 dyne cm) - 16.05) / 1.5.
    """
    return (math.log10(moment_nm * 1.0e7) - 16.05) / 1.5


def moment_rate(
    rupture: Rupture, rigidity: Mapping[str, NDArray]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bin every cell's moment-rate pulse onto one grid of the pulse interval.

    Sample m of a cell, mu A sdot_m, sits at tau = onset + m dt. With bins
    t_q = t_min + q dt, t_min = floor(min onset / dt) dt, and
    u = (tau - t_min) / dt, it goes to bins floor(u) and floor(u) + 1 with
    weights 1 - frac(u) and frac(u). This conserves moment exactly:
    sum(rate) dt = sum over cells of mu A dt sum(sdot), the moment of the
    pulses (equal to mu A slip to the pulses' own accuracy).

    The result is not the exact continuous moment rate, the sum of pulses at
    arbitrary sub-sample offsets (onsets are continuous, not on the dt grid):
    it equals that exact curve convolved with a triangle of half-width dt,
    whose transfer function is sinc^2(f dt), an attenuation of about
    (pi f dt)^2 / 3 (1e-4 at 0.56 Hz and 3e-3 at 5 Hz for dt = 5 ms).

    Parameters
    ----------
    rupture : Rupture
        The rupture.
    rigidity : Mapping[str, NDArray]
        ``(nd, ns)`` rigidity (Pa) of each segment, by name.

    Returns
    -------
    time_s : NDArray[np.float64]
        ``(nm,)`` bin times t_min + q dt (s); empty if no cell has a pulse.
    rate : NDArray[np.float64]
        ``(nm,)`` moment rate (N m/s).
    """
    dt = rupture.dt_s
    pulses = [(seg, *_occupied_pulses(seg)) for seg in rupture.segments]
    first = [onsets[samples > 0] for _, _, samples, onsets in pulses]
    starts = np.concatenate(first)
    if not starts.size:
        return np.empty(0), np.empty(0)
    t_min = math.floor(float(starts.min()) / dt) * dt
    total = np.zeros(0)
    for seg, offsets, samples, onsets in pulses:
        if not np.any(samples > 0):
            continue
        moment_per_slip = (rigidity[seg.name] * seg.area_km2 * M2_PER_KM2)[seg.occupied]
        u = (onsets - t_min) / dt
        whole = np.floor(u)
        frac = u - whole
        # Cells in blocks of about _SAMPLES_PER_BLOCK samples bound the memory.
        cumulative = np.cumsum(samples)
        targets = np.arange(_SAMPLES_PER_BLOCK, int(cumulative[-1]), _SAMPLES_PER_BLOCK)
        edges = np.unique(
            np.concatenate([[0], np.searchsorted(cumulative, targets), [samples.size]])
        )
        for lo, hi in itertools.pairwise(edges):
            cells = np.arange(lo, hi)
            cells = cells[samples[cells] > 0]
            if not cells.size:
                continue
            counts = samples[cells]
            cell = np.repeat(cells, counts)
            m = np.arange(cell.size) - np.repeat(np.cumsum(counts) - counts, counts)
            rate = moment_per_slip[cell] * seg.slip_rate_m_s[offsets[cell] + m]
            q = whole[cell].astype(np.int64) + m
            size = int(q.max()) + 2
            if size > total.size:
                total = np.pad(total, (0, size - total.size))
            total[:size] += np.bincount(
                q, weights=rate * (1.0 - frac[cell]), minlength=size
            )
            total[:size] += np.bincount(
                q + 1, weights=rate * frac[cell], minlength=size
            )
    return t_min + np.arange(total.size, dtype=np.float64) * dt, total


# --------------------------------------------------------------------------
# SW4's prefilter
# --------------------------------------------------------------------------


class PrefilterLike(Protocol):
    """What `rupture_products` reads of a prefilter (``sw4.case.PrefilterSpec``)."""

    @property
    def fc1_hz(self) -> float | None:
        """The lower corner frequency of a bandpass.

        Returns
        -------
        float or None
            In Hz; None for a lowpass.
        """
        ...

    @property
    def fc2_hz(self) -> float:
        """The upper corner frequency.

        Returns
        -------
        float
            In Hz.
        """
        ...

    @property
    def order(self) -> int:
        """The number of poles.

        Returns
        -------
        int
            The Butterworth order.
        """
        ...

    @property
    def passes(self) -> int:
        """The number of passes.

        Returns
        -------
        int
            1 (causal) or 2 (forwards, then backwards).
        """
        ...

    @property
    def kind(self) -> str:
        """The filter type.

        Returns
        -------
        str
            ``"lowpass"`` or ``"bandpass"``.
        """
        ...


def prefilter_precursor_s(fc_hz: float, order: int, dt_s: float) -> float:
    """Estimate the precursor of SW4's two-pass lowpass prefilter, as SW4 does.

    ``Filter::estimatePrecursor``: 12 over the slowest decay rate of the
    Butterworth poles, each estimated as |omc cos(alpha) 2 / dt| with the
    pre-warped omc = tan(pi dt fc) (``Filter.C``). This is
    `sim_vis_3d.sw4.filter.precursor_s` for a two-pass lowpass.

    Parameters
    ----------
    fc_hz : float
        Corner frequency (Hz).
    order : int
        Number of poles.
    dt_s : float
        The filter's time step (s).

    Returns
    -------
    float
        The precursor (s); SW4 pads each side of a source time function by
        ceil(precursor / dt) zeros.
    """
    return precursor_s(PrefilterSpec(None, fc_hz, order, 2, "lowpass"), dt_s)


def _split_linear(
    time_s: NDArray, values: NDArray, dt_out: float
) -> tuple[float, NDArray[np.float64]]:
    """Move samples onto a grid of step ``dt_out`` by linear splitting,
    conserving the integral; returns the grid's start and the values."""
    dt_in = float(time_s[1] - time_s[0]) if time_s.size > 1 else dt_out
    start = math.floor(float(time_s[0]) / dt_out) * dt_out
    u = (np.asarray(time_s, float) - start) / dt_out
    whole = np.floor(u).astype(np.int64)
    frac = u - whole
    weight = np.asarray(values, float) * dt_in / dt_out
    out = np.zeros(int(whole.max()) + 2)
    np.add.at(out, whole, weight * (1.0 - frac))
    np.add.at(out, whole + 1, weight * frac)
    return start, out


def prefilter_moment_rate(
    time_s: NDArray,
    rate: NDArray,
    *,
    fc_hz: float,
    order: int,
    passes: int = 2,
    filter_dt_s: float | None = None,
    kind: str = "lowpass",
    fc1_hz: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply SW4's prefilter to a moment rate (DESIGN.md §5.3).

    The filter is `sim_vis_3d.sw4.filter`'s replica of SW4's (``Filter.C``,
    ``Source::prepareTimeFunc``): a Butterworth filter of ``order`` poles in
    SW4's second-order sections, by the bilinear transform with the corners
    pre-warped, omc = tan(pi dt fc). For two passes the signal is padded with
    ceil(precursor / dt) zeros on both sides (`prefilter_precursor_s`), run
    forwards and then over the time-reversed result; one pass has no
    precursor, so no padding. SW4 starts each pass with every tap at the
    first sample (direct form I), which on the zero padding is the zero
    state, unlike ``sosfiltfilt``'s odd-extension padding. A two-pass
    bandpass also gets SW4's taper over its first 23 samples.

    Filtering is linear and the same for every subfault, so filtering the
    summed moment rate equals summing the filtered sources.

    Parameters
    ----------
    time_s : NDArray
        ``(n,)`` uniformly spaced times (s), as `moment_rate` gives.
    rate : NDArray
        ``(n,)`` moment rate (N m/s).
    fc_hz : float
        Corner frequency (Hz); the upper corner of a bandpass.
    order : int
        Number of poles.
    passes : int, optional
        1 or 2.
    filter_dt_s : float, optional
        The step to filter at. By default the moment rate's own step, which is
        what SW4 does for a discrete source time function such as an SRF
        pulse (``Source::prepareTimeFunc`` filters at the series' own dt).
        Another step (the solver's, say) moves the rate there by conservative
        linear splitting, filters, and interpolates back linearly; SW4 does
        not do this for a rupture, so it is only a sensitivity check.
    kind : str, optional
        ``"lowpass"`` or ``"bandpass"``.
    fc1_hz : float, optional
        Lower corner frequency (Hz) of a bandpass.

    Returns
    -------
    time_s : NDArray[np.float64]
        Times on the input's step, extended on both sides by the padding (s).
    rate : NDArray[np.float64]
        The filtered moment rate (N m/s).

    Raises
    ------
    ValueError
        For fewer than two samples, or a prefilter SW4 would refuse (passes
        other than 1 or 2, another kind, no poles, a corner beyond Nyquist).
    """
    time_s = np.asarray(time_s, dtype=np.float64)
    rate = np.asarray(rate, dtype=np.float64)
    if time_s.size < 2:
        raise ValueError("the moment rate needs at least two samples to filter")
    spec = PrefilterSpec(fc1_hz, fc_hz, order, passes, kind)
    dt = float(time_s[1] - time_s[0])
    step = dt if filter_dt_s is None else float(filter_dt_s)
    if math.isclose(step, dt, rel_tol=1e-9):
        return sw4_prefilter_moment_rate(time_s, rate, spec)
    start, values = _split_linear(time_s, rate, step)
    filtered, pad = sw4_prefilter(values, step, spec)
    grid = start + (np.arange(filtered.size, dtype=np.float64) - pad) * step
    first = math.floor(grid[0] / dt + 1e-9)
    last = math.ceil(grid[-1] / dt - 1e-9)
    times = np.arange(first, last + 1, dtype=np.float64) * dt
    return times, np.interp(times, grid, filtered, left=0.0, right=0.0)


# --------------------------------------------------------------------------
# Hypocentre
# --------------------------------------------------------------------------


def _arc_km(nodes: NDArray) -> NDArray[np.float64]:
    """Cumulative distance along a row of nodes, from 0."""
    steps = np.linalg.norm(np.diff(nodes, axis=0), axis=-1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _cell_along(position_km: float, arc_km: NDArray) -> int:
    """The cell holding a distance along an arc of node distances, as the
    generator's ``_position_to_cell_index`` finds it (clamped onto the chart)."""
    index = int(np.searchsorted(arc_km, position_km, side="right")) - 1
    return min(max(index, 0), len(arc_km) - 2)


def hypocentre_on_chart_km(rupture: Rupture) -> NDArray[np.float64]:
    """Place the recorded hypocentre on its segment's chart.

    A port of ``rupture_generator/formats/srf.py``'s ``_hypocentre_on_chart``:
    the distances along strike and down dip run along the chart's top row and
    first column; they pick the cell, and the point is the same fraction of
    the way across the cell's own four nodes, bilinearly.

    Parameters
    ----------
    rupture : Rupture
        A rupture with a hypocentre.

    Returns
    -------
    NDArray[np.float64]
        ``(3,)`` east, north (km, file CRS) and depth (km, down).

    Raises
    ------
    ValueError
        If the rupture records no hypocentre.
    """
    if rupture.hypocentre is None:
        raise ValueError("the rupture records no hypocentre")
    name, strike_km, dip_km = rupture.hypocentre
    nodes = rupture.segment(name).nodes_km
    strike, dip = _arc_km(nodes[0]), _arc_km(nodes[:, 0])
    i, j = _cell_along(dip_km, dip), _cell_along(strike_km, strike)
    u = (strike_km - strike[j]) / (strike[j + 1] - strike[j])
    v = (dip_km - dip[i]) / (dip[i + 1] - dip[i])
    cell = nodes[i : i + 2, j : j + 2]
    top = (1.0 - u) * cell[0, 0] + u * cell[0, 1]
    bottom = (1.0 - u) * cell[1, 0] + u * cell[1, 1]
    return (1.0 - v) * top + v * bottom


def first_cell(rupture: Rupture) -> tuple[str, tuple[int, int]]:
    """Find the occupied cell with the earliest onset.

    Parameters
    ----------
    rupture : Rupture
        The rupture.

    Returns
    -------
    tuple[str, tuple[int, int]]
        Its segment's name and its (dip, strike) index; the first in segment
        and C order on a tie.
    """
    best: tuple[float, str, tuple[int, int]] | None = None
    for seg in rupture.segments:
        onsets = np.where(seg.occupied, seg.onset_s, np.inf)
        a, b = np.unravel_index(int(np.argmin(onsets)), onsets.shape)
        if best is None or onsets[a, b] < best[0]:
            best = (float(onsets[a, b]), seg.name, (int(a), int(b)))
    assert best is not None
    return best[1], best[2]


def hypocentre_segment(rupture: Rupture) -> str:
    """Name the segment holding the hypocentre.

    Parameters
    ----------
    rupture : Rupture
        The rupture.

    Returns
    -------
    str
        The recorded hypocentre's segment, else that of the earliest cell.
    """
    if rupture.hypocentre is not None:
        return rupture.hypocentre[0]
    return first_cell(rupture)[0]


def hypocentre_world_km(
    rupture: Rupture,
    georef: Sw4Georef,
    *,
    method: Literal["auto", "chart", "onset"] = "auto",
) -> NDArray[np.float64]:
    """Place the hypocentre in the world frame.

    Parameters
    ----------
    rupture : Rupture
        The rupture.
    georef : Sw4Georef
        SW4's georeference.
    method : {"auto", "chart", "onset"}, optional
        ``"chart"``: the recorded hypocentre, bilinear on its cell's nodes
        (`hypocentre_on_chart_km`). ``"onset"``: the centre of the occupied
        cell with the earliest onset. ``"auto"``: the chart if the file
        records a hypocentre, else the onset.

    Returns
    -------
    NDArray[np.float64]
        ``(3,)`` world position (km).

    Raises
    ------
    ValueError
        For ``method="chart"`` on a rupture with no recorded hypocentre.
    """
    if method == "chart" or (method == "auto" and rupture.hypocentre is not None):
        point = hypocentre_on_chart_km(rupture)
    else:
        name, (a, b) = first_cell(rupture)
        point = cell_centres_km(rupture.segment(name))[a, b]
    return file_to_world_km(point, georef, rupture.crs_wkt)


# --------------------------------------------------------------------------
# Isochrones
# --------------------------------------------------------------------------


def contour_levels(
    low: float, high: float, target: int = TARGET_CONTOURS
) -> NDArray[np.float64]:
    """Choose round times to draw isochrones at.

    Copied from ``rupture_generator/view.py`` (``_contour_levels``). The step
    is the coarsest of `CONTOUR_STEPS_S` that fits `target` lines between
    `low` and `high`. The levels leave out the lowest onset, because a
    contour through the front's start is a point.

    Parameters
    ----------
    low, high : float
        The onset range (s).
    target : int, optional
        Most lines wanted.

    Returns
    -------
    NDArray[np.float64]
        The levels (s), strictly between `low` and `high`; empty for an empty
        or non-finite range.
    """
    span = high - low
    if not math.isfinite(span) or span <= 0.0:
        return np.array([])
    step = next(
        (step for step in CONTOUR_STEPS_S if span / step <= target),
        CONTOUR_STEPS_S[-1],
    )
    first = math.ceil(low / step) * step
    return np.arange(first if first > low else first + step, high, step)


def _crossings(
    values: NDArray, positions: NDArray, level: float
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Where a lattice of values crosses ``level``: ``(k, 2, 3)`` segments and
    ``(k, 2)`` ids of the lattice edge under each end.

    Marching squares, ported from ``rupture_generator/view.py``
    (``_isochrones``), with each crossing also named by its lattice edge so
    that segments can be chained. Only squares whose four values are finite
    take part. (view.py drops just the non-finite edges, which can leave a
    square next to a hole with one crossing and misalign the pairing of every
    crossing after it.)
    """
    finite = np.isfinite(values)
    above = np.where(finite, values, -np.inf) >= level
    down = above[:, :-1] != above[:, 1:]
    across = above[:-1, :] != above[1:, :]
    whole = finite[:-1, :-1] & finite[:-1, 1:] & finite[1:, :-1] & finite[1:, 1:]
    # A cell's four edges, anticlockwise from the one at its lower row index.
    cell = (
        np.stack([down[:-1, :], across[:, 1:], down[1:, :], across[:, :-1]], axis=-1)
        & whole[..., None]
    )
    cell = cell.reshape(-1, 4)
    rows, edges = np.nonzero(cell)
    if not rows.size:
        return np.empty((0, 2, 3)), np.empty((0, 2), dtype=np.int64)
    # Every cell crosses an even number of its edges, so `nonzero`, ascending
    # within each row, already pairs them; a saddle resolves one of two ways.
    columns = values.shape[1] - 1
    i, j = rows // columns, rows % columns
    starts = (i + np.array([0, 0, 1, 0])[edges], j + np.array([0, 1, 0, 0])[edges])
    ends = (i + np.array([0, 1, 1, 1])[edges], j + np.array([1, 1, 1, 0])[edges])
    first, second = values[starts], values[ends]
    fraction = ((level - first) / (second - first))[:, None]
    points = positions[starts] + fraction * (positions[ends] - positions[starts])
    size = values.size
    ids = np.ravel_multi_index(starts, values.shape) * size + np.ravel_multi_index(
        ends, values.shape
    )
    return points.reshape(-1, 2, 3), ids.reshape(-1, 2)


def _chain(points: NDArray, ids: NDArray) -> list[NDArray[np.float64]]:
    """Join two-point segments that share a crossing into polylines; a closed
    loop repeats its first point at its end."""
    touching: defaultdict[int, list[int]] = defaultdict(list)
    for segment, (a, b) in enumerate(ids.tolist()):
        touching[a].append(segment)
        touching[b].append(segment)
    used = np.zeros(len(ids), dtype=bool)
    # Open lines start at an end (a crossing on one segment); loops anywhere.
    ends = [key for key, segments in touching.items() if len(segments) == 1]
    lines = []
    for start in ends + list(touching):
        for segment in touching[start]:
            if used[segment]:
                continue
            current, line = start, []
            while True:
                used[segment] = True
                side = 0 if ids[segment, 0] == current else 1
                if not line:
                    line.append(points[segment, side])
                line.append(points[segment, 1 - side])
                current = int(ids[segment, 1 - side])
                following = [s for s in touching[current] if not used[s]]
                if not following:
                    break
                segment = following[0]
            lines.append(np.array(line))
    return lines


def isochrones(
    quad_vertices_km: NDArray,
    cell_ij: NDArray,
    onset_cells: NDArray,
    seg_shape: tuple[int, int],
    levels: NDArray,
) -> tuple[NDArray[np.float64], list[NDArray[np.float32]]]:
    """Contour a segment's onset into polylines on its surface.

    Marching squares on the cell-centred onset lattice: each occupied cell's
    value sits at its quad's centre, unoccupied cells take no part, and
    crossings are interpolated linearly between neighbouring centres, so a
    line follows a curved fault. Lines lie on the cell-centre surface, not
    lifted off it; a renderer offsets them to avoid z-fighting.

    Parameters
    ----------
    quad_vertices_km : NDArray
        ``(4 Nc, 3)`` world positions from `segment_quads`.
    cell_ij : NDArray
        ``(Nc, 2)`` (dip, strike) index of each occupied cell.
    onset_cells : NDArray
        ``(Nc,)`` onset of each occupied cell (s).
    seg_shape : tuple[int, int]
        The segment's cells ``(nd, ns)``.
    levels : NDArray
        Onset times to contour (s), from `contour_levels`.

    Returns
    -------
    level_s : NDArray[np.float64]
        ``(nlines,)`` the onset of each polyline (s).
    polylines : list[NDArray[np.float32]]
        Each ``(P_n, 3)`` world positions (km), in level order.
    """
    cell_ij = np.asarray(cell_ij, dtype=np.int64)
    centres = np.asarray(quad_vertices_km, float).reshape(-1, 4, 3).mean(axis=1)
    values = np.full(seg_shape, np.nan)
    values[cell_ij[:, 0], cell_ij[:, 1]] = onset_cells
    positions = np.zeros((*seg_shape, 3))
    positions[cell_ij[:, 0], cell_ij[:, 1]] = centres
    level_s: list[float] = []
    polylines: list[NDArray[np.float32]] = []
    if min(seg_shape) < 2:
        # No square of four cell centres to contour across.
        return np.empty(0), []
    for level in np.asarray(levels, dtype=np.float64):
        points, ids = _crossings(values, positions, float(level))
        for line in _chain(points, ids):
            level_s.append(float(level))
            polylines.append(line.astype(np.float32))
    return np.array(level_s, dtype=np.float64), polylines


# --------------------------------------------------------------------------
# Everything the store holds
# --------------------------------------------------------------------------


def _on_common_grid(
    curves: Mapping[str, tuple[NDArray, NDArray]], dt: float
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """Zero-pad curves sampled on multiples of ``dt`` onto one time grid."""
    starts = {
        key: round(float(time[0]) / dt)
        for key, (time, _) in curves.items()
        if time.size
    }
    if not starts:
        return np.empty(0), {key: np.empty(0) for key in curves}
    first = min(starts.values())
    last = max(starts[key] + curves[key][1].size for key in starts)
    out = {}
    for key, (_, values) in curves.items():
        padded = np.zeros(last - first)
        if key in starts:
            offset = starts[key] - first
            padded[offset : offset + values.size] = values
        out[key] = padded
    return (first + np.arange(last - first, dtype=np.float64)) * dt, out


def rupture_products(
    rupture: Rupture,
    georef: Sw4Georef,
    *,
    frame_dt_s: float,
    sw4_rigidity: Mapping[str, NDArray] | None = None,
    prefilter: PrefilterLike | None = None,
    prefilter_dt_s: float | None = None,
) -> RuptureProducts:
    """Compute everything the store's ``/rupture`` group holds.

    Parameters
    ----------
    rupture : Rupture
        The rupture.
    georef : Sw4Georef
        SW4's georeference.
    frame_dt_s : float
        The store's frame interval (s), the step of the slip frames.
    sw4_rigidity : Mapping[str, NDArray], optional
        SW4's model rigidity of each segment (`rigidity_sw4`), by name. Without
        it there is no ``sw4_mu`` curve, no ``sw4`` moment and no prefiltered
        curve.
    prefilter : PrefilterLike, optional
        SW4's prefilter, lowpass or bandpass; with `sw4_rigidity` it gives
        the ``sw4_mu_prefiltered`` curve.
    prefilter_dt_s : float, optional
        The step to filter at (`prefilter_moment_rate`); by default the pulse
        interval, as SW4 filters an SRF's pulses.

    Returns
    -------
    RuptureProducts
        The products, moment-rate curves keyed as ``format.MOMENT_RATE_CURVES``
        (only those available) on one time grid, and moments keyed
        ``"generator"`` and ``"sw4"``.

    Raises
    ------
    ValueError
        For a prefilter SW4 would refuse (`prefilter_moment_rate`).
    """
    times = slip_times(rupture, frame_dt_s)
    segments = {}
    isochrone_lines = {}
    occupied_onsets = np.concatenate(
        [seg.onset_s[seg.occupied] for seg in rupture.segments]
    )
    levels = (
        contour_levels(float(occupied_onsets.min()), float(occupied_onsets.max()))
        if occupied_onsets.size
        else np.empty(0)
    )
    for seg in rupture.segments:
        vertices, triangles, cell_ij = segment_quads(seg, georef, rupture.crs_wkt)
        onset = seg.onset_s[seg.occupied]
        segments[seg.name] = SegmentQuads(
            quad_vertices_km=vertices,
            triangles=triangles,
            cell_ij=cell_ij,
            slip_m=slip_so_far(seg, times),
            final_slip_m=seg.slip_m[seg.occupied].astype(np.float32),
            onset_s=onset.astype(np.float32),
        )
        isochrone_lines[seg.name] = isochrones(
            vertices, cell_ij, onset, seg.shape, levels
        )
    generator = {seg.name: rigidity_generator(seg) for seg in rupture.segments}
    curves = {"generator": moment_rate(rupture, generator)}
    m0 = {"generator": seismic_moment(rupture, generator)}
    if sw4_rigidity is not None:
        curves["sw4_mu"] = moment_rate(rupture, sw4_rigidity)
        m0["sw4"] = seismic_moment(rupture, sw4_rigidity)
        if prefilter is not None and curves["sw4_mu"][0].size > 1:
            curves["sw4_mu_prefiltered"] = prefilter_moment_rate(
                *curves["sw4_mu"],
                fc_hz=prefilter.fc2_hz,
                order=prefilter.order,
                passes=prefilter.passes,
                filter_dt_s=prefilter_dt_s,
                kind=prefilter.kind,
                fc1_hz=prefilter.fc1_hz,
            )
    moment_time, rates = _on_common_grid(curves, rupture.dt_s)
    slip_max = max(
        (
            float(seg.slip_m[seg.occupied].max())
            for seg in rupture.segments
            if seg.occupied.any()
        ),
        default=0.0,
    )
    return RuptureProducts(
        segments=segments,
        slip_time_s=times,
        slip_max_m=slip_max,
        hypocentre_km=hypocentre_world_km(rupture, georef),
        moment_time_s=moment_time,
        moment_rate=rates,
        m0_nm=m0,
        isochrones=isochrone_lines,
    )
