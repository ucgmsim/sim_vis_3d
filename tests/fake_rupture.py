"""A small fields file, written from rupture_generator's documented layout.

`write_fake_fields` builds the file with xarray alone, from the layout at the
top of ``rupture_generator/formats/fields.py`` (``format_version`` 1), not
through `sim_vis_3d.rupture`, so a reader test checks the reader against the
layout rather than against itself. It has two planar segments with known
geometry, a hole in ``occupied``, an occupied cell whose slip is too small for a
pulse, onsets off the pulse interval's grid and one known rigidity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyproj
import xarray as xr
from numpy.typing import NDArray

DT_S = 0.005
"""Pulse interval (s)."""

SHEAR_SPEED_KM_S = 3.0
"""The medium's shear speed (km/s), the same everywhere."""

DENSITY_G_CM3 = 2.7
"""The medium's density (g/cm^3), the same everywhere."""

RIGIDITY_PA = DENSITY_G_CM3 * 1e3 * (SHEAR_SPEED_KM_S * 1e3) ** 2
"""The known rigidity rho Vs^2 (Pa): 2.43e10."""

RUPTURE_SPEED_KM_S = 2.7
"""Speed of the rupture front from the hypocentre (km/s)."""

ONSET_OFFSET_S = 0.0123
"""Added to every onset, so no onset falls on the pulse grid."""

CRS = "EPSG:2193"
"""The file's CRS: NZTM."""

MAGNITUDE = 5.0
"""The ``[source] magnitude`` the fake run record carries."""

ALPHA_ORIGIN_KM = (1531.5, 5186.0, 1.0)
"""NZTM east, north, depth (km) of segment ``alpha``'s node (0, 0): inside
the fake SW4 case's ``.ssi`` window (`fake_sw4`, grid origin 172 E, 43.5 S,
azimuth 30 degrees), so SW4-rigidity moment rates exist."""

BETA_ORIGIN_KM = (1534.7, 5187.6, 0.8)
"""NZTM east, north, depth (km) of segment ``beta``'s node (0, 0)."""


@dataclass(frozen=True)
class FakeSegment:
    """What `write_fake_fields` wrote for one segment."""

    name: str
    """Segment name."""
    nodes_km: NDArray[np.float64]
    """``(nd + 1, ns + 1, 3)`` east, north, depth (km)."""
    occupied: NDArray[np.bool_]
    """``(nd, ns)`` occupancy."""
    slip_m: NDArray[np.float64]
    """``(nd, ns)`` final slip (m); NaN where unoccupied."""
    onset_s: NDArray[np.float64]
    """``(nd, ns)`` onsets (s); NaN where unoccupied."""
    area_km2: NDArray[np.float64]
    """``(nd, ns)`` cell areas (km^2)."""
    pulses: dict[tuple[int, int], NDArray[np.float32]]
    """Each occupied cell's slip-rate samples (m/s), empty for no pulse."""
    no_pulse_cell: tuple[int, int] | None
    """The occupied cell whose slip is too small for a pulse, if any."""


@dataclass(frozen=True)
class FakeFields:
    """A fake fields file and what went into it."""

    path: Path
    """The file."""
    segments: tuple[FakeSegment, ...]
    """The segments, in file order."""
    hypocentre: tuple[str, float, float]
    """(segment, strike_km, dip_km) as recorded."""
    hypocentre_km: NDArray[np.float64]
    """The hypocentre's east, north, depth (km)."""
    crs_wkt: str
    """The CRS as WKT."""


def plane_nodes(
    origin_km: tuple[float, float, float],
    strike_deg: float,
    dip_deg: float,
    cells: tuple[int, int],
    spacing_km: float,
) -> NDArray[np.float64]:
    """Build the nodes of a planar segment hung from its top-left corner.

    Parameters
    ----------
    origin_km : tuple[float, float, float]
        East, north, depth of node (0, 0) (km).
    strike_deg : float
        Strike, degrees clockwise from north; the fault dips to its right.
    dip_deg : float
        Dip from horizontal (degrees).
    cells : tuple[int, int]
        Cells along dip and along strike.
    spacing_km : float
        Cell side (km).

    Returns
    -------
    NDArray[np.float64]
        ``(nd + 1, ns + 1, 3)`` nodes.
    """
    strike, dip = math.radians(strike_deg), math.radians(dip_deg)
    along = np.array([math.sin(strike), math.cos(strike), 0.0])
    # Down dip: horizontally to the right of strike, and down.
    down = np.array(
        [
            math.cos(strike) * math.cos(dip),
            -math.sin(strike) * math.cos(dip),
            math.sin(dip),
        ]
    )
    a = np.arange(cells[0] + 1)[:, None, None]
    b = np.arange(cells[1] + 1)[None, :, None]
    return np.asarray(origin_km) + spacing_km * (a * down + b * along)


def _pulse(slip_m: float, samples: int) -> NDArray[np.float32]:
    """A triangular slip-rate pulse whose dt-sum is ``slip_m``."""
    shape = 1.0 - np.abs(np.linspace(-1.0, 1.0, samples + 2)[1:-1])
    return (shape * slip_m / (shape.sum() * DT_S)).astype(np.float32)


def _segment(
    name: str,
    nodes: NDArray[np.float64],
    occupied: NDArray[np.bool_],
    hypocentre_km: NDArray[np.float64],
    no_pulse_cell: tuple[int, int] | None,
    seed: int,
) -> tuple[FakeSegment, xr.Dataset]:
    """One segment's record and group."""
    rng = np.random.default_rng(seed)
    shape = occupied.shape
    centres = 0.25 * (nodes[:-1, :-1] + nodes[:-1, 1:] + nodes[1:, 1:] + nodes[1:, :-1])
    diagonal = np.cross(
        nodes[1:, 1:] - nodes[:-1, :-1], nodes[1:, :-1] - nodes[:-1, 1:]
    )
    area = 0.5 * np.linalg.norm(diagonal, axis=-1)
    distance = np.linalg.norm(centres - hypocentre_km, axis=-1)
    onset = np.where(occupied, distance / RUPTURE_SPEED_KM_S + ONSET_OFFSET_S, np.nan)
    slip = np.where(occupied, rng.uniform(0.2, 1.5, shape), np.nan)
    if no_pulse_cell is not None:
        slip[no_pulse_cell] = 1e-12
    offsets = np.zeros(shape, dtype=np.int64)
    counts = np.zeros(shape, dtype=np.int64)
    pulses: dict[tuple[int, int], NDArray[np.float32]] = {}
    rates: list[NDArray[np.float32]] = []
    position = 0
    for a, b in zip(*np.nonzero(occupied), strict=True):
        cell = (int(a), int(b))
        offsets[cell] = position
        if cell == no_pulse_cell:
            pulses[cell] = np.empty(0, dtype=np.float32)
            continue
        pulse = _pulse(float(slip[cell]), int(rng.integers(12, 40)))
        pulses[cell] = pulse
        counts[cell] = pulse.size
        rates.append(pulse)
        position += pulse.size
    cell_dims = ("dip", "strike")
    dataset = xr.Dataset(
        {
            "slip_m": (cell_dims, slip, {"units": "m"}),
            "rise_time_s": (cell_dims, counts * DT_S, {"units": "s"}),
            "rake_deg": (cell_dims, np.full(shape, 150.0), {"units": "degree"}),
            "onset_s": (cell_dims, onset, {"units": "s"}),
            "speed_km_s": (
                cell_dims,
                np.full(shape, RUPTURE_SPEED_KM_S),
                {"units": "km s-1"},
            ),
            "shear_speed_km_s": (
                cell_dims,
                np.full(shape, SHEAR_SPEED_KM_S),
                {"units": "km s-1"},
            ),
            "density_g_cm3": (
                cell_dims,
                np.full(shape, DENSITY_G_CM3),
                {"units": "g cm-3"},
            ),
            "occupied": (cell_dims, occupied),
            "nodes_km": (("node_dip", "node_strike", "axis"), nodes, {"units": "km"}),
            "centres_km": ((*cell_dims, "axis"), centres, {"units": "km"}),
            "plane_cells": ("plane", np.array([shape[1]])),
            "area_km2": (cell_dims, area, {"units": "km2"}),
            "pulse_offset": (cell_dims, offsets, {"units": "1"}),
            "pulse_samples": (cell_dims, counts, {"units": "1"}),
            "slip_rate_m_s": (
                "sample",
                np.concatenate(rates).astype(np.float32),
                {"units": "m s-1"},
            ),
        },
        coords={"axis": ["east", "north", "depth"]},
        attrs={"dt_s": DT_S, "rise.mean_s": 0.1},
    )
    record = FakeSegment(
        name=name,
        nodes_km=nodes,
        occupied=occupied,
        slip_m=slip,
        onset_s=onset,
        area_km2=area,
        pulses=pulses,
        no_pulse_cell=no_pulse_cell,
    )
    return record, dataset


def write_fake_fields(
    path: Path,
    *,
    format_version: int = 1,
    second_dt_s: float = DT_S,
    hypocentre: bool = True,
) -> FakeFields:
    """Write a two-segment fields file.

    Segment ``alpha`` is 4 x 6 cells of 0.5 km, striking 59 degrees and
    dipping 60, with cell (1, 3) unoccupied and cell (3, 0) slipping too
    little for a pulse. Segment ``beta`` is 3 x 5 vertical cells of 0.4 km
    beside it, triggered by ``alpha``. The hypocentre is inside ``alpha``'s
    cell (2, 1); onsets grow with distance from it at `RUPTURE_SPEED_KM_S`.

    Parameters
    ----------
    path : Path
        Where to write.
    format_version : int, optional
        The root ``format_version`` to write.
    second_dt_s : float, optional
        ``dt_s`` of the second segment, to test a mismatch.
    hypocentre : bool, optional
        Whether to record the hypocentre in the root attributes.

    Returns
    -------
    FakeFields
        The file and what went into it.
    """
    spacing = 0.5
    alpha_nodes = plane_nodes(ALPHA_ORIGIN_KM, 59.0, 60.0, (4, 6), spacing)
    alpha_occupied = np.ones((4, 6), dtype=bool)
    alpha_occupied[1, 3] = False
    # 1.35 cells along strike, 2.4 cells down dip: inside cell (2, 1).
    strike_km, dip_km = 1.35 * spacing, 2.4 * spacing
    hypocentre_km = alpha_nodes[0, 0] + (
        (alpha_nodes[0, 1] - alpha_nodes[0, 0]) * 1.35
        + (alpha_nodes[1, 0] - alpha_nodes[0, 0]) * 2.4
    )
    beta_nodes = plane_nodes(BETA_ORIGIN_KM, 59.0, 90.0, (3, 5), 0.4)
    alpha, alpha_group = _segment(
        "alpha", alpha_nodes, alpha_occupied, hypocentre_km, (3, 0), seed=1
    )
    beta, beta_group = _segment(
        "beta", beta_nodes, np.ones((3, 5), dtype=bool), hypocentre_km, None, seed=2
    )
    beta_group.attrs["dt_s"] = second_dt_s
    crs_wkt = pyproj.CRS.from_user_input(CRS).to_wkt()
    attrs: dict[str, str | int | float] = {
        "run_record": f'seed = 1\n\n[source]\ntype = "finite"\nmagnitude = {MAGNITUDE}\n',
        "format_version": format_version,
        "crs": crs_wkt,
    }
    if hypocentre:
        attrs |= {
            "hypocentre_segment": "alpha",
            "hypocentre_strike_km": strike_km,
            "hypocentre_dip_km": dip_km,
        }
    root = xr.Dataset(
        {
            "segment": ("segment", ["alpha", "beta"]),
            "parent": ("segment", ["", "alpha"]),
        },
        attrs=attrs,
    )
    tree = xr.DataTree.from_dict({"/": root, "alpha": alpha_group, "beta": beta_group})
    tree.to_netcdf(path, engine="h5netcdf")
    return FakeFields(
        path=path,
        segments=(alpha, beta),
        hypocentre=("alpha", strike_km, dip_km),
        hypocentre_km=hypocentre_km,
        crs_wkt=crs_wkt,
    )
