"""Minimal readers for the SW4 outputs in this test case.

All arrays are returned in [i, j, k] order: i along SW4 x (grid azimuth, ~north),
j along SW4 y (az + 90, ~east), k along z (positive DOWN, k=0 at the free surface).

Needs: numpy, h5py, hdf5plugin (hdf5plugin registers the ZFP filter, id 32013,
so ZFP-compressed ssioutput datasets decode transparently).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers ZFP + other filters with h5py)
import numpy as np


# --------------------------------------------------------------------------
# ssioutput (.ssi, HDF5)
# --------------------------------------------------------------------------
@dataclass
class SSIVolume:
    """Handle on an SW4 `ssioutput` file.

    Datasets "vel_0 ijk layout", "vel_1 ijk layout", "vel_2 ijk layout" hold the
    x, y, z components of SW4's solution u, shape (nt, ni, nj, nk), z positive down.
    SW4's u is displacement for moment-tensor sources with a displacement-type
    time function, but with an SRF / rupturehdf5 source (this case) it is ground
    VELOCITY in m/s, because SW4 drives each subfault with the slip-rate function.
    Frame n is at t = (n + 1) * dumpInterval * dt (the t=0 frame is not stored).
    """

    path: Path

    def __post_init__(self):
        self.f = h5py.File(self.path, "r")
        self.h = float(self.f["ESSI xyz grid spacing"][0])
        self.origin = self.f["ESSI xyz origin"][()]  # (x0, y0, z0) of index (0,0,0), m
        self.dt = float(self.f["timestep"][0])
        self.lon0, self.lat0 = self.f["Grid lon-lat origin"][()]
        self.azimuth = float(self.f["Grid azimuth"][0])
        self.shape = self.f["vel_0 ijk layout"].shape  # (nt, ni, nj, nk)

    def frame_times(self, dump_interval: int) -> np.ndarray:
        """Times of the stored frames. dumpInterval is not stored in the file."""
        nt = self.shape[0]
        return (np.arange(nt) + 1) * dump_interval * self.dt

    def coords(self):
        """1D x, y, z (m) of the i, j, k indices (flat grid; see 'z coordinates' if topography)."""
        _, ni, nj, nk = self.shape
        x = self.origin[0] + self.h * np.arange(ni)
        y = self.origin[1] + self.h * np.arange(nj)
        z = self.origin[2] + self.h * np.arange(nk)
        return x, y, z

    def component(self, c: int, n: int | slice = slice(None)) -> np.ndarray:
        return self.f[f"vel_{c} ijk layout"][n]

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------
# volimage (.3Dimg, raw binary)
# --------------------------------------------------------------------------
VOLIMAGE_MODES = {1: "ux", 2: "uy", 3: "uz", 4: "rho", 5: "lambda", 6: "mu", 7: "p", 8: "s", 14: "qp", 15: "qs"}


@dataclass
class VolimagePatch:
    h: float
    zmin: float
    data: np.ndarray  # [i, j, k]


def read_volimage(path: Path) -> tuple[dict, list[VolimagePatch]]:
    """Read an SW4 `volimage` file. One patch per grid (refinement level),
    coarsest first. z of patch p at index k is zmin + k*h (Cartesian patches);
    curvilinear z (grdinfo=1) is appended after the last patch and returned
    in header['z'] (not exercised by this flat test case)."""
    raw = Path(path).read_bytes()
    prec, npatch = struct.unpack_from("<ii", raw, 0)
    t, plane, coord, mode, grdinfo = struct.unpack_from("<didii", raw, 8)
    created = raw[36:61].split(b"\0")[0].decode(errors="replace").strip()
    off = 61
    dims = []
    for _ in range(npatch):
        h, zmin = struct.unpack_from("<dd", raw, off)
        ib, ni, jb, nj, kb, nk = struct.unpack_from("<6i", raw, off + 16)
        dims.append((h, zmin, ni, nj, nk))
        off += 40
    dtype = np.float32 if prec == 4 else np.float64
    patches = []
    for h, zmin, ni, nj, nk in dims:
        n = ni * nj * nk
        a = np.frombuffer(raw, dtype=dtype, count=n, offset=off)
        off += n * a.itemsize
        # Stored with i fastest, then j, then k (Fortran order).
        patches.append(VolimagePatch(h, zmin, a.reshape(nk, nj, ni).transpose(2, 1, 0)))
    header = dict(prec=prec, npatch=npatch, time=t, mode=VOLIMAGE_MODES.get(mode, mode),
                  grdinfo=grdinfo, created=created)
    if grdinfo == 1:
        h, zmin, ni, nj, nk = dims[-1]
        n = ni * nj * nk
        header["z"] = np.frombuffer(raw, dtype=dtype, count=n, offset=off).reshape(nk, nj, ni).transpose(2, 1, 0)
    return header, patches


# --------------------------------------------------------------------------
# SW4 local (x, y) <-> lon/lat, exactly as SW4's GeographicProjection.C does it
# --------------------------------------------------------------------------
SW4_PROJ = "+proj=tmerc +ellps=GRS80 +lon_0=173.0 +lat_0=0.0 +k=0.9996"  # from the `grid` line


def sw4_xy_to_lonlat(x, y, lon0, lat0, az_deg, proj=SW4_PROJ):
    """x along the grid azimuth (~north here), y = az + 90 (~east), metres.
    (lon0, lat0) = SW4 (x, y) = (0, 0) = "Grid lon-lat origin" in the .ssi file."""
    from pyproj import Transformer  # optional dependency

    tr = Transformer.from_proj("EPSG:4326", proj, always_xy=True)
    e0, n0 = tr.transform(lon0, lat0)
    az = np.deg2rad(az_deg)
    e = np.asarray(x) * np.sin(az) + np.asarray(y) * np.cos(az) + e0
    n = np.asarray(x) * np.cos(az) - np.asarray(y) * np.sin(az) + n0
    return tr.transform(e, n, direction="INVERSE")


# --------------------------------------------------------------------------
# USGS-format receiver text files
# --------------------------------------------------------------------------
def read_usgs(path: Path) -> np.ndarray:
    """Columns: t, x (north), y (east), z (down) component."""
    return np.loadtxt(path, comments="#")
