#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "h5py", "hdf5plugin"]
# ///
"""Minimal reader: one time step of one component (ZFP-compressed) + the Vs volume.

Run from sw4_case/:  scripts/read_example.py
"""

import h5py
import hdf5plugin  # noqa: F401  -- registers the ZFP HDF5 filter (id 32013) with h5py
import numpy as np

DUMP_INTERVAL = 4  # cycles between frames (sw4_case.in); not stored in the file

with h5py.File("output/vol_zfp_acc1e-4.ssi", "r") as f:
    h = f["ESSI xyz grid spacing"][0]            # 200.0 m (dx = dy = dz)
    x0, y0, z0 = f["ESSI xyz origin"][()]       # SW4 x, y, z of index (0, 0, 0), m
    dt = f["timestep"][0]                        # 0.025 s solver step
    nt, ni, nj, nk = f["vel_2 ijk layout"].shape  # (250, 161, 161, 71)
    n = 99                                       # frame index
    t = (n + 1) * DUMP_INTERVAL * dt             # 10.0 s
    vz = f["vel_2 ijk layout"][n]                # (ni, nj, nk) float32: z ground VELOCITY (m/s, + down)

with h5py.File("output/material_ssigrid.h5", "r") as f:
    vs = f["vs"][()]                             # (ni, nj, nk) float32, m/s (NZCVM), same nodes as vz

x = x0 + h * np.arange(ni)  # SW4 x (~north), m
y = y0 + h * np.arange(nj)  # SW4 y (~east), m
z = z0 + h * np.arange(nk)  # depth, m

print(f"t = {t:.2f} s, vz {vz.shape} {vz.dtype}, max |vz| = {np.abs(vz).max():.4e} m/s")
print(f"vs {vs.shape}, surface Vs range {vs[:, :, 0].min():.0f}-{vs[:, :, 0].max():.0f} m/s")
print(f"x {x[0]:.0f}..{x[-1]:.0f}, y {y[0]:.0f}..{y[-1]:.0f}, z {z[0]:.0f}..{z[-1]:.0f} m")
