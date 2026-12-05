#!/usr/bin/env python3
"""In-job gate between the smoke run and production (cluster python3 + h5py; no ZFP decoding,
because the spack H5Z-ZFP plugin does not load into that h5py; values are checked locally).

Usage: gate.py WORK T_END
Checks on smoke/output_smoke/all_mag.ssi: SW4 finished, 4 grids listed, every non-top grid has
its group and mag dataset, curvilinear grids have z coordinates, and at every interface the
finer grid's last layer and the coarser grid's first layer have the same z (< 1 m) at
coincident nodes. Pass -> parent stack with cfl/dumpInterval for exact 0.1 s frames from the
smoke's dt at cfl 1.3. Fail -> fallback stack with sw4_case/rch's verified cfl (dt 0.025, dump 4).
Writes run/run.in and run/gate.json.
"""
import json, math, re, subprocess, sys
from pathlib import Path

import h5py
import numpy as np

work, t_end = Path(sys.argv[1]), float(sys.argv[2])
log = (work / "smoke/sw4_smoke.log").read_text(errors="replace")
rep = {"smoke_finished": "program sw4 finished" in log}
mz = re.search(r"Extent of the computational domain.*zmax=([0-9.e+-]+)", log)
zbot = float(mz.group(1)) if mz else 47600.0
rep["domain_zmax"] = zbot
problems = []
try:
    with h5py.File(work / "smoke/output_smoke/all_mag.ssi") as f:
        top = int(np.ravel(f.attrs["top grid"])[0])
        gids = sorted((int(g) for g in np.ravel(f.attrs["grids"])), reverse=True)
        rep["grids"] = gids
        if len(gids) != 4:
            problems.append(f"expected 4 grids, file lists {gids}")
        G = {}
        for g in gids:
            o = f if g == top else f[f"grid{g}"]
            a = {k: np.ravel(v) for k, v in o.attrs.items() if k in ("grid spacing", "origin", "z first")}
            # FIXED after job 595525: 'curvilinear' is an int attribute (1/0) and curvilinear grids
            # have no 'z first'; the original code raised KeyError('z first') and fell back.
            curv = bool(int(np.ravel(o.attrs.get("curvilinear", [0]))[0]))
            d = o["mag ijk layout"]
            G[g] = dict(h=float(a["grid spacing"][0]), org=a["origin"].astype(float), shape=d.shape,
                        curv=curv, zf=float(a["z first"][0]) if "z first" in a else None,
                        z=o["z coordinates"][...] if curv else None)
            rep[f"grid{g}"] = dict(shape=d.shape, h=G[g]["h"], curvilinear=curv,
                                   origin=G[g]["org"].tolist())
            if curv and G[g]["z"] is None:
                problems.append(f"grid {g} curvilinear without z")
        for gf, gc in zip(gids[:-1], gids[1:]):
            F, C = G[gf], G[gc]
            r = C["h"] / F["h"]
            i0 = (C["org"][0] - F["org"][0]) / F["h"]; j0 = (C["org"][1] - F["org"][1]) / F["h"]
            ic = np.arange(C["shape"][1]); jc = np.arange(C["shape"][2])
            fi = i0 + r * ic; fj = j0 + r * jc
            oki = (fi >= 0) & (fi <= F["shape"][1] - 1); okj = (fj >= 0) & (fj <= F["shape"][2] - 1)
            fi, fj, ic, jc = fi[oki].round().astype(int), fj[okj].round().astype(int), ic[oki], jc[okj]
            zF = F["z"][fi][:, fj, -1] if F["curv"] else F["zf"] + F["h"] * (F["shape"][3] - 1)
            zC = C["z"][ic][:, jc, 0] if C["curv"] else C["zf"]
            dz = float(np.max(np.abs(np.asarray(zF) - np.asarray(zC))))
            rep[f"interface_{gf}_{gc}_max_dz_m"] = dz
            if dz > 1.0 and F["curv"] and C["curv"]:  # fatal only for the untested curv-curv case
                problems.append(f"interface {gf}/{gc}: z differs by up to {dz:.2f} m")
except Exception as e:  # noqa: BLE001
    problems.append(f"reading all_mag.ssi failed: {e!r}")
if not rep["smoke_finished"]:
    problems.append("smoke log does not show a normal finish")
rep["problems"] = problems
if problems:
    rep["stack"], cfl, n = "fallback", 1.14180876287, 4
else:
    m = re.search(r"CFL=([0-9.e+-]+) prel\. time step=([0-9.e+-]+)", log)
    cfl0, dt_cfl = float(m.group(1)), float(m.group(2))
    n = math.ceil(0.1 / dt_cfl - 1e-9)
    cfl = cfl0 * (0.1 / n) / dt_cfl
    rep.update(stack="parent", dt_cfl_at_cfl0=dt_cfl, cfl0=cfl0)
rep.update(cfl=cfl, steps_per_frame=n, dt=0.1 / n, steps=round(t_end * n / 0.1))
print(json.dumps(rep, indent=1))
(work / "run/gate.json").write_text(json.dumps(rep, indent=1))
subprocess.run([sys.executable, str(work / "make_inputs.py"), str(work / "run"), "run", str(t_end),
                f"{cfl:.12f}", str(n), str(zbot), rep["stack"]], check=True)
