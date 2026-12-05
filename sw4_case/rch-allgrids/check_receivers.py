"""Receiver vs volume check for the all-grid mag file.

Usage: uv run --with h5py --with hdf5plugin --with numpy python check_receivers.py OUTDIR RUN_IN DUMP OUT.json [NFRAMES]

For each receiver in RUN_IN (rec x= y= depth=0 | z=): |v| from the USGS components against the
nearest node of the grid that contains it in OUTDIR/all_mag.ssi, at the frame times
t_n = (n + 1) * DUMP * dt (dt from the root 'timestep').
"""
import json, re, sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

out, run_in, dump, dst = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
nf = int(sys.argv[5]) if len(sys.argv) > 5 else None
recs = []
for line in run_in.read_text().splitlines():
    if line.startswith("rec "):
        kv = dict(t.split("=", 1) for t in line.split()[1:])
        recs.append(kv)

res = {}
with h5py.File(out / "all_mag.ssi") as f:
    dt = float(np.ravel(f["timestep"])[0])
    top = int(np.ravel(f.attrs["top grid"])[0])
    G = {}
    for g in (int(x) for x in np.ravel(f.attrs["grids"])):
        o = f if g == top else f[f"grid{g}"]
        G[g] = dict(o=o, h=float(np.ravel(o.attrs["grid spacing"])[0]), org=np.ravel(o.attrs["origin"]),
                    curv=bool(int(np.ravel(o.attrs["curvilinear"])[0])),
                    zf=float(np.ravel(o.attrs["z first"])[0]) if "z first" in o.attrs else None)
    for r in recs:
        name, x, y = r["file"], float(r["x"]), float(r["y"])
        data = np.loadtxt(out / f"{name}.txt", comments=("#", "%"), ndmin=2)
        t, v = data[:, 0], data[:, 1:4]
        vm = np.linalg.norm(v, axis=1)
        if "depth" in r and float(r["depth"]) == 0:
            g, T = top, G[top]
            i, j = round((x - T["org"][0]) / T["h"]), round((y - T["org"][1]) / T["h"])
            k, znode = 0, float(T["o"]["z coordinates"][i, j, 0]) if T["curv"] else 0.0
        else:
            z = float(r["z"])
            g = None
            for gg in sorted(G, reverse=True):
                T = G[gg]
                i, j = round((x - T["org"][0]) / T["h"]), round((y - T["org"][1]) / T["h"])
                col = T["o"]["z coordinates"][i, j, :] if T["curv"] else T["zf"] + T["h"] * np.arange(T["o"]["mag ijk layout"].shape[3])
                if col[0] <= z <= col[-1]:
                    g, k, znode = gg, int(np.argmin(np.abs(col - z))), float(col[np.argmin(np.abs(col - z))])
                    break
            T = G[g]
        mag = T["o"]["mag ijk layout"]
        n = mag.shape[0] if nf is None else min(nf, mag.shape[0])
        series = mag[:n, i, j, k]
        tf = (np.arange(n) + 1) * dump * dt
        idx = np.clip(np.searchsorted(t, tf), 1, len(t) - 1)
        idx = np.where(np.abs(t[idx - 1] - tf) < np.abs(t[idx] - tf), idx - 1, idx)  # nearest sample
        ok = np.abs(t[idx] - tf) < 1e-3
        d = np.abs(vm[idx[ok]] - series[ok])
        res[name] = dict(grid=g, node_ijk=[i, j, k], node_z=znode, frames=int(ok.sum()),
                         t_match_max=float(np.max(np.abs(t[idx[ok]] - tf[ok]))),
                         max_abs_diff=float(d.max()), peak_rec=float(vm.max()),
                         peak_vol=float(series.max()), rel_to_peak=float(d.max() / vm.max()))
print(json.dumps(res, indent=1))
Path(dst).write_text(json.dumps(res, indent=1))
