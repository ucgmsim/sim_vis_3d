"""Dump and check an all-grid .ssi (ucgmsim/sw4 PR 49) against the legacy top-grid file.

Usage: uv run --with h5py --with hdf5plugin --with numpy python check_ssi.py ALL_MAG.ssi TOP_VEL.ssi OUT.json [NFRAMES]

1. Tree: every group/dataset with shape, dtype, chunks, filters and attributes.
2. Interfaces: for each pair of vertically adjacent grids, the finer grid's last layer against
   the coarser grid's first layer at coincident (x, y) nodes: |mag| difference over the frames
   read, and the z of both layers (z coordinates if curvilinear, else z first).
3. |vel| from TOP_VEL against the top grid of ALL_MAG on the common layers.
"""

import json
import sys

import h5py
import hdf5plugin  # noqa: F401  (registers the ZFP filter)
import numpy as np

fa, fv, out = sys.argv[1], sys.argv[2], sys.argv[3]
nf = int(sys.argv[4]) if len(sys.argv) > 4 else None
sl = slice(None, nf)


def attrs(o):
    d = {}
    for k, v in o.attrs.items():
        v = v.tolist() if isinstance(v, np.ndarray) else v
        d[k] = v.decode() if isinstance(v, bytes) else v
    return d


def tree(f):
    rep = {}

    def visit(name, o):
        if isinstance(o, h5py.Dataset):
            rep[name] = dict(shape=o.shape, dtype=str(o.dtype), chunks=o.chunks,
                             filters=list(o._filters.keys()), storage_bytes=o.id.get_storage_size(),
                             attrs=attrs(o))
        else:
            rep[name + "/"] = dict(attrs=attrs(o))

    rep["/"] = dict(attrs=attrs(f))
    f.visititems(visit)
    return rep


res = {}
with h5py.File(fa) as f:
    res["tree_all_mag"] = tree(f)
    top = int(np.ravel(f.attrs["top grid"])[0])
    gids = [int(g) for g in np.ravel(f.attrs["grids"])]
    grids = {}
    for g in gids:
        o = f if g == top else f[f"grid{g}"]
        a = attrs(o)
        h = float(np.ravel(a["grid spacing"])[0])
        org = np.ravel(a["origin"]).astype(float)
        mag = o["mag ijk layout"]
        curv = bool(int(np.ravel(a.get("curvilinear", [0]))[0]))
        z = o["z coordinates"][...] if curv else None
        zf = float(np.ravel(a["z first"])[0]) if "z first" in a else None  # Cartesian grids only
        grids[g] = dict(o=o, h=h, org=org, mag=mag, curv=curv, z=z, zf=zf, a=a)
        res.setdefault("grids", {})[g] = dict(h=h, origin=org.tolist(), shape=mag.shape, curvilinear=curv,
                                              z_first=zf, z_last=float(np.ravel(a["z last"])[0]) if "z last" in a else None,
                                              index_start=a.get("index start"), index_count=a.get("index count"),
                                              z_range=None if z is None else [float(z.min()), float(z.max())])
    order = sorted(gids, reverse=True)  # top (finest) first
    ifs = []
    for gf, gc in zip(order[:-1], order[1:]):
        F, C = grids[gf], grids[gc]
        # coincident lateral nodes: x = org + h*i
        r = C["h"] / F["h"]
        i0 = (C["org"][0] - F["org"][0]) / F["h"]
        j0 = (C["org"][1] - F["org"][1]) / F["h"]
        nfi, nfj = F["mag"].shape[1:3]
        nci, ncj = C["mag"].shape[1:3]
        ic = np.arange(nci); jc = np.arange(ncj)
        fi = i0 + r * ic; fj = j0 + r * jc
        okI = (fi >= 0) & (fi <= nfi - 1) & (np.abs(fi - np.round(fi)) < 1e-6)
        okJ = (fj >= 0) & (fj <= nfj - 1) & (np.abs(fj - np.round(fj)) < 1e-6)
        ic, jc = ic[okI], jc[okJ]
        fi, fj = np.round(fi[okI]).astype(int), np.round(fj[okJ]).astype(int)
        mf = F["mag"][sl, :, :, -1][:, fi][:, :, fj]
        mc = C["mag"][sl, :, :, 0][:, ic][:, :, jc]
        d = np.abs(mf - mc)
        zF = F["z"][fi][:, fj, -1] if F["curv"] else np.full((len(fi), len(fj)), F["zf"] + F["h"] * (F["mag"].shape[3] - 1))
        zC = C["z"][ic][:, jc, 0] if C["curv"] else np.full((len(ic), len(jc)), C["zf"])
        k = np.unravel_index(np.argmax(d), d.shape)
        ifs.append(dict(fine=gf, coarse=gc, n_coincident=[len(fi), len(fj)],
                        fine_i_range=[int(fi[0]), int(fi[-1])], coarse_i_range=[int(ic[0]), int(ic[-1])],
                        max_abs_diff=float(d.max()), p99_abs_diff=float(np.quantile(d, 0.99)),
                        mag_peak=float(max(mf.max(), mc.max())), argmax_t_i_j=[int(x) for x in k],
                        z_fine_last=[float(zF.min()), float(zF.max())],
                        z_coarse_first=[float(zC.min()), float(zC.max())],
                        z_max_abs_diff=float(np.abs(zF - zC).max())))
    res["interfaces"] = ifs
    T = grids[top]
    with h5py.File(fv) as v:
        res["tree_top_vel"] = tree(v)
        vel = [v[f"vel_{c} ijk layout"][sl] for c in range(3)]
        nk = min(vel[0].shape[3], T["mag"].shape[3])
        vm = np.sqrt(sum(x[..., :nk].astype(np.float64) ** 2 for x in vel))
        mm = T["mag"][sl, :, :, :nk]
        dd = np.abs(vm - mm)
        res["top_vel_vs_mag"] = dict(layers_compared=nk, max_abs_diff=float(dd.max()),
                                     p99=float(np.quantile(dd, 0.99)), peak=float(mm.max()),
                                     same_window=vel[0].shape[1:3] == T["mag"].shape[1:3])
        if T["curv"] and "z coordinates" in v:
            res["top_vel_vs_mag"]["z_max_abs_diff"] = float(np.abs(v["z coordinates"][..., :nk] - T["z"][..., :nk]).max())


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


print(json.dumps(clean({k: v for k, v in res.items() if not k.startswith("tree")}), indent=1))
open(out, "w").write(json.dumps(clean(res), indent=1))
