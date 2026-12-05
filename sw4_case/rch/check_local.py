"""Light local sanity checks of the RCH cut-down case with the repo's SW4 readers.

    uv run python sw4_case/rch/check_local.py INPUT.in OUTPUT_DIR DUMP_INTERVAL [RESULT.json [MATERIAL_DIR]]

Reads only a few frames. Every reader call is wrapped: a failure is recorded (exception
type and message) rather than worked around; src/ is not patched.
"""

import json
import sys
import traceback
from pathlib import Path

import numpy as np

from sim_vis_3d.sw4.case import read_case
from sim_vis_3d.sw4.receivers import read_usgs
from sim_vis_3d.sw4.ssi import SsiFile, frame_times
from sim_vis_3d.sw4.volimage import read_volimage

inp, out, dump = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
res: dict = {}


def attempt(name, fn):
    try:
        res[name] = fn()
    except Exception as e:  # record, do not patch
        res[name] = {"FAILED": f"{type(e).__name__}: {e}", "where": traceback.format_exc().splitlines()[-3]}
    print(name, "->", json.dumps(res[name], default=str)[:600])
    return res[name]


def case():
    c = read_case(inp)
    return {k: str(getattr(c, k)) for k in ("h_m", "extent_m", "t_end_s", "topography", "source_kind")
            if hasattr(c, k)} | {"ssi": [str(s) for s in c.ssi], "receivers": len(getattr(c, "receivers", []))}


attempt("read_case", case)

ssi_path = out / "vel.ssi"
f = SsiFile(ssi_path)
hdr = f.header
res["ssi_header"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in hdr.__dict__.items()}
print("ssi_header", res["ssi_header"])
t = frame_times(hdr, dump)
res["frames"] = dict(n=int(t.size), first=float(t[0]), last=float(t[-1]),
                     spacing=float(np.diff(t).mean()), spacing_spread=float(np.ptp(np.diff(t))))
z = f.z_coordinates()
nt, ni, nj, nk = hdr.shape
res["z_coordinates"] = dict(
    shape=list(z.shape), surface_min=float(z[..., 0].min()), surface_max=float(z[..., 0].max()),
    bottom_min=float(z[..., -1].min()), bottom_max=float(z[..., -1].max()),
    dz_min=float(np.diff(z, axis=2).min()), dz_max=float(np.diff(z, axis=2).max()),
    relief_m=float(z[..., 0].max() - z[..., 0].min()))
print("z", res["z_coordinates"])

# Receivers vs the ssi node they sit on (surface receivers: k = 0).
nodes = {"SRC": (141, 47), "VALLEY": (180, 139), "RIDGE": (190, 161), "PEAK": (281, 139),
         "BEDGE": (235, 267), "BDEEP": (298, 415), "WAKA": (10, 388)}
k9 = int(np.argmin(np.abs(z[141, 47, :] - 9000.0)))
nodes3 = {n: (i, j, 0) for n, (i, j) in nodes.items()} | {"SRC9KM": (141, 47, k9)}
res["SRC9KM_node"] = dict(k=k9, z=float(z[141, 47, k9]))
nf = min(nt, 400)
rec = {}
for name, (i, j, k) in nodes3.items():
    try:
        r = read_usgs(out / f"{name}.txt")
    except Exception as e:
        rec[name] = {"FAILED": f"{type(e).__name__}: {e}"}
        continue
    vol = np.stack([f.read(c, slice(0, nf), slice(i, i + 1), slice(j, j + 1), slice(k, k + 1))[:, 0, 0, 0]
                    for c in range(3)], axis=1)
    tr = r[:, 0]
    idx = np.searchsorted(tr, t[:nf] - 1e-6)
    ok = idx < len(tr)
    rv = r[idx[ok], 1:4]
    dt_match = float(np.abs(tr[idx[ok]] - t[:nf][ok]).max())
    peak = float(np.abs(rv).max())
    err = float(np.abs(vol[ok] - rv).max())
    rec[name] = dict(node=[i, j, k], frames=int(ok.sum()), time_match_s=dt_match, rec_peak=peak,
                     max_abs_diff=err, rel=err / peak if peak else None,
                     surface_z=float(z[i, j, 0]))
res["receivers_vs_volume"] = rec
for n, v in rec.items():
    print(n, v)
res["ssi_peak_first_frames"] = float(max(np.abs(f.read(c, slice(max(0, nf - 20), nf))).max() for c in range(3)))

for mode in ("s", "p", "rho"):
    p = next((Path(sys.argv[5]) if len(sys.argv) > 5 else out).glob(f"material.cycle=*.{mode}.3Dimg"))

    def vol(p=p):
        h, patches, ztop = read_volimage(p)
        top = patches[-1]
        i0 = int(round((hdr.origin_m[0]) / top.h_m)); j0 = int(round((hdr.origin_m[1]) / top.h_m))
        sub = top.data[i0:i0 + ni, j0:j0 + nj, :nk]
        d = dict(header={k: str(v) for k, v in h.items()},
                 patches=[dict(h=pt.h_m, zmin=pt.zmin_m, shape=list(pt.data.shape), curvilinear=pt.z_m is not None)
                          for pt in patches],
                 top_window_min=float(sub.min()), top_window_max=float(sub.max()))
        if ztop is not None:
            d["volimage_z_equals_ssi_z_max_abs"] = float(np.abs(ztop[i0:i0 + ni, j0:j0 + nj, :nk] - z).max())
        if mode == "s":
            surf = sub[:, :, 0]
            d["surface_vs_at_receivers"] = {n: float(surf[i, j]) for n, (i, j) in nodes.items()}
        return d

    attempt(f"volimage_{mode}", vol)

f.close()
if len(sys.argv) > 4:
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1, default=str))
