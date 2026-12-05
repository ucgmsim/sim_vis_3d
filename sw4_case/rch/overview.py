"""Overview figure of the RCH cut-down case: surface Vs, SW4 grid surface elevation, PGV, receivers."""
import glob, sys
from pathlib import Path
import h5py, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sim_vis_3d.sw4.ssi import SsiFile
from sim_vis_3d.sw4.receivers import read_usgs
o = Path(sys.argv[1])
def img(p):
    f = h5py.File(glob.glob(str(o / p))[0]); ni, nj = int(f["ni"][0]), int(f["nj"][0])
    return f["patches"][:].reshape(nj, ni).T[60:461, 60:511]
vs, pgv = img("surf_vs*"), img("surf_pgv*")
with SsiFile(o / "vel.ssi") as f:
    elev = -f.z_coordinates()[..., 0]
rec = {"SRC": (141, 47), "VALLEY": (180, 139), "RIDGE": (190, 161), "PEAK": (281, 139),
       "BEDGE": (235, 267), "BDEEP": (298, 415), "WAKA": (10, 388)}
fig = plt.figure(figsize=(18, 11))
ax = [fig.add_subplot(2, 3, k + 1) for k in range(3)]
for a, arr, t, kw in [(ax[0], vs, "surface Vs (m/s)", dict(cmap="viridis_r", vmax=2500)),
                      (ax[1], elev, "SW4 grid surface elevation (m)", dict(cmap="terrain")),
                      (ax[2], np.log10(pgv), "log10 horizontal PGV (m/s), 0-90 s", dict(cmap="magma"))]:
    im = a.imshow(arr, origin="lower", **kw); plt.colorbar(im, ax=a, shrink=.8); a.set_title(t)
    a.set_xlabel("ssi j (y, az+90)"); a.set_ylabel("ssi i (x, az = 38.56 deg)")
    for n, (i, j) in rec.items():
        a.plot(j, i, "c^", ms=7); a.text(j + 4, i + 4, n, color="w", fontsize=8,
                                          bbox=dict(fc="k", alpha=.4, lw=0))
    a.plot(45.1, 144.5, "r*", ms=14)
b = fig.add_subplot(2, 1, 2)
for k, n in enumerate(["SRC", "RIDGE", "VALLEY", "BEDGE", "BDEEP", "WAKA"]):
    r = read_usgs(o / f"{n}.txt"); m = np.linalg.norm(r[:, 1:4], axis=1)
    b.semilogy(r[:, 0], m, lw=.7, label=n)
b.axhline(2e-5, color="k", ls="--", lw=.8, label="ZFP accuracy 2e-5 m/s")
b.set_ylim(1e-7, 2e-2); b.set_xlabel("t (s)"); b.set_ylabel("|v| (m/s)"); b.legend(ncol=7, fontsize=8)
b.set_title("receiver |velocity| (surface nodes); BDEEP = Wanaka basin coda")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=70)
