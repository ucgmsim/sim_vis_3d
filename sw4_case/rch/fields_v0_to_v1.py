"""Repackage the parent's rupture_generator fields file (old layout, rupture_generator
e5a23c9: no format_version, no pulse samples) as format_version 1, the layout
sim_vis_3d.rupture.read_rupture reads.

    uv run --no-project --with h5py --with h5netcdf --with xarray --with numpy --with pyproj \
        python fields_v0_to_v1.py realisation.h5 realisation.srf realisation_v1.h5

Everything the old file holds is copied unchanged. What format_version 1 adds comes
from the SRF the old file makes (data-identical to the parent's SRF, see README):
  - pulse_offset, pulse_samples, slip_rate_m_s: each subfault's SR1 samples
    (cm/s -> m/s), one pulse per cell, sample interval dt_s = the SRF DT;
  - area_km2: the SRF AREA (cm^2 -> km^2);
  - lon_deg, lat_deg, strike_deg, dip_deg: the SRF point values.
SRF points are matched to cells (dip, strike) by order (strike fastest) and the match
is checked against the old file's onset_s, slip_m, rake_deg and centres (lon/lat).
"""

import sys

import h5py
import numpy as np
import xarray as xr
from pyproj import Transformer

old_path, srf_path, new_path = sys.argv[1:4]


# SRF 2.0: point line 1 is lon lat dep stk dip area tinit dt vs den; line 2 rake slip1 nt1 slip2 nt2 slip3 nt3.
def read_srf2(path):
    lines = [ln for ln in open(path) if not ln.startswith("#")]
    toks = " ".join(lines).split()
    pos = 3 + 11  # "2.0 PLANE 1" + plane header (6 + 5 values)
    assert toks[pos] == "POINTS"
    npts = int(toks[pos + 1]); pos += 2
    out = []
    for _ in range(npts):
        lon, lat, dep, stk, dip, area, tinit, dt, vs, den = map(float, toks[pos:pos + 10]); pos += 10
        rake, slip1 = float(toks[pos]), float(toks[pos + 1]); nt1 = int(toks[pos + 2])
        nt2, nt3 = int(toks[pos + 4]), int(toks[pos + 6]); pos += 7
        assert nt2 == 0 and nt3 == 0
        sr = np.array(toks[pos:pos + nt1], dtype=np.float64); pos += nt1
        out.append(dict(lon=lon, lat=lat, dep=dep, stk=stk, dip=dip, area=area, tinit=tinit, dt=dt,
                        rake=rake, slip=slip1, sr=sr))
    assert pos == len(toks), (pos, len(toks))
    return out


pts = read_srf2(srf_path)
with h5py.File(old_path, "r") as f:
    segs = [s.decode() if isinstance(s, bytes) else str(s) for s in f["segment"][:]]
    assert len(segs) == 1
    g = f[segs[0]]
    nd, ns = g["onset_s"].shape
    onset, slip, rake = g["onset_s"][:], g["slip_m"][:], g["rake_deg"][:]
    occupied = g["occupied"][:].astype(bool)
    centres = g["centres_km"][:]
    crs = f.attrs["crs"]
assert len(pts) == nd * ns and occupied.all()

P = lambda k: np.array([p[k] for p in pts]).reshape(nd, ns)
dt = {p["dt"] for p in pts}; assert len(dt) == 1; dt = dt.pop()
checks = {
    "onset_s": np.abs(P("tinit") - onset).max(),
    "slip_m": np.abs(P("slip") / 100 - slip).max(),
    "rake_deg": np.abs(((P("rake") - rake + 180) % 360) - 180).max(),
}
to_nztm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
e, n = to_nztm.transform(P("lon"), P("lat"))
checks["centre_km"] = np.hypot(e / 1000 - centres[..., 0], n / 1000 - centres[..., 1]).max()
checks["depth_km"] = np.abs(P("dep") - centres[..., 2]).max()
print("max |SRF - old fields| per quantity:", {k: float(v) for k, v in checks.items()})
assert checks["onset_s"] < 1e-4 and checks["slip_m"] < 1e-5 and checks["centre_km"] < 0.01

counts = np.array([len(p["sr"]) for p in pts]).reshape(nd, ns)
offsets = np.concatenate([[0], np.cumsum(counts.ravel())[:-1]]).reshape(nd, ns)
rates = np.concatenate([p["sr"] for p in pts]).astype(np.float32) / 100.0

tree = xr.open_datatree(old_path, engine="h5netcdf").load()
seg = tree[segs[0]].to_dataset()
cells = ("dip", "strike")
seg = seg.assign(
    pulse_offset=(cells, offsets.astype(np.int64)),
    pulse_samples=(cells, counts.astype(np.int64)),
    area_km2=(cells, P("area") / 1e10),
    lon_deg=(cells, P("lon")), lat_deg=(cells, P("lat")),
    strike_deg=(cells, P("stk")), dip_deg=(cells, P("dip")),
    slip_rate_m_s=(("sample",), rates),
)
seg = seg.assign_coords(sample=np.arange(rates.size, dtype=np.float32))
seg.attrs["dt_s"] = dt
tree[segs[0]] = xr.DataTree(seg)
tree.attrs["format_version"] = 1
tree.attrs["converted_by"] = (
    "sim_vis_3d sw4_case/rch/fields_v0_to_v1.py: old rupture_generator e5a23c9 fields file "
    "+ pulses/areas/angles from its SRF (data-identical to the parent's SRF)")
tree.to_netcdf(new_path, engine="h5netcdf")
print("wrote", new_path, "cells", nd, "x", ns, "samples", rates.size, "dt", dt)
