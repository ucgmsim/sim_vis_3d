#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "h5py", "hdf5plugin", "pyproj"]
# ///
"""Facts for the README's "what this case can demonstrate" note.

- Where the low-velocity basin sits on the ssi grid (index ranges, depth extent, Vs contrast).
- Which receivers / nodes are on basin and on rock (Vs at the node, sediment thickness).
- Late-time basin reverberation: |v| over basin vs rock nodes in time windows, in decades below
  the volume's peak velocity.
- Where the rupture is relative to the basin (fault trace and hypocentre in ssi indices).

Usage (from sw4_case/): scripts/basin_note.py output inputs/rupture/rupture.toml results/basin_note.json
"""

import json
import os
import re
import sys
import tomllib
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent))
from sw4io import SW4_PROJ, SSIVolume  # noqa: E402

DUMP = 4
SED_VS = 1500.0  # "sediment" threshold (m/s) for basin thickness


def lonlat_to_ssi(lon, lat, vol: SSIVolume):
    tr = Transformer.from_proj("EPSG:4326", SW4_PROJ, always_xy=True)
    e0, n0 = tr.transform(vol.lon0, vol.lat0)
    e, n = tr.transform(lon, lat)
    az = np.deg2rad(vol.azimuth)
    de, dn = np.asarray(e) - e0, np.asarray(n) - n0
    x = dn * np.cos(az) + de * np.sin(az)
    y = -dn * np.sin(az) + de * np.cos(az)
    return (x - vol.origin[0]) / vol.h, (y - vol.origin[1]) / vol.h


def main(outdir: Path, rupture_toml: Path, out: Path):
    vol = SSIVolume(outdir / "vol_ref.ssi")
    nt, ni, nj, nk = vol.shape
    h = vol.h
    with h5py.File(outdir / "material_ssigrid.h5") as f:
        vs = f["vs"][()]
    res = {}

    # sediment thickness: depth to first Vs >= SED_VS
    above = vs < SED_VS
    first_rock = np.where(above.all(axis=2), nk, np.argmax(~above, axis=2))
    thick = first_rock * h  # m
    basin = thick >= 1000.0
    ii, jj = np.nonzero(basin)
    res["basin_def"] = f"columns with Vs < {SED_VS:.0f} m/s down to >= 1 km depth"
    res["basin_i_range"] = [int(ii.min()), int(ii.max())]
    res["basin_j_range"] = [int(jj.min()), int(jj.max())]
    res["basin_n_columns"] = int(basin.sum())
    res["basin_fraction_of_surface"] = float(basin.mean())
    res["sediment_thickness_max_m"] = float(thick.max())
    imax, jmax = np.unravel_index(np.argmax(thick), thick.shape)
    res["deepest_column_ij"] = [int(imax), int(jmax)]
    res["vs_surface_basin_median"] = float(np.median(vs[:, :, 0][basin]))
    rock = thick <= 200.0
    res["vs_surface_rock_median"] = float(np.median(vs[:, :, 0][rock])) if rock.any() else None
    res["rock_n_columns"] = int(rock.sum())
    res["vs_at_3km_median"] = float(np.median(vs[:, :, 15]))
    # coarse map of sediment thickness (km), every 20 nodes (4 km)
    res["thickness_km_every_20_nodes_rows_i"] = (thick[::20, ::20] / 1000).round(1).tolist()

    # receivers
    recs = {}
    for p in sorted(outdir.glob("*.txt")):
        txt = p.read_text(errors="replace").splitlines()[:12]
        m = [ln for ln in txt if ln.startswith("# Actual location")]
        if not m:
            continue
        lon, lat = map(float, re.findall(r"[-+0-9.e]+", m[0].split(":")[1]))
        fi, fj = lonlat_to_ssi(lon, lat, vol)
        i, j = int(round(float(fi))), int(round(float(fj)))
        if 0 <= i < ni and 0 <= j < nj:
            recs[p.stem] = {"lon": lon, "lat": lat, "ssi_ij": [i, j], "vs_surface": float(vs[i, j, 0]),
                            "sediment_thickness_m": float(thick[i, j]),
                            "class": "basin" if basin[i, j] else ("rock" if rock[i, j] else "intermediate")}
    res["receivers"] = recs

    # rupture
    rt = tomllib.loads(rupture_toml.read_text())
    res["rupture_toml_keys"] = list(rt.keys())
    gj = json.loads((rupture_toml.parent / "fault.geojson").read_text())
    coords = gj["features"][0]["geometry"]["coordinates"]
    while isinstance(coords[0][0], list):
        coords = coords[0]
    tri, trj = lonlat_to_ssi([c[0] for c in coords], [c[1] for c in coords], vol)
    res["fault_outline_ssi_ij"] = [[round(float(a), 1), round(float(b), 1)] for a, b in zip(tri, trj)]

    # time windows: max |v| over basin vs rock surface nodes, and over the whole volume
    t = vol.frame_times(DUMP)
    peak = 0.0
    windows = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25.01)]
    wb = {w: 0.0 for w in windows}
    wr = {w: 0.0 for w in windows}
    wall = {w: 0.0 for w in windows}
    for s in range(0, nt, 10):
        v2 = np.zeros((min(10, nt - s), ni, nj, nk), np.float32)
        for c in range(3):
            u = vol.component(c, slice(s, s + 10))
            v2 += u * u
        v = np.sqrt(v2)
        fd = os.open(outdir / "vol_ref.ssi", os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        peak = max(peak, float(v.max()))
        for k, tk in enumerate(t[s : s + 10]):
            for w in windows:
                if w[0] < tk <= w[1]:
                    wb[w] = max(wb[w], float(v[k, :, :, 0][basin].max()))
                    wr[w] = max(wr[w], float(v[k, :, :, 0][rock].max()))
                    wall[w] = max(wall[w], float(v[k].max()))
    res["peak_speed_volume_m_s"] = peak
    res["windows"] = [
        {"t": list(w), "max_v_basin_surface": wb[w], "max_v_rock_surface": wr[w], "max_v_volume": wall[w],
         "basin_decades_below_peak": float(np.log10(peak / wb[w])),
         "rock_decades_below_peak": float(np.log10(peak / wr[w])),
         "basin_over_rock": wb[w] / wr[w]}
        for w in windows
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "thickness_km_every_20_nodes_rows_i"}, indent=1))
    for row in res["thickness_km_every_20_nodes_rows_i"]:
        print(" ".join(f"{x:4.1f}" for x in row))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
