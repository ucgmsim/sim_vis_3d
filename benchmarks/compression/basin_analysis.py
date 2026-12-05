#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "h5py>=3.12", "hdf5plugin>=5"]
# ///
"""Where is the basin, how far below the run's peak does its late motion sit, and at what period?

  basin_analysis.py [--input vol_ref.ssi] [--material material_ssigrid.h5]

Basin thickness per column = depth of the first node with Vs >= 2000 m/s. Surface nodes are
grouped into deep basin (>= 1.6 km) and shallow (<= 0.8 km). For each group: per-node peak hmag,
late-time (t >= T_LATE) max hmag, both in decades below hmag_p99.9; dominant late period.
Writes results/basin.json and results/basin_maps.npz (thickness, peak, late max, chosen sections).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import numpy as np
import svb_common as sc

T_LATE = 15.0  # s; rupture ends ~7 s, direct S across the domain by ~12 s


def main() -> None:
    """Write results/basin.json and results/basin_maps.npz."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=sc.REF_SSI)
    ap.add_argument(
        "--material", type=Path, default=sc.REPO / "sw4_case/output/material_ssigrid.h5"
    )
    a = ap.parse_args()
    st = sc.load_stats(a.input)
    with h5py.File(a.material, "r") as f:
        vs = f["vs"][()]
        h = float(f["ESSI xyz grid spacing"][0])
    ni, nj, nk = vs.shape
    hard = vs >= 2000.0
    kfirst = np.where(hard.any(axis=2), hard.argmax(axis=2), nk)
    thick_km = kfirst * h / 1000
    inp = sc.Input(a.input)
    nt = inp.nt
    tt = (np.arange(nt) + 1) * 0.1
    surf = np.zeros((nt, ni, nj), np.float32)
    surf_z = np.zeros((nt, ni, nj), np.float32)
    for t in range(nt):
        v = inp.frame(t)
        surf[t] = np.sqrt(v[0, :, :, 0] ** 2 + v[1, :, :, 0] ** 2)
        surf_z[t] = v[2, :, :, 0]
    vref = st["hmag_p999"]
    peak = surf.max(axis=0)
    late = surf[tt >= T_LATE].max(axis=0)
    deep = thick_km >= 1.6
    shallow = thick_km <= 0.8
    res = {
        "T_late_s": T_LATE,
        "vref_hmag_p999": vref,
        "thickness_km_percentiles": {
            q: float(np.percentile(thick_km, q)) for q in (5, 25, 50, 75, 95)
        },
        "frac_deep": float(deep.mean()),
        "frac_shallow": float(shallow.mean()),
    }
    for name, m in (
        ("deep_basin", deep),
        ("shallow", shallow),
        ("all", np.ones_like(deep)),
    ):
        if not m.any():
            continue
        res[name] = {
            "n": int(m.sum()),
            "peak_dec_below_vref_median": float(np.median(np.log10(vref / peak[m]))),
            "late_max_dec_below_vref_median": float(
                np.median(np.log10(vref / np.maximum(late[m], 1e-12)))
            ),
            "late_max_dec_below_vref_p95": float(
                np.percentile(np.log10(vref / np.maximum(late[m], 1e-12)), 95)
            ),
            "late_over_peak_median": float(np.median(late[m] / peak[m])),
        }
        # dominant late period (z and hmag spectrum averaged over the group's nodes)
        lz = surf_z[tt >= T_LATE][:, m]
        spec = (np.abs(np.fft.rfft(lz - lz.mean(axis=0), axis=0)) ** 2).mean(axis=1)
        fr = np.fft.rfftfreq(lz.shape[0], 0.1)
        res[name]["late_dominant_freq_hz"] = float(fr[1:][spec[1:].argmax()])
    # whole-volume late motion: decades below vref of the late max per node
    late_vol = np.zeros((ni, nj, nk), np.float32)
    for t in np.nonzero(tt >= T_LATE)[0]:
        v = inp.frame(int(t))
        np.maximum(late_vol, sc.scalar_from_xyz(v, "hmag"), out=late_vol)
    res["volume_late_max_dec_below_vref_percentiles"] = {
        q: float(np.percentile(np.log10(vref / np.maximum(late_vol, 1e-12)), q))
        for q in (5, 50, 95)
    }
    # a section across the basin edge: the j-line with the largest thickness range along i
    rng = thick_km.max(axis=0) - thick_km.min(axis=0)
    j_edge = int(rng.argmax())
    res["section_j"] = j_edge
    res["deep_point_ij"] = [
        int(x) for x in np.unravel_index(np.argmax(np.where(deep, late, 0)), late.shape)
    ]
    res["shallow_point_ij"] = (
        [
            int(x)
            for x in np.unravel_index(np.argmax(np.where(shallow, peak, 0)), peak.shape)
        ]
        if shallow.any()
        else None
    )
    (sc.RESULTS / "basin.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(
        sc.RESULTS / "basin_maps.npz", thickness_km=thick_km, peak=peak, late=late
    )
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
