#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Project the cost of ssioutput in a production topography-paper run.

Reference run: event 2013p543824, 1 Hz, with topography, cascade job 3. Grid,
step count and wall time are copied from its SW4 log and PBS job script:
/home/jake/papers/topography-monorepo/analysis/data/derived/explore/variance/
lfnumerics/logs/events/2013p543824/log/job/3/sw4_topo/01/{sw4.log,job}

ssioutput can only write the TOP grid (g3: curvilinear, h = 100 m, 0-3 km below
the free surface), so that is what is projected. Compression ratios come from
the sim_vis_3d test case (results/zfp_study.json, results/zfp_loose.json) and
SW4-side cost from the overhead runs (results/overhead.json); see README D.

Usage (from sw4_case/):
  scripts/storage_projection.py results/zfp_study.json results/zfp_loose.json results/overhead.json \
      results/storage_projection.md
"""

import json
import math
import sys
from pathlib import Path

# --- production run (from its SW4 log / job script)
GRIDS = [  # name, h, Nx, Ny, Nz, type, z range (m, below the free surface for the curvilinear ones)
    ("g3", 100, 6521, 3081, 35, "curvilinear", "0-3000"),
    ("g2", 200, 3261, 1541, 33, "curvilinear", "3000-8550"),
    ("g1", 200, 3261, 1541, 83, "Cartesian", "8550-24950"),
    ("g0", 400, 1631, 771, 104, "Cartesian", "24950-66150"),
]
SPONGE = 12000.0  # supergrid width, m
DURATION = 160.535  # s
DT = 1.34259872e-02  # s
NSTEPS = 11957
WALL_S = 14802.0  # SW4 wall time
CORES = 384 * 4  # 384 MPI ranks x 4 OpenMP threads, 8 exclusive nodes
NODES = 8
RANKS = 384
EXISTING_OUTPUT_S = 182.0  # SW4 "output" timer, avg per rank (47,647 receivers + surface images)

# --- test case (overhead runs: 50 frames, 8 ranks, 161 x 161 x 71 x 3 values per frame)
TEST_VALUES_PER_FRAME = 161 * 161 * 71 * 3
TEST_RANKS = 8
TEST_FRAMES = 50


def fmt(b):
    for unit, s in [("TB", 1e12), ("GB", 1e9), ("MB", 1e6)]:
        if b >= s:
            return f"{b / s:.3g} {unit}"
    return f"{b:.3g} B"


def main(study_p, loose_p, overhead_p, out):
    st = json.loads(Path(study_p).read_text())
    lo = json.loads(Path(loose_p).read_text())
    oh = json.loads(Path(overhead_p).read_text())

    h, nx, ny, nz = 100, 6521, 3081, 35
    sp = int(round(SPONGE / h))
    nxi, nyi = nx - 2 * sp, ny - 2 * sp
    cases = {  # label -> (nx, ny, nz)
        "g3 whole (incl. sponge), 0-3 km": (nx, ny, nz),
        "g3 interior, 0-3 km (depth=3000)": (nxi, nyi, nz),
        "g3 interior, 0-2 km (depth=2000)": (nxi, nyi, 21),
        "g3 interior, 0-1 km (depth=1000)": (nxi, nyi, 11),
    }
    d7 = 7 * DT  # dumpInterval=7 -> 0.0940 s
    d8 = 8 * DT  # dumpInterval=8 -> 0.1074 s
    frames = {
        f"dumpInterval=8 ({d8:.4f} s)": NSTEPS // 8,
        f"dumpInterval=15 ({15 * DT:.3f} s)": NSTEPS // 15,
    }
    ratios = {
        "raw float32": 1.0,
        "zfp-accuracy 1e-3*PGV": st["offline"]["acc_1e-3_peak"]["ratio_3comp"],
        "zfp-accuracy 1e-2*PGV": st["offline"]["acc_1e-2_peak"]["ratio_3comp"],
        "zfp-accuracy 3e-2*PGV": lo["acc_3e-2_peak"]["ratio_3comp"],
        "zfp-accuracy 1e-1*PGV": lo["acc_1e-1_peak"]["ratio_3comp"],
        "zfp-precision 10": lo["precision_10"]["ratio_3comp"],
    }
    # SW4-side seconds per value per rank, from the essi timer of the overhead runs
    per_value = {k: v["essi_avg_s"] / (TEST_FRAMES * TEST_VALUES_PER_FRAME / TEST_RANKS) for k, v in oh.items()
                 if v.get("essi_avg_s") is not None}

    L = ["# ssioutput cost projection: production run 2013p543824 (1 Hz, topography)", ""]
    L += [f"Run: {NSTEPS} steps of dt = {DT} s, {DURATION} s simulated; {RANKS} ranks x 4 threads on {NODES} "
          f"nodes; SW4 wall {WALL_S:.0f} s = {WALL_S / 3600:.2f} h = {CORES * WALL_S / 3600:.0f} core-h "
          f"({NODES * WALL_S / 3600:.1f} node-h). Its own output (47,647 receivers + surface images) costs "
          f"{EXISTING_OUTPUT_S:.0f} s per rank ({100 * EXISTING_OUTPUT_S / WALL_S:.1f} %).", ""]
    L += ["## Grids (SW4 log)", "", "| grid | h (m) | Nx x Ny x Nz | points | type | z (m) |", "|---|---|---|---|---|---|"]
    for g in GRIDS:
        L.append(f"| {g[0]} | {g[1]} | {g[2]} x {g[3]} x {g[4]} | {g[2] * g[3] * g[4]:.4g} | {g[5]} | {g[6]} |")
    L += ["", f"ssioutput covers g3 only. Interior (12 km sponge removed): {nxi} x {nyi} x {nz} = "
          f"{nxi * nyi * nz:.4g} points. dt does not divide 0.1 s: dumpInterval=7 gives {d7:.4f} s, 8 gives "
          f"{d8:.4f} s (no extra compute); forcing exactly 0.1 s needs dt = 0.0125 s, i.e. +7.4 % time steps "
          f"(~{0.074 * CORES * WALL_S / 3600:.0f} core-h), which is not worth it for a display product.", ""]

    L += ["## Transient .ssi size (3 components, float32; + 'z coordinates' once, uncompressed)", ""]
    hdr = "| window | frames | " + " | ".join(ratios) + " |"
    L += [hdr, "|" + "---|" * (2 + len(ratios))]
    for cl, (a, b, c) in cases.items():
        zc = a * b * c * 4
        for fl, nf in frames.items():
            raw = a * b * c * 3 * 4 * nf
            cells = [fmt(raw / r + zc) for r in ratios.values()]
            L.append(f"| {cl} | {fl}: {nf} | " + " | ".join(cells) + " |")
    L += ["", "Ratios: " + ", ".join(f"{k} {v:.1f}" for k, v in ratios.items()) + " (measured on the test case's "
          "velocity volume; tolerances relative to the volume's peak velocity).", ""]

    L += ["## Added SW4 wall time and core-hours", "",
          "Measured per-value cost of the `essi` timer (copy to buffer + ZFP encode + collective HDF5 write) on the "
          "test case (8 ranks, local NVMe), scaled to the values each production rank owns. The collective write to "
          "a parallel file system is not measured here; at these compressed sizes (tens to hundreds of MB per "
          "frame) it should be small, but check on the first production run.", ""]
    L += ["| setting | test: us per value per rank | window | frames | added wall (s) | % of run | core-h |",
          "|---|---|---|---|---|---|---|"]
    for k, pv in per_value.items():
        for cl in ["g3 interior, 0-3 km (depth=3000)", "g3 interior, 0-1 km (depth=1000)"]:
            a, b, c = cases[cl]
            for fl, nf in list(frames.items())[:1]:
                vals_rank = a * b * c * 3 / RANKS
                added = pv * vals_rank * nf
                L.append(f"| {k} | {pv * 1e6:.3f} | {cl} | {nf} | {added:.0f} | {100 * added / WALL_S:.1f} | "
                         f"{CORES * added / 3600:.0f} |")
    L.append("")
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], Path(a[3]))
