#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "scipy", "h5py>=3.12", "hdf5plugin>=5", "matplotlib", "zfpy", "zstandard", "lz4", "blosc", "blosc2"]
# ///
"""Evidence figures for the RCH Fiordland / Wanaka case (sw4_case/rch), reference beside presets.

  render_rch.py --stores disp_rch_A.h5,disp_rch_B.h5 [--labels A,B] [--input .../rch/output/vel.ssi]

The grid is treated as index space (k = curvilinear layer, not depth). Writes to figures/:
  rch_a_surface_basin_peak     surface at ~35-40 s, whole window and the Wanaka crop
  rch_b_basin_section_coda     vertical sections through BDEEP at 60-80 s, colour range lowered
  rch_c_source_early           early frames near the source (surface and a section through it)
  rch_series_receivers         surface-path series at the receivers vs SW4's receiver files
Each panel also gets a _diff PNG of level differences (candidate - reference).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import svb_common as sc
from bench_display import Store
from render_figures import FIG, RefSrc, panel

RCH = sc.REPO / "sw4_case/rch/output"
BDEEP = (298, 415)  # Wanaka basin, deepest sediments
HYPO = (144, 45)  # hypocentre (i, j), 9 km below the local surface
RECEIVERS = {
    "BDEEP": (298, 415),
    "BEDGE": (235, 267),
    "RIDGE": (190, 161),
    "SRC": (141, 47),
}
BASIN = (slice(220, 340), slice(320, 451))  # Wanaka crop (i, j)


def n_of(t_s: float) -> int:
    """Frame index of time t (frame n is at 0.1 (n + 1) s)."""
    return round(t_s / 0.1) - 1


def read_usgs(path: Path) -> np.ndarray:
    """(n, 4) array t, vx, vy, vz from an SW4 USGS receiver file."""
    return np.loadtxt(path, comments="#")


def main() -> None:
    """Render the three requested views plus receiver series."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=RCH / "vel.ssi")
    ap.add_argument("--stores", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--prefix", default="rch_")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    st = sc.load_stats(a.input)
    inp = sc.Input(a.input)
    nt, ni, nj, nk = inp.shape
    shape3 = (ni, nj, nk)
    paths = [Path(p) for p in a.stores.split(",")]
    labels = a.labels.split(",") if a.labels else [p.stem for p in paths]
    stores = [Store(p, st) for p in paths]
    sources = [("reference f32 (SW4 ZFP 2e-5)", RefSrc(inp)), *zip(labels, stores)]
    cache: dict = {}

    def vol(src: object, t: int) -> dict[str, np.ndarray]:
        key = (id(src), t)
        if key not in cache:
            if len(cache) > 6:
                cache.clear()
            cache[key] = src.volume(t, shape3)
        return cache[key]

    def surf(t: int, crop: tuple | None = None) -> Callable:
        if crop is None:
            return lambda s: s.surface(t)
        return lambda s: {k: v[crop] for k, v in s.surface(t).items()}

    def sec_i(t: int, i: int) -> Callable:
        return lambda s: {k: v[i, :, :] for k, v in vol(s, t).items()}

    def sec_j(t: int, j: int) -> Callable:
        return lambda s: {k: v[:, j, :] for k, v in vol(s, t).items()}

    p = a.prefix
    tpk = n_of(37.8)
    panel(
        [
            ("surface hmag t=35.0s", "hmag", 1, surf(n_of(35.0))),
            ("surface hmag t=37.8s", "hmag", 1, surf(tpk)),
            ("Wanaka crop hmag t=37.8s", "hmag", 1, surf(tpk, BASIN)),
            ("Wanaka crop up t=37.8s", "up", 1, surf(tpk, BASIN)),
            ("Wanaka crop hmag t=37.8s range/10", "hmag", 10, surf(tpk, BASIN)),
        ],
        sources,
        st,
        f"{p}a_surface_basin_peak",
        "RCH (a): free surface at the Wanaka basin peak (x: i, y: j; crop i 220-339, j 320-450)",
    )
    i0, j0 = BDEEP
    panel(
        [
            (f"section i={i0} hmag t=60s range/30", "hmag", 30, sec_i(n_of(60.0), i0)),
            (
                f"section i={i0} hmag t=70s range/100",
                "hmag",
                100,
                sec_i(n_of(70.0), i0),
            ),
            (f"section i={i0} up t=70s range/100", "up", 100, sec_i(n_of(70.0), i0)),
            (
                f"section j={j0} hmag t=80s range/100",
                "hmag",
                100,
                sec_j(n_of(80.0), j0),
            ),
            (f"section j={j0} up t=80s range/30", "up", 30, sec_j(n_of(80.0), j0)),
        ],
        sources,
        st,
        f"{p}b_basin_section_coda",
        f"RCH (b): vertical sections through BDEEP (i={i0}, j={j0}) in the coda, colour range lowered "
        "(x: j or i, y: layer k downwards, index space)",
        origin="upper",
    )
    hi, hj = HYPO
    panel(
        [
            ("surface up t=2.0s", "up", 1, surf(n_of(2.0))),
            ("surface hmag t=4.0s", "hmag", 1, surf(n_of(4.0))),
            (f"section i={hi} hmag t=1.0s", "hmag", 1, sec_i(n_of(1.0), hi)),
            (f"section i={hi} hmag t=3.0s", "hmag", 1, sec_i(n_of(3.0), hi)),
            (f"section i={hi} up t=3.0s", "up", 1, sec_i(n_of(3.0), hi)),
        ],
        sources,
        st,
        f"{p}c_source_early",
        f"RCH (c): early frames near the source (hypocentre i={hi}, j={hj}, layer ~51)",
        origin="upper",
    )
    # series: stores' surface path (cheap) against SW4's own receiver files (same nodes)
    fig, ax = plt.subplots(
        len(RECEIVERS), 1, figsize=(11, 2.2 * len(RECEIVERS)), squeeze=False
    )
    tt = 0.1 * (np.arange(nt) + 1)
    sers = {lab: np.zeros((len(RECEIVERS), nt), np.float32) for lab in labels}
    for t in range(nt):
        for lab, s in zip(labels, stores):
            sf = s.surface(t)
            h = sf["hmag"] if "hmag" in sf else np.hypot(sf["x"], sf["y"])
            for r, (i, j) in enumerate(RECEIVERS.values()):
                sers[lab][r, t] = h[i, j]
    for r, name in enumerate(RECEIVERS):
        rec = read_usgs(RCH / f"{name}.txt")
        ax[r, 0].semilogy(
            rec[:, 0],
            np.hypot(rec[:, 1], rec[:, 2]),
            "k",
            lw=0.6,
            label="receiver file",
        )
        for lab in labels:
            ax[r, 0].semilogy(tt, np.maximum(sers[lab][r], 1e-8), lw=0.8, label=lab)
        ax[r, 0].set_ylabel(f"{name}\nhmag (m/s)", fontsize=7)
        ax[r, 0].set_ylim(1e-6, None)
    ax[0, 0].legend(fontsize=6)
    ax[-1, 0].set_xlabel("t (s)")
    fig.suptitle(
        "RCH receivers: surface hmag from the stores vs SW4 receiver output", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(FIG / f"{p}series_receivers.png", dpi=110)
    plt.close(fig)
    for s in stores:
        s.close()
    print("wrote figures to", FIG)


if __name__ == "__main__":
    main()
