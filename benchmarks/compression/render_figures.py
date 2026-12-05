#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "h5py>=3.12", "hdf5plugin>=5", "matplotlib", "zfpy", "zstandard", "lz4", "blosc", "blosc2"]
# ///
"""Side-by-side evidence figures: reference vs candidate stores, per viewer use case.

  render_figures.py --stores disp_real_A.h5,disp_real_B.h5 [--labels A,B] [--input vol_ref.ssi]

Writes PNGs to figures/: for each use case a panel of images (reference first, then each
candidate) and a panel of level differences (candidate - reference, colour levels 0..255).
Colour maps are stand-ins for DESIGN §7's LUTs (not yet defined): 'inferno' for the 2-decade
log magnitude, 'RdBu_r' for the signed asinh display. The display normalisation is §7's;
"range /r" means vmax lowered by r (the user re-scaling the colour bar to see weak motion).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import svb_common as sc
from bench_display import Store

FIG = Path(__file__).resolve().parent / "figures"


def level_img(kind: str, fields: dict, st: dict, r: float) -> np.ndarray:
    """Colour levels 0..255 of a 2D field under the section 7 display ("hmag" log or "up" asinh), range / r."""
    if kind == "hmag":
        h = (
            fields["hmag"]
            if "hmag" in fields
            else np.sqrt(fields["x"] ** 2 + fields["y"] ** 2)
        )
        return sc.hmag_level(h, st["hmag_p999"] / r)
    return sc.asinh_level(fields["z"], st["absz_p999"] / r)


def panel(
    views: list[tuple[str, str, float, Callable]],
    sources: list[tuple[str, object]],
    st: dict,
    fname: str,
    title: str,
    origin: str = "lower",
) -> None:
    """Write <fname>.png and <fname>_diff.png.

    views: (label, kind, r, getter(src) -> dict of 2D fields); sources: (label, store-like).
    origin: "upper" draws the second axis downwards (vertical sections, k = 0 on top).
    """
    nr, nc = len(sources), len(views)
    fig, ax = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.5 * nr), squeeze=False)
    fig2, ax2 = plt.subplots(
        max(1, nr - 1), nc, figsize=(2.6 * nc, 2.5 * max(1, nr - 1)), squeeze=False
    )
    refs = []
    for c, (vl, kind, r, get) in enumerate(views):
        lv_ref = None
        for rr, (sl, src) in enumerate(sources):
            lv = level_img(kind, get(src), st, r)
            if rr == 0:
                lv_ref = lv
            cmap = "inferno" if kind == "hmag" else "RdBu_r"
            ax[rr, c].imshow(
                lv.T,
                origin=origin,
                cmap=cmap,
                vmin=0,
                vmax=255,
                interpolation="nearest",
                aspect="auto",
            )
            ax[rr, c].set_xticks([])
            ax[rr, c].set_yticks([])
            if rr == 0:
                ax[rr, c].set_title(vl, fontsize=7)
            if c == 0:
                ax[rr, c].set_ylabel(sl, fontsize=7)
            if rr > 0:
                d = lv - lv_ref
                im = ax2[rr - 1, c].imshow(
                    d.T,
                    origin=origin,
                    cmap="PuOr",
                    vmin=-8,
                    vmax=8,
                    interpolation="nearest",
                    aspect="auto",
                )
                ax2[rr - 1, c].set_xticks([])
                ax2[rr - 1, c].set_yticks([])
                ax2[rr - 1, c].set_title(
                    f"{vl}\np99 |d|={np.percentile(np.abs(d), 99):.1f} max={np.abs(d).max():.0f}",
                    fontsize=6,
                )
                if c == 0:
                    ax2[rr - 1, c].set_ylabel(sl, fontsize=7)
        refs.append(lv_ref)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"{fname}.png", dpi=110)
    if nr > 1:
        fig2.colorbar(
            im, ax=ax2, shrink=0.6, label="level difference (candidate - reference)"
        )
        fig2.suptitle(
            title + " - level differences (+-8 levels full scale)", fontsize=9
        )
        fig2.savefig(FIG / f"{fname}_diff.png", dpi=110)
    plt.close(fig)
    plt.close(fig2)


class RefSrc:
    """Reference frames with the same accessor interface as a Store."""

    def __init__(self, inp: sc.Input) -> None:
        """Wrap an Input."""
        self.inp = inp
        self._t, self._v = None, None

    def _f(self, t: int) -> dict[str, np.ndarray]:
        if self._t != t:
            self._v, self._t = self.inp.frame(t), t
        return {"x": self._v[0], "y": self._v[1], "z": self._v[2]}

    def volume(self, t: int, shape3: tuple[int, int, int]) -> dict[str, np.ndarray]:
        """Full-resolution reference fields at frame t."""
        return self._f(t)

    def surface(self, t: int) -> dict[str, np.ndarray]:
        """Reference k=0 fields at frame t."""
        return {k: a[..., 0] for k, a in self._f(t).items()}


def main() -> None:
    """Render every use-case panel for the given stores."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=sc.REF_SSI)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    st = sc.load_stats(a.input)
    basin = json.loads((sc.RESULTS / "basin.json").read_text())
    maps = np.load(sc.RESULTS / "basin_maps.npz")
    inp = sc.Input(a.input)
    nt, ni, nj, nk = inp.shape
    shape3 = (ni, nj, nk)
    paths = [Path(p) for p in a.stores.split(",")]
    labels = (
        a.labels.split(",")
        if a.labels
        else [p.stem.replace("disp_", "") for p in paths]
    )
    stores = [Store(p, st) for p in paths]
    sources = [("reference f32", RefSrc(inp))] + list(zip(labels, stores))
    fm = np.array(st["frame_max"])
    t_peak = int(fm[:, 3].argmax())
    t_late, t_end = 199, nt - 1
    jsec = basin["section_j"]
    cache = {}

    def vol(src: object, t: int) -> dict[str, np.ndarray]:
        key = (id(src), t)
        if key not in cache:
            if len(cache) > 12:
                cache.clear()
            cache[key] = src.volume(t, shape3)
        return cache[key]

    def surf(t: int) -> Callable:
        return lambda s: s.surface(t)

    def sec_j(t: int) -> Callable:
        return lambda s: {k: v[:, jsec, :] for k, v in vol(s, t).items()}

    def depth(t: int, k: int) -> Callable:
        return lambda s: {k_: v[:, :, k] for k_, v in vol(s, t).items()}

    p = a.prefix
    # 1. basin resonance: late frames, colour range lowered
    panel(
        [
            (
                f"surface hmag t={0.1 * (t_late + 1):.1f}s range/1",
                "hmag",
                1,
                surf(t_late),
            ),
            (
                f"surface hmag t={0.1 * (t_late + 1):.1f}s range/30",
                "hmag",
                30,
                surf(t_late),
            ),
            (
                f"surface hmag t={0.1 * (t_end + 1):.1f}s range/100",
                "hmag",
                100,
                surf(t_end),
            ),
            (
                f"surface up t={0.1 * (t_end + 1):.1f}s range/100",
                "up",
                100,
                surf(t_end),
            ),
            (
                f"depth 1 km hmag t={0.1 * (t_end + 1):.1f}s range/100",
                "hmag",
                100,
                depth(t_end, 5),
            ),
        ],
        sources,
        st,
        f"{p}uc1_basin_late_lowered_range",
        "Use case 1: basin resonance, late frames, colour range lowered",
    )
    # 1b. vertical section through the basin edge, with Vs
    panel(
        [
            (
                f"section j={jsec} hmag t={0.1 * (t_peak + 1):.1f}s",
                "hmag",
                1,
                sec_j(t_peak),
            ),
            (
                f"section j={jsec} hmag t={0.1 * (t_late + 1):.1f}s range/30",
                "hmag",
                30,
                sec_j(t_late),
            ),
            (
                f"section j={jsec} up t={0.1 * (t_late + 1):.1f}s range/30",
                "up",
                30,
                sec_j(t_late),
            ),
            (
                f"section j={jsec} up t={0.1 * (t_end + 1):.1f}s range/100",
                "up",
                100,
                sec_j(t_end),
            ),
        ],
        sources,
        st,
        f"{p}uc1_basin_edge_section",
        f"Use case 1: vertical section j={jsec} through the basin edge "
        "(x: i, y: depth index k downwards; Vs in uc1_vs_section.png)",
        origin="upper",
    )
    with h5py.File(sc.REPO / "sw4_case/output/material_ssigrid.h5", "r") as f:
        vs = f["vs"][()]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    im = ax[0].imshow(vs[:, jsec, :].T, origin="upper", cmap="viridis_r", aspect="auto")
    fig.colorbar(im, ax=ax[0], label="Vs (m/s)")
    ax[0].set_title(f"Vs section j={jsec} (k down)", fontsize=8)
    im = ax[1].imshow(maps["thickness_km"].T, origin="lower", cmap="viridis")
    ax[1].axhline(jsec, color="w", lw=0.8)
    fig.colorbar(im, ax=ax[1], label="depth to Vs>=2 km/s (km)")
    ax[1].set_title("basin thickness; white = section", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"{p}uc1_vs_section.png", dpi=110)
    plt.close(fig)
    # 3. wave guide / tomography: deeper sections at mid times (the test case has no clear wave guide)
    panel(
        [
            (
                f"depth 4 km hmag t={0.1 * (t_peak + 1):.1f}s",
                "hmag",
                1,
                depth(t_peak, 20),
            ),
            (f"depth 8 km up t={0.1 * (t_peak + 1):.1f}s", "up", 1, depth(t_peak, 40)),
            (
                f"depth 12 km hmag t={0.1 * (t_late + 1):.1f}s range/30",
                "hmag",
                30,
                depth(t_late, 60),
            ),
        ],
        sources,
        st,
        f"{p}uc3_depth_slices",
        "Use case 3 proxy: depth slices (no wave guide in this model)",
    )
    # 4. source propagation: early frames near the fault, default range
    early = [19, 39, 59]
    panel(
        [(f"surface up t={0.1 * (t + 1):.1f}s", "up", 1, surf(t)) for t in early]
        + [
            (f"depth 6 km hmag t={0.1 * (t + 1):.1f}s", "hmag", 1, depth(t, 30))
            for t in early[1:]
        ],
        sources,
        st,
        f"{p}uc4_source_early",
        "Use case 4: rupture-time frames, default range",
    )
    # 2. surface at peak and late (flat test case: no topography)
    panel(
        [
            (f"surface hmag peak t={0.1 * (t_peak + 1):.1f}s", "hmag", 1, surf(t_peak)),
            (f"surface up peak t={0.1 * (t_peak + 1):.1f}s", "up", 1, surf(t_peak)),
            ("surface hmag t=2.0s (quiet, early)", "hmag", 1, surf(19)),
            (
                f"surface hmag t={0.1 * (t_late + 1):.1f}s range/10",
                "hmag",
                10,
                surf(t_late),
            ),
        ],
        sources,
        st,
        f"{p}uc2_surface_peak_late",
        "Use case 2 proxy: free surface at peak and late (flat model)",
    )
    # series at the deep-basin point and a shallow point (surface path and volume path)
    pts = {
        "deep basin": tuple(basin["deep_point_ij"]) + (0,),
        "shallow": tuple(basin["shallow_point_ij"]) + (0,),
        "depth 4 km": (80, 80, 20),
    }
    fig, ax = plt.subplots(len(pts), 2, figsize=(11, 2.4 * len(pts)), squeeze=False)
    tt = (np.arange(nt) + 1) * 0.1
    ser = {}
    for t in range(nt):
        for sl, src in sources:
            vv = vol(src, t)
            for pn, pp in pts.items():
                ser.setdefault((sl, pn), []).append(
                    (
                        vv["z"][pp],
                        (
                            vv["hmag"][pp]
                            if "hmag" in vv
                            else np.hypot(vv["x"][pp], vv["y"][pp])
                        ),
                    )
                )
        cache.clear()
    for r, pn in enumerate(pts):
        for sl, _ in sources:
            s = np.array(ser[(sl, pn)])
            ax[r, 0].plot(tt, s[:, 0], lw=0.8, label=sl)
            ax[r, 1].semilogy(tt, np.maximum(s[:, 1], 1e-7), lw=0.8, label=sl)
        ax[r, 0].set_ylabel(f"{pn}\nvz (m/s, down)", fontsize=7)
        ax[r, 1].set_ylabel("hmag (m/s)", fontsize=7)
    ax[0, 0].legend(fontsize=6)
    ax[-1, 0].set_xlabel("t (s)")
    ax[-1, 1].set_xlabel("t (s)")
    fig.suptitle(
        "Picked-point series (volume path, k=0 node of the volume datasets)", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(FIG / f"{p}series_points.png", dpi=110)
    plt.close(fig)
    for s in stores:
        s.close()
    print("wrote figures to", FIG)


if __name__ == "__main__":
    main()
