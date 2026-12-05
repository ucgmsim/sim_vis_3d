"""Draw a store's /context over its surface, to check the context lands right.

Background: surface elevation (curvilinear runs) or surface Vs, in world km.
Drawn: coast, lakes, rivers, roads, NZCVM basins (as stored), towns and
stations. Development only::

    uv run --with matplotlib python scripts/plot_context_check.py STORE OUT.png
"""

import argparse
from pathlib import Path

import h5py
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects

from sim_vis_3d import context as ctx
from sim_vis_3d.geometry import M_PER_KM

LINE_STYLE = {
    "coast": {"color": "#0033cc", "lw": 1.6},
    "lake": {"color": "#00a2ff", "lw": 1.6},
    "river": {"color": "#7fd4ff", "lw": 0.6},
    "road": {"color": "#d4a000", "lw": 0.8, "ls": ":"},
    "basin": {"color": "#ff6a00", "lw": 1.8},
}
HALO = [patheffects.withStroke(linewidth=2.5, foreground="white")]


def main() -> None:
    """Draw one store."""
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context-dir", type=Path, default=ctx.DEFAULT_CONTEXT_DIR)
    parser.add_argument("--max-town-labels", type=int, default=25)
    args = parser.parse_args()
    with h5py.File(args.store, "r") as file:
        frame = ctx.StoreFrame.from_file(file)
        stored = ctx.read_context(file)
        assert stored is not None, "store has no /context"
        if frame.surface_elevation_m is not None:
            background, label, cmap = frame.surface_elevation_m, "elevation (m)", "gray"
        else:
            background = file["/material/vs"][:, :, 0]
            label, cmap = "surface Vs (m/s)", "gray"
    xmin, xmax, ymin, ymax = frame.extent_km
    half = frame.h_m / M_PER_KM / 2
    width = 11.0
    fig, ax = plt.subplots(
        figsize=(width, width * (ymax - ymin) / (xmax - xmin) * 0.92 + 0.6)
    )
    image = ax.imshow(
        background,
        origin="lower",
        extent=(xmin - half, xmax + half, ymin - half, ymax + half),
        cmap=cmap,
        interpolation="nearest",
    )
    fig.colorbar(image, ax=ax, label=label, shrink=0.7)
    for kind, lines in stored.lines.items():
        for n, xy in enumerate(lines.features):
            ax.plot(
                xy[:, 0],
                xy[:, 1],
                **LINE_STYLE[kind],
                label=kind if n == 0 else None,
            )
            if kind == "basin" and lines.names[n] and len(xy) > 20:
                k = int(np.argmax(xy[:, 1]))
                ax.annotate(
                    lines.names[n],
                    xy[k],
                    color=LINE_STYLE["basin"]["color"],
                    fontsize=8,
                    style="italic",
                    path_effects=HALO,
                )
    p = stored.places
    towns, stations = p.kind == 0, p.kind == 1
    ax.plot(*p.xy_km[stations].T, "^", ms=4, color="#7b2cbf", label="station")
    for xy, name in zip(p.xy_km[stations], np.array(p.names)[stations], strict=True):
        ax.annotate(
            name,
            xy,
            fontsize=6,
            color="#7b2cbf",
            xytext=(2, -7),
            path_effects=HALO,
            textcoords="offset points",
        )
    ax.plot(*p.xy_km[towns].T, "o", ms=4, color="black", mfc="white", label="town")
    for xy, name, rank in zip(
        p.xy_km[towns], np.array(p.names)[towns], p.rank[towns], strict=True
    ):
        if rank < args.max_town_labels:
            ax.annotate(
                name,
                xy,
                fontsize=8,
                weight="bold",
                xytext=(3, 3),
                path_effects=HALO,
                textcoords="offset points",
            )
    ax.set_xlim(xmin - 1, xmax + 1)
    ax.set_ylim(ymin - 1, ymax + 1)
    ax.set_aspect("equal")
    ax.set_xlabel("world X = SW4 y (km)")
    ax.set_ylabel("world Y = SW4 x (km)")
    ax.set_title(f"{args.store.name}: context check", fontsize=10)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)


if __name__ == "__main__":
    main()
