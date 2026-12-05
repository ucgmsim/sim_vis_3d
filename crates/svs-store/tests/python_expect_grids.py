"""Multi-grid expectations for svs-store's `Hdf5Store` tests (DESIGN.md §32).

Run by `tests/multigrid.rs` as ``uv run python python_expect_grids.py STORE OUT.json FRAME``.
Writes, for every grid of a format-3 store: its level shapes (``[0, 0, 0]`` where a level
is not stored; a slab's level 0 has ``level0_nk`` layers), the first, middle and last plane
of every stored level on every axis at FRAME as predictor-undone codes in ``[i][j][k]``
order (`ViewStore.codes`), the peak codes at the grid's finest level, its layer depths
(`ViewStore.layer_depths`), and `ViewStore.locate_depth` at a sweep of depths covering
every interface.
"""

import json
import sys
from pathlib import Path

import numpy as np

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store.viewstore import ViewStore


def main() -> None:
    """Write the expectations of the store named on the command line."""
    store, out, frame = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    vs = ViewStore(store)
    assert vs.grids, f"{store} is single-grid"
    result: dict = {"frame": frame, "grids": [], "locate": []}
    for meta in vs.grids:
        n = meta.position
        layout = vs.grid_layout(n)
        slab = vs.level0_layers(n) if meta.volume_finest_level > 0 else 0
        grid: dict = {
            "n": n,
            "h_m": meta.h_m,
            "shape": list(meta.shape),
            "origin_m": list(meta.origin_m),
            "volume_finest_level": meta.volume_finest_level,
            "level0_nk": slab if meta.volume_finest_level > 0 else meta.shape[2],
            "depth_top_m": meta.depth_top_m,
            "depth_bottom_m": meta.depth_bottom_m,
            "layer_depth_m": vs.layer_depths(n).tolist(),
            "levels": [],
            "planes": [],
        }
        for level in range(layout.levels):
            stored = level >= meta.volume_finest_level or (level == 0 and slab)
            if not stored:
                grid["levels"].append([0, 0, 0])
                continue
            shape = vs.level_shape(level, n)
            grid["levels"].append(list(shape))
            path = fmt.GRIDS_VOLUME.format(grid=n, level=level, field="mag")
            for axis in range(3):
                for index in sorted({0, shape[axis] // 2, shape[axis] - 1}):
                    box = [slice(None)] * 3
                    box[axis] = slice(index, index + 1)
                    codes = vs.codes(path, (frame, *box))
                    grid["planes"].append(
                        {
                            "level": level,
                            "axis": axis,
                            "index": index,
                            "codes": np.asarray(codes).ravel().tolist(),
                        }
                    )
        peak = fmt.GRIDS_PEAK.format(grid=n, field="mag")
        grid["peak_codes"] = np.asarray(vs.codes(peak, (slice(None),) * 3)).ravel().tolist()
        result["grids"].append(grid)
    bottom = vs.grids[-1].depth_bottom_m
    for z in np.linspace(-200.0, bottom + 200.0, 97).tolist() + [
        g.depth_top_m + d for g in vs.grids[1:] for d in (-1e-3, 0.0, 1e-3)
    ]:
        g, k = vs.locate_depth(z)
        result["locate"].append({"z_m": z, "grid": g, "k": k})
    out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
