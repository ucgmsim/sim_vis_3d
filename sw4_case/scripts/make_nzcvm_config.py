"""Write the NZCVM config (JSON) for the sim_vis_3d SW4 test case.

The layer stack is copied verbatim from a production realisation of the
topography paper (0.5 Hz "squashed" set), with the container path /nzcvm/
rewritten to the local NZCVM checkout. The grid is a single 200 m SW4 block
on a flat nominal ("squashed" decay) surface, i.e. SW4 runs without a
topography command.

Usage: python make_nzcvm_config.py <realisation.json> <out.json>
"""

import json
import sys
from pathlib import Path

NZCVM_ROOT = "/home/jake/src/nzcvm"

# Domain: centre, horizontal extents (m) and depth (m) of the *padded* SW4 box
# (32 x 32 x 14 km interior + 6 km supergrid sponge on the sides and bottom;
# the sfile goes 2 km deeper than the SW4 domain).
CENTRE_LON, CENTRE_LAT = 172.66, -43.56
EXTENT_EAST = 44000.0
EXTENT_NORTH = 44000.0
DEPTH = 22000.0  # SW4 domain is 20 km; +2 km so ghost points below z=20 km are inside the sfile
H = 200.0


def rewrite_paths(obj):
    if isinstance(obj, dict):
        return {k: rewrite_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite_paths(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("/nzcvm/"):
        return obj.replace("/nzcvm", NZCVM_ROOT, 1)
    return obj


def main(realisation: Path, out: Path) -> None:
    layers = rewrite_paths(json.loads(realisation.read_text())["nzcvm"]["layers"])
    config = {
        "metadata": {
            "title": "sim_vis_3d SW4 test case: Christchurch / Canterbury basin, flat surface",
        },
        "grid": {
            "type": "sw4",
            "surface": f"{NZCVM_ROOT}/resources/dem.zarr",
            # nzcvm: extent_x runs along i (east for azimuth 0), extent_y along j (north).
            "extent_x": EXTENT_EAST,
            "extent_y": EXTENT_NORTH,
            "orientation": {
                "crs": "EPSG:2193",
                "azimuth": 0.0,
                "origin_lon": CENTRE_LON,
                "origin_lat": CENTRE_LAT,
            },
            "refinements": {"layer_200m": {"resolution": H, "bottom": DEPTH}},
            # Same decay as the production no-topography ("squashed") variant.
            "decay": {"type": "squashed"},
            "chunks": {"i": 256, "j": 256},
        },
        "layers": layers,
    }
    out.write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
