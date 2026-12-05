"""Expectations for svs-store's `Hdf5Store` tests from the Python reference reader.

Run by `tests/hdf5_store.rs` as ``uv run python python_expect.py STORE OUT.json FRAMES``
(FRAMES comma-separated). Writes, for every pyramid level: whole axis planes of
``/vol{L}/mag`` on all three axes (first, middle, last index and both sides of every
chunk boundary) as predictor-undone codes in ``[i][j][k]`` slab order (`ViewStore.codes`),
the surface frames, level-0 peak planes, Vs planes (float16 bits) when the store has
material, and the rupture products (`ViewStore.rupture`).
"""

import json
import sys
from pathlib import Path

import numpy as np

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store.viewstore import ViewStore


def plane_indices(n: int, edge: int) -> list[int]:
    """First, middle and last index, and the indices on both sides of chunk edges."""
    out = {0, n // 2, n - 1}
    for b in range(edge, n, edge):
        out.update((b - 1, b))
    return sorted(out)


def slab(index: int, axis: int) -> list[slice]:
    box = [slice(None)] * 3
    box[axis] = slice(index, index + 1)
    return box


def main() -> None:
    store, out, frames_arg = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    frames = [int(f) for f in frames_arg.split(",")]
    vs = ViewStore(store)
    result: dict = {"vref": vs.vref, "vclip": vs.vclip, "levels": [], "planes": []}
    result["surfaces"] = []
    result["decades"] = float(vs.decades)
    result["decoded"] = []
    for level in range(vs.layout.levels):
        path = fmt.VOLUME.format(level=level, field="mag")
        shape = vs.level_shape(level)
        result["levels"].append(list(shape))
        chunks = vs._dataset(path)[0].chunks[1:]
        for axis in range(3):
            for index in plane_indices(shape[axis], chunks[axis]):
                for frame in frames:
                    codes = vs.codes(path, (frame, *slab(index, axis)))
                    result["planes"].append(
                        {
                            "level": level,
                            "axis": axis,
                            "index": index,
                            "frame": frame,
                            "codes": codes.ravel().tolist(),
                        }
                    )
        # Physical values (ViewStore.read, float32) of the middle plane of each axis at
        # the first frame: checks the decades / floor the Rust decoder uses.
        for axis in range(3):
            index = shape[axis] // 2
            values = vs.read(path, (frames[0], *slab(index, axis)))
            result["decoded"].append(
                {
                    "level": level,
                    "axis": axis,
                    "index": index,
                    "frame": frames[0],
                    "values": values.astype(np.float32).ravel().tolist(),
                }
            )
        for frame in frames:
            codes = vs.surface_codes(slice(frame, frame + 1), level)[0]
            result["surfaces"].append(
                {"level": level, "frame": frame, "codes": codes.ravel().tolist()}
            )

    peak = fmt.PEAK.format(field="mag")
    result["peak_planes"] = []
    for axis in range(3):
        n = vs.meta.grid.shape[axis]
        for index in (0, n // 2, n - 1):
            codes = vs.codes(peak, slab(index, axis))
            result["peak_planes"].append(
                {"axis": axis, "index": index, "codes": codes.ravel().tolist()}
            )

    file = vs._file()
    result["material"] = None
    if fmt.MATERIAL.format(name="vs") in file:
        result["material"] = []
        for level in range(vs.layout.levels):
            path = (
                fmt.MATERIAL.format(name="vs")
                if level == 0
                else fmt.MATERIAL_VS_LEVEL.format(level=level)
            )
            data = file[path][()].astype(np.float16).view(np.uint16)
            for axis in range(3):
                index = data.shape[axis] // 2
                plane = data[tuple(slab(index, axis))]
                result["material"].append(
                    {
                        "level": level,
                        "axis": axis,
                        "index": index,
                        "f16_bits": plane.ravel().tolist(),
                    }
                )

    rupture = vs.rupture()
    result["rupture"] = None
    if rupture is not None:
        segments = []
        for name, quads in rupture.segments.items():
            levels, lines = rupture.isochrones[name]
            segments.append(
                {
                    "name": name,
                    "quad_vertices_km": np.asarray(quads.quad_vertices_km).ravel().tolist(),
                    "triangles": np.asarray(quads.triangles).ravel().tolist(),
                    "cell_ij": np.asarray(quads.cell_ij).ravel().tolist(),
                    "slip_m": np.asarray(quads.slip_m).ravel().tolist(),
                    "final_slip_m": np.asarray(quads.final_slip_m).tolist(),
                    "onset_s": np.asarray(quads.onset_s).tolist(),
                    "isochrone_level_s": np.asarray(levels).tolist(),
                    "isochrone_lengths": [len(line) for line in lines],
                    "isochrone_polylines": [
                        v for line in lines for v in np.asarray(line).ravel().tolist()
                    ],
                }
            )
        result["rupture"] = {
            "segments": segments,
            "slip_time_s": np.asarray(rupture.slip_time_s).tolist(),
            "slip_max_m": rupture.slip_max_m,
            "hypocentre_km": np.asarray(rupture.hypocentre_km).tolist(),
            "moment_time_s": np.asarray(rupture.moment_time_s).tolist(),
            "moment_rate": {
                k: np.asarray(v).tolist() for k, v in rupture.moment_rate.items()
            },
            "m0_nm": rupture.m0_nm,
        }
    out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
