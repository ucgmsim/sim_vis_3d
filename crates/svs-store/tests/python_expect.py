"""Expectations for svs-store's `Hdf5Store` tests from the Python reference reader.

Run by `tests/hdf5_store.rs` as ``uv run python python_expect.py STORE OUT.json FRAMES``
(FRAMES comma-separated). Writes, for every pyramid level: whole axis planes of
``/vol{L}/mag`` on all three axes (first, middle, last index and both sides of every
chunk boundary) as predictor-undone codes in ``[i][j][k]`` slab order (`ViewStore.codes`),
the surface frames, peak planes, Vs planes (float16 bits) when the store has
material, and the rupture products (`ViewStore.rupture`). Levels below the store's
``volume_finest_level`` (DESIGN.md §31) have no volume: shape ``[0, 0, 0]``, no planes.
"""

import json
import sys
from pathlib import Path

import numpy as np

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store.viewstore import ViewStore, read_coded


def plane_indices(n: int, edge: int) -> list[int]:
    """First, middle and last index, and the indices on both sides of chunk edges."""
    out = {0, n // 2, n - 1}
    for b in range(edge, n, edge):
        out.update((b - 1, b))
    return sorted(out)


def slab(index: int, axis: int) -> list[slice]:
    """The selection of the plane `index` along `axis` of a 3-D dataset."""
    box = [slice(None)] * 3
    box[axis] = slice(index, index + 1)
    return box


def main() -> None:
    """Write the expectations of the store named on the command line."""
    store, out, frames_arg = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    frames = [int(f) for f in frames_arg.split(",")]
    vs = ViewStore(store)
    result: dict = {"vref": vs.vref, "vclip": vs.vclip, "levels": [], "planes": []}
    result["surfaces"] = []
    result["decades"] = float(vs.decades)
    result["decoded"] = []
    first = vs.volume_finest_level
    result["volume_finest_level"] = first
    # DESIGN.md §32.3: a slab store also has level 0 for its leading layers.
    slab_nk = vs.level0_layers() if first > 0 else 0
    result["slab_nk"] = slab_nk
    for level in range(vs.layout.levels):
        for frame in frames:
            codes = vs.surface_codes(slice(frame, frame + 1), level)[0]
            result["surfaces"].append(
                {"level": level, "frame": frame, "codes": codes.ravel().tolist()}
            )
        if level < first and not (level == 0 and slab_nk):
            result["levels"].append([0, 0, 0])
            continue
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

    peak = fmt.PEAK.format(field="mag")
    result["peak_planes"] = []
    result["peak_level"] = first
    for axis in range(3):
        n = vs._dataset(peak)[0].shape[axis]
        for index in (0, n // 2, n - 1):
            codes = vs.codes(peak, slab(index, axis))
            result["peak_planes"].append(
                {"axis": axis, "index": index, "codes": codes.ravel().tolist()}
            )

    file = vs._file()
    result["material"] = None
    result["surface_vs_f16_bits"] = None
    if fmt.MATERIAL_VS_SURFACE_CODE in file:
        result["material"] = []
        surface = vs.surface_vs()
        assert surface is not None
        result["surface_vs_f16_bits"] = (
            surface.astype(np.float16).view(np.uint16).ravel().tolist()
        )
        for level in ([0] if slab_nk else []) + list(range(first, vs.layout.levels)):
            path = fmt.MATERIAL_VS_CODE.format(level=level)
            attrs = file[path].attrs
            data = (
                fmt.vs_decode(
                    read_coded(file[path], dict(attrs), [slice(None)] * 3, 3),
                    float(attrs["min"]),
                    float(attrs["max"]),
                )
                .astype(np.float32)
                .astype(np.float16)
                .view(np.uint16)
            )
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
    elif fmt.MATERIAL.format(name="vs") in file:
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
                    "quad_vertices_km": np.asarray(quads.quad_vertices_km)
                    .ravel()
                    .tolist(),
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
