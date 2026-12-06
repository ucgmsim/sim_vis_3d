"""Expectations for svs-store's opt-in real-store test from the Python reference reader.

Run by `tests/hdf5_store.rs` as ``uv run python python_expect.py STORE OUT.json FRAMES``
(FRAMES comma-separated). Writes, for every grid: its shape, slab, depth bounds, layer
depths (`ViewStore.layer_depths`) and level shapes (``[0, 0, 0]`` where a level is not
stored); whole axis planes of every stored level on all three axes (first, middle, last
index and both sides of every chunk boundary) as predictor-undone codes in ``[i][j][k]``
order (`ViewStore.codes`) at every frame; physical values (`ViewStore.read`, float32) of
the middle planes at the first frame; peak planes. Also the surface frames, grid 0's Vs
planes (float16 bits) when the store has material, the rupture products
(`ViewStore.rupture`) and `ViewStore.locate_depth` over a sweep covering every interface.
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


def grid_expect(vs: ViewStore, meta, frames: list[int]) -> dict:
    """One grid's shapes, planes, decoded planes and peak planes."""
    n = meta.position
    first = meta.volume_finest_level
    slab_nk = vs.level0_layers(n) if first > 0 else 0
    grid: dict = {
        "shape": list(meta.shape),
        "volume_finest_level": first,
        "level0_nk": slab_nk if first > 0 else meta.shape[2],
        "depth_top_m": meta.depth_top_m,
        "depth_bottom_m": meta.depth_bottom_m,
        "layer_depth_m": vs.layer_depths(n).tolist(),
        "levels": [],
        "planes": [],
        "decoded": [],
        "peak_planes": [],
    }
    for level in range(vs.grid_layout(n).levels):
        if level < first and not (level == 0 and slab_nk):
            grid["levels"].append([0, 0, 0])
            continue
        path = fmt.GRIDS_VOLUME.format(grid=n, level=level)
        shape = vs.level_shape(level, n)
        grid["levels"].append(list(shape))
        chunks = vs._dataset(path)[0].chunks[1:]
        for axis in range(3):
            for index in plane_indices(shape[axis], chunks[axis]):
                for frame in frames:
                    codes = vs.codes(path, (frame, *slab(index, axis)))
                    grid["planes"].append(
                        {
                            "level": level,
                            "axis": axis,
                            "index": index,
                            "frame": frame,
                            "codes": np.asarray(codes).ravel().tolist(),
                        }
                    )
            index = shape[axis] // 2
            values = vs.read(path, (frames[0], *slab(index, axis)))
            grid["decoded"].append(
                {
                    "level": level,
                    "axis": axis,
                    "index": index,
                    "frame": frames[0],
                    "values": values.astype(np.float32).ravel().tolist(),
                }
            )
    peak = fmt.GRIDS_PEAK.format(grid=n)
    for axis in range(3):
        size = vs._dataset(peak)[0].shape[axis]
        for index in sorted({0, size // 2, size - 1}):
            codes = vs.codes(peak, slab(index, axis))
            grid["peak_planes"].append(
                {"axis": axis, "index": index, "codes": np.asarray(codes).ravel().tolist()}
            )
    return grid


def material_expect(vs: ViewStore) -> tuple[list | None, list | None]:
    """Grid 0's Vs planes and the surface Vs, as float16 bits; `None` without material."""
    file = vs._file()
    if fmt.MATERIAL_VS_SURFACE_CODE not in file:
        return None, None
    surface = vs.surface_vs()
    assert surface is not None
    surface_bits = surface.astype(np.float16).view(np.uint16).ravel().tolist()
    meta = vs.grids[0]
    first = meta.volume_finest_level
    slab_nk = vs.level0_layers(0) if first > 0 else 0
    planes = []
    for level in ([0] if slab_nk else []) + list(range(first, vs.layout.levels)):
        path = fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=level)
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
            planes.append(
                {
                    "level": level,
                    "axis": axis,
                    "index": index,
                    "f16_bits": data[tuple(slab(index, axis))].ravel().tolist(),
                }
            )
    return planes, surface_bits


def rupture_expect(vs: ViewStore) -> dict | None:
    """The rupture products, or `None`."""
    rupture = vs.rupture()
    if rupture is None:
        return None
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
    return {
        "segments": segments,
        "slip_time_s": np.asarray(rupture.slip_time_s).tolist(),
        "slip_max_m": rupture.slip_max_m,
        "hypocentre_km": np.asarray(rupture.hypocentre_km).tolist(),
        "moment_time_s": np.asarray(rupture.moment_time_s).tolist(),
        "moment_rate": np.asarray(rupture.moment_rate).tolist(),
        "m0_nm": rupture.m0_nm,
    }


def main() -> None:
    """Write the expectations of the store named on the command line."""
    store, out, frames_arg = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    frames = [int(f) for f in frames_arg.split(",")]
    vs = ViewStore(store)
    result: dict = {"vref": vs.vref, "vclip": vs.vclip, "decades": float(vs.decades)}
    result["surfaces"] = [
        {
            "level": level,
            "frame": frame,
            "codes": vs.surface_codes(slice(frame, frame + 1), level)[0].ravel().tolist(),
        }
        for level in range(vs.layout.levels)
        for frame in frames
    ]
    result["grids"] = [grid_expect(vs, meta, frames) for meta in vs.grids]
    result["material"], result["surface_vs_f16_bits"] = material_expect(vs)
    result["rupture"] = rupture_expect(vs)
    bottom = vs.grids[-1].depth_bottom_m
    result["locate"] = []
    for z in np.linspace(-200.0, bottom + 200.0, 97).tolist() + [
        g.depth_top_m + d for g in vs.grids[1:] for d in (-1e-3, 0.0, 1e-3)
    ]:
        g, k = vs.locate_depth(z)
        result["locate"].append({"z_m": z, "grid": g, "k": k})
    out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
