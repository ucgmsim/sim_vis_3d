#!/usr/bin/env -S uv run
"""Write a production-scale four-grid store without a production run.

The store has the dimensions of the 1 Hz production stack stored at 200 m:
grid 0 3261 x 1541 x 18 at 200 m (curvilinear, smooth
synthetic relief, volume from level 1 with the whole grid in the level-0 slab),
grid 1 1631 x 771 x 17 at 400 m (curvilinear), grid 2 1631 x 771 x 40 at 400 m
and grid 3 816 x 386 x 13 at 800 m, each with the normal pyramid
(`Layout.create`), the surface pyramid, peaks, Vs codes and chunk tables.

Content is real: each frame of each grid is the matching grid of a real store
(default ``rch_parent.svs.h5``) mirror-tiled to the target extent at the same
spacing, so the codes, their compression ratio and the decode cost per value
are those of a real run. Coarser levels are 2-node block means of the stored
values (bin indices at the source's code step), so they are display-only.
Target frames sample the source run uniformly, so the bytes per frame are
representative of a whole run. Written frame by frame through the same codecs
(`layout.predict` + zstd filter) and chunk rules, memory stays near 1-2 GB.

Run from the repository root::

    uv run scripts/make_scale_store.py --frames 60
    uv run sim-vis-3d verify .scratch/stores/scale.svs.h5
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import NDArray

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store.prepare import VOLUME_FINEST_LEVEL

GRID_SHAPES: tuple[tuple[int, int, int], ...] = (
    (3261, 1541, 18),
    (1631, 771, 17),
    (1631, 771, 40),
    (816, 386, 13),
)
"""Level-0 extents of the four production grids, top first."""


def mirror_index(n_out: int, n_src: int) -> NDArray[np.intp]:
    """Indices that mirror-tile an axis of `n_src` nodes to `n_out` nodes."""
    if n_src == 1:
        return np.zeros(n_out, dtype=np.intp)
    period = 2 * n_src - 2
    idx = np.arange(n_out) % period
    return np.where(idx >= n_src, period - idx, idx).astype(np.intp)


def tile(src: NDArray, shape: Sequence[int]) -> NDArray:
    """Mirror-tile the leading two axes of `src` to ``shape[:2]``."""
    ii = mirror_index(int(shape[0]), src.shape[0])
    jj = mirror_index(int(shape[1]), src.shape[1])
    return np.take(np.take(src, ii, axis=0), jj, axis=1)


def halve_codes(codes: NDArray[np.uint8], step: Sequence[int]) -> NDArray[np.uint8]:
    """Block mean of codes over the last ``len(step)`` axes (2 nodes per step 2)."""
    pad = (1, 1, 1)[: 3 - len(step)]
    values = codes.reshape(codes.shape + pad) if len(step) < 3 else codes
    out = lay.halve(values, tuple(step) + pad)
    out = np.rint(out).astype(np.uint8)
    return out.reshape(out.shape[: out.ndim - len(pad)]) if pad else out


def steps(factors: Sequence[Sequence[int]]) -> list[tuple[int, ...]]:
    """Per-level halving steps from cumulative factors (level 0 has none)."""
    return [
        tuple(b // a for a, b in zip(f0, f1, strict=True))
        for f0, f1 in itertools.pairwise(factors)
    ]


def read_codes(ds: h5py.Dataset, t: int | None = None) -> NDArray[np.uint8]:
    """Read one frame (or a static dataset) of a coded dataset, predictor undone
    (bin indices at the dataset's code step)."""
    stored = ds[t] if t is not None else ds[()]
    chunk = ds.chunks[1:] if t is not None else ds.chunks
    codec = str(ds.attrs[fmt.ATTR_CODEC])
    return lay.unpredict(np.asarray(stored), chunk, codec)


def create_coded(
    out: h5py.File,
    path: str,
    shape: Sequence[int],
    rule: Sequence[int],
    attrs: dict,
) -> h5py.Dataset:
    """Create a coded dataset with `prepare`'s chunking, filter and attributes."""
    ds = out.create_dataset(path, **lay.coded_kwargs(shape, rule))
    for key, value in attrs.items():
        ds.attrs[key] = value
    return ds


def write_coded(ds: h5py.Dataset, codes: NDArray[np.uint8], t: int | None) -> None:
    """Apply the dataset's predictor per chunk and write one frame (or all)."""
    chunk = ds.chunks[1:] if t is not None else ds.chunks
    codec = str(ds.attrs[fmt.ATTR_CODEC])
    stored = lay.predict(codes, chunk, codec)
    if t is None:
        ds[()] = stored
    else:
        ds[t] = stored


def copy_attrs(src: h5py.AttributeManager, dst: h5py.AttributeManager) -> None:
    """Copy every attribute."""
    for key, value in src.items():
        dst[key] = value


def relief(ni: int, nj: int, h_m: float) -> NDArray[np.float32]:
    """Smooth synthetic topography (m): a few long-wavelength ridges, 0-2400 m."""
    x = np.arange(ni, dtype=np.float64)[:, None] * h_m
    y = np.arange(nj, dtype=np.float64)[None, :] * h_m
    e = (
        600.0
        + 500.0 * np.sin(2 * np.pi * x / 180e3) * np.cos(2 * np.pi * y / 120e3)
        + 300.0 * np.sin(2 * np.pi * (x + 0.6 * y) / 70e3)
        + 120.0 * np.cos(2 * np.pi * (0.3 * x - y) / 23e3)
    )
    return np.clip(e, 0.0, None).astype(np.float32)


def grid_layout(g: int, shape: Sequence[int], top_level: int) -> lay.Layout:
    """The `Layout` `prepare` would choose for grid `g`."""
    if g == 0:
        return lay.Layout.create("default", shape, volume_finest_level=top_level)
    m = round(math.log2(GRID_SHAPES[0][0] / shape[0]))
    n = max(0, top_level - m)
    return lay.Layout.create("default", shape, volume_finest_level=n, force_levels=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the store; print sizes and the projected 1500-frame size."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source", type=Path, default=Path(".scratch/stores/rch_parent.svs.h5")
    )
    parser.add_argument(
        "--out", type=Path, default=Path(".scratch/stores/scale.svs.h5")
    )
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--no-rupture", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    tmp = args.out.with_name(args.out.name + ".tmp")
    nt = int(args.frames)
    with h5py.File(args.source, "r") as src, h5py.File(tmp, "w") as out:
        if int(src.attrs["grid_count"]) != len(GRID_SHAPES):
            raise SystemExit(f"{args.source} must be a four-grid store.")
        nt_src = int(src["time/frame_s"].shape[0])
        frame_map = np.rint(np.linspace(0, nt_src - 1, nt)).astype(int)

        # ---- root attributes, small groups -------------------------------
        copy_attrs(src.attrs, out.attrs)
        layouts = [
            grid_layout(g, s, VOLUME_FINEST_LEVEL) for g, s in enumerate(GRID_SHAPES)
        ]
        top = layouts[0]
        out.attrs["shape"] = np.asarray(top.shape, dtype=np.int64)
        out.attrs["levels"] = np.int64(top.levels)
        out.attrs["layout"] = top.to_json()
        out.attrs["volume_finest_level"] = np.int64(top.volume_finest_level)
        out.attrs["created_by"] = "scripts/make_scale_store.py"
        out.attrs["source_ssi"] = f"synthetic: tiled from {args.source.name}"
        groups = ["display", "stats"]
        if not args.no_context and "context" in src:
            groups.append("context")
        if not args.no_rupture and "rupture" in src:
            groups.append("rupture")
        for name in groups:
            src.copy(src[name], out, name=name)
        del out["stats/frame_max"]
        out.create_dataset(
            "stats/frame_max",
            data=src["stats/frame_max"][()][frame_map],
            **lay.static_kwargs((nt,), "f4"),
        )
        out["stats/frame_max"].attrs["units"] = "m/s"
        out.create_dataset(
            "time/frame_s",
            data=src["time/frame_s"][:nt],
            **lay.static_kwargs((nt,), "f8"),
        )
        out["time/frame_s"].attrs["units"] = "s"

        # ---- grid geometry -----------------------------------------------
        ni0, nj0, _ = GRID_SHAPES[0]
        e0 = relief(ni0, nj0, 200.0)
        for name in ("layer_depth_m", "layer_weight"):
            src.copy(src[f"grid/{name}"], out, name=f"grid/{name}")
        out.create_dataset(
            "grid/surface_elevation_m", data=e0, **lay.static_kwargs(e0.shape, "f4")
        )
        out["grid/surface_elevation_m"].attrs["units"] = "m"

        coded_attr_src = src["surface0/mag"].attrs
        vref = float(coded_attr_src[fmt.ATTR_VREF])
        vclip = float(coded_attr_src[fmt.ATTR_VCLIP])
        decades = float(coded_attr_src[fmt.ATTR_DECADES])

        def attrs_for(codec: str, factors: Sequence[int], step: int = 1) -> dict:
            return lay.coded_attrs(vref, vclip, codec, factors, decades, step)

        vol_attrs = src["grids/0/vol0/mag"].attrs
        vol_codec = str(vol_attrs[fmt.ATTR_CODEC])
        code_step = int(vol_attrs["code_step"])
        surf_codec = str(src["surface0/mag"].attrs[fmt.ATTR_CODEC])
        peak_codec = str(src["grids/0/peak/mag"].attrs[fmt.ATTR_CODEC])

        # Per grid: datasets to fill per frame, as (level, dataset).
        frame_sets: list[list[tuple[int, h5py.Dataset]]] = []
        for g, (shape, layout) in enumerate(zip(GRID_SHAPES, layouts, strict=True)):
            sg = src[f"grids/{g}"]
            og = out.create_group(f"grids/{g}")
            copy_attrs(sg.attrs, og.attrs)
            og.attrs["shape"] = np.asarray(shape, dtype=np.int64)
            og.attrs["levels"] = np.int64(layout.levels)
            og.attrs["layout"] = layout.to_json()
            og.attrs["volume_finest_level"] = np.int64(layout.volume_finest_level)
            if "level0_nk" in og.attrs:
                og.attrs["level0_nk"] = np.int64(layout.level0_nk)
            if "grid" in sg:
                for name in ("layer_depth_m", "layer_weight"):
                    if name in sg["grid"]:
                        sg.copy(sg[f"grid/{name}"], og, name=f"grid/{name}")
                if "surface_elevation_m" in sg["grid"]:
                    se = sg["grid/surface_elevation_m"][()]
                    e1 = e0[::2, ::2][: shape[0], : shape[1]]
                    e1 = (float(se.mean()) + 0.628 * (e1 - e0.mean())).astype("f4")
                    og.create_dataset(
                        "grid/surface_elevation_m",
                        data=e1,
                        **lay.static_kwargs(e1.shape, "f4"),
                    )
                    og["grid/surface_elevation_m"].attrs["units"] = "m"
            src_vs = min(
                (k for k in sg["material"] if k.startswith("vol")),
                key=lambda k: int(k[3:]),
            )
            sds = sg[f"material/{src_vs}/vs_code"]
            vs_levels = {0: tile(read_codes(sds), layout.shape)}
            for lvl, step in enumerate(steps(layout.factors), start=1):
                vs_levels[lvl] = halve_codes(vs_levels[lvl - 1], step)
            n = layout.volume_finest_level
            has_slab = g == 0 and n > 0 and "vol0" in sg
            levels = [
                lvl
                for lvl in range(layout.levels)
                if lvl >= n or (lvl == 0 and has_slab)
            ]
            sets = []
            for lvl in levels:
                vs = layout.volume_shape(lvl)
                ds = create_coded(
                    out,
                    f"grids/{g}/vol{lvl}/mag",
                    (nt, *vs),
                    fmt.VOLUME_CHUNK,
                    attrs_for(vol_codec, layout.factors[lvl], code_step),
                )
                sets.append((lvl, ds))
                # Vs codes: the source's finest level tiled, then block means.
                vsc = vs_levels[lvl][:, :, : vs[2]]
                vds = create_coded(
                    out, f"grids/{g}/material/vol{lvl}/vs_code", vs, fmt.PEAK_CHUNK, {}
                )
                copy_attrs(sds.attrs, vds.attrs)
                write_coded(vds, vsc, None)
            frame_sets.append(sets)
            # Peaks: tile the source's.
            for name, level in (("mag", n), ("mag_level0", 0)):
                if f"peak/{name}" not in sg or (name == "mag_level0" and not has_slab):
                    continue
                pds_src = sg[f"peak/{name}"]
                ps = (
                    layout.volume_shape(level)
                    if name == "mag"
                    else layout.volume_shape(0)
                )
                pds = create_coded(
                    out,
                    f"grids/{g}/peak/{name}",
                    ps,
                    fmt.PEAK_CHUNK,
                    attrs_for(peak_codec, layout.factors[level]),
                )
                write_coded(pds, tile(read_codes(pds_src), ps), None)

        # Surfaces (grid 0's pyramid) and static surface datasets.
        surf_sets: list[tuple[int, h5py.Dataset]] = []
        for lvl in range(top.levels):
            ss = top.volume_shape(lvl)[:2]
            surf_sets.append(
                (
                    lvl,
                    create_coded(
                        out,
                        f"surface{lvl}/mag",
                        (nt, *ss),
                        fmt.SURFACE_CHUNK,
                        attrs_for(surf_codec, top.factors[lvl], code_step),
                    ),
                )
            )
        for path in ("peak/surface_mag", "material/surface_vs_code"):
            sds = src[path]
            ds = create_coded(out, path, (ni0, nj0), fmt.SURFACE_PEAK_CHUNK, {})
            copy_attrs(sds.attrs, ds.attrs)
            write_coded(ds, tile(read_codes(sds), (ni0, nj0)), None)

        # ---- frames ---------------------------------------------------------
        for t, ts in enumerate(frame_map):
            tf = time.perf_counter()
            for g, sets in enumerate(frame_sets):
                layout = layouts[g]
                codes = tile(
                    read_codes(src[f"grids/{g}/vol0/mag"], int(ts)), layout.shape
                )
                level_codes = {0: codes}
                for lvl, step in enumerate(steps(layout.factors), start=1):
                    level_codes[lvl] = halve_codes(level_codes[lvl - 1], step)
                for lvl, ds in sets:
                    write_coded(ds, level_codes[lvl][:, :, : ds.shape[3]], t)
                del codes, level_codes
            scodes = tile(read_codes(src["surface0/mag"], int(ts)), (ni0, nj0))
            for lvl, ds in surf_sets:
                if lvl > 0:
                    step = steps(top.factors)[lvl - 1]
                    scodes = halve_codes(scodes, step[:2])
                write_coded(ds, scodes, t)
            print(
                f"frame {t + 1}/{nt} (source {ts}) {time.perf_counter() - tf:.1f} s",
                flush=True,
            )

        # ---- chunk tables -------------------------------------------------------
        todo: list[tuple[h5py.Dataset, NDArray[np.uint64]]] = []

        def tables(name: str, obj: object) -> None:
            if not (isinstance(obj, h5py.Dataset) and obj.dtype == np.uint8):
                return
            if not name.startswith(("grids/", "surface", "peak/")) or "vs_code" in name:
                return
            time_axis = (
                obj.ndim in (3, 4) and obj.shape[0] == nt and "/peak/" not in obj.name
            )
            time_axis = time_axis and not obj.name.startswith("/peak/")
            todo.append((obj, lay.build_chunk_table(obj, time_axis=time_axis)))

        out.visititems(tables)
        for obj, table in todo:
            ds = out.create_dataset(lay.chunk_table_path(obj.name), data=table)
            ds.attrs["units"] = "B"
        timed = [(o, t) for o, t in todo if t.shape[0] == nt and nt > 1]
        coded = sum(int(t[..., 1].sum()) for _, t in timed)
        raw = sum(math.prod(o.shape) for o, _ in timed)
        out.attrs["compression_ratio"] = float(raw / max(coded, 1))

    tmp.replace(args.out)
    size = args.out.stat().st_size
    per_frame = coded / nt
    static = size - coded
    summary = {
        "out": str(args.out),
        "frames": nt,
        "grid_shapes": GRID_SHAPES,
        "levels": [lo.levels for lo in layouts],
        "file_bytes": size,
        "coded_frame_bytes_per_frame": per_frame,
        "static_bytes": static,
        "values_per_frame": raw / nt,
        "compression_ratio": raw / max(coded, 1),
        "projected_1500_frames_bytes": static + 1500 * per_frame,
        "seconds": time.perf_counter() - t0,
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
