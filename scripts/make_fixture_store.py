"""Write (or ``--check``) the fixture stores and their JSON sidecars.

Each store is ``prepare``'s output on the fake SW4 case of ``tests/fake_sw4``
with the fake two-segment rupture of ``tests/fake_rupture``, with a pyramid
bound of 8000 values so the 40 x 36 x 20 grid has two levels:
``fake_v2.svs.h5`` in the §31 form (volume, peak and Vs codes from level 1, no
slab), ``fake_v2_full.svs.h5`` in the older full form (``volume_finest_level``
0: volume from level 0, float material) and ``fake_v2_slab.svs.h5`` in the
current default form (§31 plus the level-0 slab of DESIGN.md §32.3 down to
3000 m, so ``/vol0/mag``, ``/material/vol0/vs_code`` and ``/peak/mag_level0``
hold 16 of the grid's 20 layers), kept so readers are tested on all three. ``fake_v3_multigrid.svs.h5`` is the format-3
multi-grid store (DESIGN.md §32) of `fake_sw4.write_fake_allgrids_case`: a
curvilinear 200 m top grid over a hill (slab 600 m, so level 0 is partial),
Cartesian 400 m and 800 m grids below with different lateral windows, 8
frames. The sidecar
holds what a reader in any language must get back:

- ``points``: decoded codes (the predictor undone) and their magnitudes at a
  dozen (dataset, frame, i, j, k) points;
- ``chunk_rows``: chunk-table rows (offset, size) of one frame at levels 0
  and 1, and the HDF5 chunk coordinates they belong to;
- ``context``: the tiny synthetic ``/context`` group (three places, a coast
  line, a closed lake ring and a named basin piece) as a reader must decode it:
  names (UTF-8 blob + offsets), kinds, ranks, sources, positions and vertices.

The multi-grid sidecar adds ``grids`` (every grid's group attributes),
``interface_points`` (codes at the same (x, y) on both sides of each interface:
the upper grid's last layer and the lower grid's first) and ``depth_to_grid``
(``ViewStore.locate_depth`` around each interface).

Run from the repository root with the project environment::

    uv run python scripts/make_fixture_store.py            # write
    uv run python scripts/make_fixture_store.py --check    # regenerate and compare
    uv run python scripts/make_fixture_store.py --only fake_v3_multigrid

The store's bytes are not reproducible (``created_utc`` and absolute source
paths are attributes), so ``--check`` compares the sidecar's content only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

import fake_rupture
import fake_sw4

from sim_vis_3d import context as ctx
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.viewstore import ViewStore

OUT = REPO / "testdata" / "stores"
VARIANTS = {
    "fake_v2": 1,
    "fake_v2_full": 0,
    "fake_v2_slab": 1,
    "fake_v2_step3": 1,
    "fake_v3_multigrid": 1,
}
"""Fixture name (store ``NAME.svs.h5``, sidecar ``NAME.expected.json``) to its
``volume_finest_level``."""
MULTIGRID = "fake_v3_multigrid"
MULTIGRID_SLAB_M = 600.0
SLAB_M = {"fake_v2_slab": 3000.0, "fake_v2_step3": 3000.0}
"""Slab depth of the single-grid fixtures (0, the §31 layout, for the others)."""
CODEC_OPTIONS: dict[str, dict[str, object]] = {
    "fake_v2_full": {
        "volume_codec": fmt.CODEC_KDIFF_ZSTD,
        "surface_codec": fmt.CODEC_ZSTD,
    },
    "fake_v2_step3": {"code_step": 3},
}
"""Codec options (DESIGN.md §34): ``fake_v2_full`` keeps the legacy codecs,
``fake_v2_step3`` is ``fake_v2_slab`` at code step 3; the rest use the default
codecs at an explicit code step 1 (lossless codes, not the converter's default 3),
so the Rust sidecar tests stay byte-stable."""
CHUNK_FRAME = 30


def _points(view: ViewStore) -> list[dict[str, object]]:
    """A dozen points spread over levels, surfaces and peaks."""
    frame = int(np.argmax(view.frame_max()))
    picks: list[tuple[str, int | None, tuple[int, ...]]] = []
    stored = view.coded_paths()
    for level in range(view.layout.levels):
        ni, nj, nk = view.level_shape(level)
        surface = fmt.SURFACE.format(level=level, field="mag")
        picks.append((surface, frame, (ni // 3, nj // 2)))
        if fmt.VOLUME.format(level=level, field="mag") not in stored:
            continue
        path = fmt.VOLUME.format(level=level, field="mag")
        codes = view.volume_codes(frame, level)
        strongest = np.unravel_index(int(np.argmax(codes)), codes.shape)
        picks += [
            (path, frame, tuple(int(v) for v in strongest)),
            (path, frame, (ni // 2, nj // 3, nk - 1)),
            (path, 5, (0, 0, 0)),
            (path, frame // 2, (ni - 1, nj - 1, nk // 2)),
        ]
    peak = fmt.PEAK.format(field="mag")
    pi, pj, _ = view._dataset(peak)[0].shape
    picks.append((peak, None, (pi // 2, pj // 2, 3)))
    if view.slab_nk:
        picks.append(
            (fmt.PEAK_LEVEL0.format(field="mag"), None, (9, 11, view.slab_nk - 1))
        )
    picks.append((fmt.SURFACE_PEAK.format(field="mag"), None, (7, 30)))
    points: list[dict[str, object]] = []
    for path, t, index in picks:
        selection = ([] if t is None else [t]) + list(index)
        code = int(view.codes(path, selection))
        points.append(
            {
                "dataset": path,
                "frame": t,
                "index": list(index),
                "code": code,
                "value_m_s": float(fmt.expand(np.uint8(code), view.vref, view.vclip)),
            }
        )
    return points


def _chunk_rows(view: ViewStore) -> list[dict[str, object]]:
    """Chunk-table rows of `CHUNK_FRAME` at every stored volume level."""
    rows: list[dict[str, object]] = []
    for path in view.coded_paths():
        if not path.endswith("/mag") or "/vol" not in path:
            continue
        dataset, _ = view._dataset(path)
        assert dataset.chunks is not None
        coords = lay.chunk_offsets(dataset.shape[1:], dataset.chunks[1:])
        table = view.chunk_table(path)
        rows.append(
            {
                "dataset": path,
                "table": lay.chunk_table_path(path),
                "frame": CHUNK_FRAME,
                "chunks": [list(dataset.chunks)],
                "rows": [
                    {
                        "chunk": [CHUNK_FRAME, *map(int, coord)],
                        "offset": int(table[CHUNK_FRAME, n, 0]),
                        "size": int(table[CHUNK_FRAME, n, 1]),
                    }
                    for n, coord in enumerate(coords)
                ],
            }
        )
    return rows


def _synthetic_context(store: Path) -> dict[str, object]:
    """Write a small fixed context into the store; return what it holds."""
    with h5py.File(store, "r") as file:
        frame = ctx.StoreFrame.from_file(file)
    xmin, xmax, ymin, ymax = frame.extent_km

    def at(u: float, v: float) -> list[float]:
        """World km at fractions (u, v) of the extent, rounded to 1 m."""
        return [round(xmin + u * (xmax - xmin), 3), round(ymin + v * (ymax - ymin), 3)]

    places = ctx.Places(
        names=["Wānaka", "Glenorchy", "WKZ"],
        kind=np.array([0, 0, 1], np.uint8),
        xy_km=np.array([at(0.5, 0.5), at(0.25, 0.75), at(0.8, 0.2)]),
        rank=np.array([0, 1, 0], np.uint32),
        source=np.array([0, 0, 1], np.uint8),
    )
    places.elevation_m = frame.elevation_at(places.xy_km)
    lines = {"coast": ctx.Lines(), "lake": ctx.Lines(), "basin": ctx.Lines()}
    lines["coast"].add(np.array([at(0, 0.1), at(0.5, 0.15), at(1, 0.1)]), False, "", 2)
    ring = np.array(
        [at(0.4, 0.4), at(0.6, 0.4), at(0.6, 0.6), at(0.4, 0.6), at(0.4, 0.4)]
    )
    lines["lake"].add(ring, True, "Lake Wānaka", 3)
    lines["basin"].add(
        np.array([at(0, 0.3), at(0.7, 0.3), at(0.7, 1.0)]), False, "Wanaka", 6
    )
    sources = json.loads((ctx.DEFAULT_CONTEXT_DIR / "sources.json").read_text())
    context = ctx.Context(
        places=places,
        lines=lines,
        sources=sources["sources"],
        attribution=sources["attribution"],
        place_margin_km=ctx.DEFAULT_PLACE_MARGIN_KM,
        tolerance_km=0.5 * frame.h_m / 1000.0,
    )
    with h5py.File(store, "r+") as file:
        ctx.write_context(file, context)
    return {
        "places": [
            {
                "name": name,
                "kind": fmt.CONTEXT_PLACE_KINDS[int(kind)],
                "kind_code": int(kind),
                "rank": int(rank),
                "source": int(source),
                "xy_km": [float(v) for v in np.asarray(xy, np.float32)],
                "elevation_m": float(elevation),
            }
            for name, kind, rank, source, xy, elevation in zip(
                places.names,
                places.kind,
                places.rank,
                places.source,
                places.xy_km,
                places.elevation_m,
                strict=True,
            )
        ],
        "lines": {
            kind: [
                {
                    "name": name,
                    "closed": closed,
                    "source": source,
                    "vertices_km": [
                        [float(v) for v in np.asarray(p, np.float32)] for p in xy
                    ],
                }
                for xy, closed, name, source in zip(
                    line.features, line.closed, line.names, line.source, strict=True
                )
            ]
            for kind, line in lines.items()
        },
        "source_keys": [s["key"] for s in context.sources],
    }


def _point(
    view: ViewStore, path: str, frame: int | None, index: tuple[int, ...]
) -> dict:
    """One decoded code of a coded dataset."""
    selection = ([] if frame is None else [frame]) + list(index)
    code = int(view.codes(path, selection))
    return {
        "dataset": path,
        "frame": frame,
        "index": [int(v) for v in index],
        "code": code,
        "value_m_s": float(
            fmt.expand(np.uint8(code), view.vref, view.vclip, view.decades)
        ),
    }


def _multigrid_sidecar(view: ViewStore, store: Path) -> dict[str, object]:
    """Grids, points in every grid, interface points and the depth map."""
    frame = int(np.argmax(view.frame_max()))
    points: list[dict[str, object]] = []
    for meta in view.grids:
        for path in view.coded_paths():
            if not path.startswith(f"/grids/{meta.position}/"):
                continue
            dataset, _ = view._dataset(path)
            shape = dataset.shape
            if path.endswith(("/mag", "mag_level0")) and "/vol" in path:
                ni, nj, nk = shape[1:]
                for index in (
                    (0, 0, 0),
                    (ni // 2, nj // 3, nk - 1),
                    (ni - 1, nj - 1, nk // 2),
                ):
                    points.append(_point(view, path, frame, index))
            else:
                ni, nj, nk = shape
                points.append(_point(view, path, None, (ni // 2, nj // 2, nk - 1)))
    interface = []
    for upper, lower in zip(view.grids, view.grids[1:], strict=False):
        ratio = round(lower.h_m / upper.h_m)
        # A lateral node of the lower grid that is also a node of the upper one.
        x = lower.origin_m[0] + 4 * lower.h_m
        y = lower.origin_m[1] + 3 * lower.h_m
        iu = round((x - upper.origin_m[0]) / upper.h_m)
        ju = round((y - upper.origin_m[1]) / upper.h_m)
        lu = upper.volume_finest_level
        fu = upper.layout.factors[lu]
        ll = lower.volume_finest_level
        fl = lower.layout.factors[ll]
        up = fmt.GRIDS_VOLUME.format(grid=upper.position, level=lu, field="mag")
        low = fmt.GRIDS_VOLUME.format(grid=lower.position, level=ll, field="mag")
        interface.append(
            {
                "upper_grid": upper.position,
                "lower_grid": lower.position,
                "ratio": ratio,
                "xy_m": [x, y],
                "upper_last_layer": _point(
                    view,
                    up,
                    frame,
                    (
                        iu // fu[0],
                        ju // fu[1],
                        view.level_shape(lu, upper.position)[2] - 1,
                    ),
                ),
                "lower_first_layer": _point(
                    view, low, frame, (4 // fl[0], 3 // fl[1], 0)
                ),
            }
        )
    depths = []
    for meta in view.grids:
        for z in (
            meta.depth_top_m - 1.0,
            meta.depth_top_m,
            meta.depth_top_m + 1.0,
            meta.depth_bottom_m,
        ):
            grid, k = view.locate_depth(z)
            depths.append({"z_m": z, "grid": grid, "k": k})
    with h5py.File(store, "r") as file:
        grids = []
        for meta in view.grids:
            attrs = file[fmt.GRIDS_GROUP.format(grid=meta.position)].attrs
            record = {}
            for key in sorted(attrs):
                value = attrs[key]
                if isinstance(value, np.ndarray):
                    value = value.tolist()
                elif isinstance(value, np.generic):
                    value = value.item()
                if isinstance(value, float) and not np.isfinite(value):
                    value = None
                record[key] = value
            grids.append(record)
    return {
        "grids": grids,
        "points": points,
        "interface_points": interface,
        "depth_to_grid": depths,
        "chunk_rows": _grid_chunk_rows(view),
    }


def _grid_chunk_rows(view: ViewStore) -> list[dict[str, object]]:
    """Chunk-table rows of frame 3 of every grid's stored volume levels."""
    rows: list[dict[str, object]] = []
    for path in view.coded_paths():
        if not path.startswith("/grids/") or "/vol" not in path:
            continue
        dataset, _ = view._dataset(path)
        assert dataset.chunks is not None
        coords = lay.chunk_offsets(dataset.shape[1:], dataset.chunks[1:])
        table = view.chunk_table(path)
        rows.append(
            {
                "dataset": path,
                "table": lay.chunk_table_path(path),
                "frame": 3,
                "chunks": [list(dataset.chunks)],
                "rows": [
                    {
                        "chunk": [3, *map(int, coord)],
                        "offset": int(table[3, n, 0]),
                        "size": int(table[3, n, 1]),
                    }
                    for n, coord in enumerate(coords)
                ],
            }
        )
    return rows


def generate_multigrid(directory: Path, name: str) -> dict[str, object]:
    """Write the multi-grid fixture into `directory` and return its sidecar."""
    case = fake_sw4.write_fake_allgrids_case(directory / f"case_{name}", zfp=True)
    store = directory / f"{name}.svs.h5"
    pp.prepare(
        case.input_path,
        case.ssi_path,
        store,
        options=dataclasses.replace(
            pp.PrepareOptions(),
            workers=1,
            quantity_check_tail_s=1e6,
            pyramid_max_values=1000,
            volume_finest_level=VARIANTS[name],
            slab_depth_m=MULTIGRID_SLAB_M,
            code_step=1,
            overwrite=True,
        ),
    )
    with ViewStore(store) as view, h5py.File(store, "r") as file:
        return {
            "store": store.name,
            "format_version": int(file.attrs[fmt.ATTR_FORMAT_VERSION]),
            "generator": "scripts/make_fixture_store.py",
            "grid_count": len(view.grids),
            "interface_layer": str(file.attrs[fmt.ATTR_INTERFACE_LAYER]),
            "vref": view.vref,
            "vclip": view.vclip,
            "decades": view.decades,
            "surface_levels": view.layout.levels,
            **_multigrid_sidecar(view, store),
        }


def generate(directory: Path, name: str) -> dict[str, object]:
    """Write fixture `name` into `directory` and return its sidecar."""
    if name == MULTIGRID:
        return generate_multigrid(directory, name)
    case = fake_sw4.write_fake_case(directory / f"case_{name}")
    fields = fake_rupture.write_fake_fields(directory / f"fields_{name}.h5")
    store = directory / f"{name}.svs.h5"
    pp.prepare(
        case.input_path,
        case.ssi_path,
        store,
        rupture_fields=fields.path,
        options=dataclasses.replace(
            pp.PrepareOptions(),
            workers=1,
            quantity_check_tail_s=0.0,
            pyramid_max_values=8000,
            volume_finest_level=VARIANTS[name],
            slab_depth_m=SLAB_M.get(name, 0.0),
            overwrite=True,
            **({"code_step": 1} | CODEC_OPTIONS.get(name, {})),  # type: ignore[arg-type]
        ),
    )
    context = _synthetic_context(store)
    with ViewStore(store) as view:
        extra = {"level0_nk": view.slab_nk} if view.slab_nk else {}
        return {
            "store": store.name,
            "format_version": fmt.FORMAT_VERSION_SINGLE_GRID,
            **extra,
            "volume_finest_level": view.volume_finest_level,
            "generator": "scripts/make_fixture_store.py",
            "vref": view.vref,
            "vclip": view.vclip,
            "levels": view.layout.levels,
            "level_shapes": [
                list(view.level_shape(L)) for L in range(view.layout.levels)
            ],
            "points": _points(view),
            "chunk_rows": _chunk_rows(view),
            "context": context,
        }


def _render(sidecar: dict[str, object]) -> str:
    """Canonical JSON text."""
    return json.dumps(sidecar, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write or check the fixture; 1 if the check fails."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", choices=list(VARIANTS), action="append")
    args = parser.parse_args(argv)
    stale = False
    for name in args.only or VARIANTS:
        store, sidecar_name = f"{name}.svs.h5", f"{name}.expected.json"
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = _render(generate(Path(tmp), name))
            if args.check:
                path = args.out / sidecar_name
                if not path.is_file() or path.read_text() != sidecar:
                    print(f"{path} is stale; rerun scripts/make_fixture_store.py.")
                    stale = True
                else:
                    print(f"{path} is up to date.")
                continue
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / store).write_bytes((Path(tmp) / store).read_bytes())
            (args.out / sidecar_name).write_text(sidecar)
        print(args.out / store, args.out / sidecar_name)
    return int(stale)


if __name__ == "__main__":
    sys.exit(main())
