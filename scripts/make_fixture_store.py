"""Write (or ``--check``) the two fixture stores and their JSON sidecars.

Both are ``prepare``'s output with the converter's defaults, except a small
pyramid bound so the tiny grids have more than one level:

- ``fake_single``: the one-grid fake SW4 case of `fake_sw4.write_fake_case`
  (40 x 36 x 20 nodes at 200 m, 61 frames) with the fake two-segment rupture
  of `fake_rupture`, the default 3000 m slab (16 of 20 layers at level 0) and
  a tiny synthetic ``/context`` group;
- ``fake_multigrid``: `fake_sw4.write_fake_allgrids_case`, a curvilinear
  200 m top grid over a hill above Cartesian 400 m and 800 m grids with other
  lateral windows (8 frames), with a 600 m slab so level 0 is partial.

Each sidecar holds what a reader in any language must get back:

- ``grids``: every ``/grids/{n}`` group's attributes (``level0_nk`` among them);
- ``points``: decoded codes (codec undone, bin indices mapped back) and
  their magnitudes at points of every coded dataset of every grid (volume
  levels, peaks, Vs codes) and of the surface pyramid and surface peak;
- ``slab_points``: per grid with a slab, the codes on both sides of the slab
  boundary (level 0's last layer and the finest volume level's layer below);
- ``interface_points``: codes at the same (x, y) on both sides of each grid
  interface (the upper grid's last layer and the lower grid's first);
- ``depth_to_grid``: ``ViewStore.locate_depth`` around each interface;
- ``chunk_rows``: chunk-table rows (offset, size) of one frame of every
  stored volume level of every grid, with the HDF5 chunk coordinates;
- ``context``: the synthetic ``/context`` group as a reader must decode it;
- ``moment_rate``: the first values and the peak of the one moment-rate curve.

Run from the repository root with the project environment::

    uv run python scripts/make_fixture_store.py            # write
    uv run python scripts/make_fixture_store.py --check    # regenerate and compare
    uv run python scripts/make_fixture_store.py --only fake_multigrid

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
SINGLE, MULTIGRID = "fake_single", "fake_multigrid"
FIXTURES = (SINGLE, MULTIGRID)
"""Fixture names: store ``NAME.svs.h5``, sidecar ``NAME.expected.json``."""
PYRAMID_MAX_VALUES = {SINGLE: 8000, MULTIGRID: 1000}
"""Pyramid bound of each fixture, so its tiny grids get two or more levels."""
MULTIGRID_SLAB_M = 600.0
"""Slab depth of the three-grid fixture (its top grid is 1200 m deep)."""
CHUNK_FRAME = {SINGLE: 30, MULTIGRID: 3}
"""Frame of the chunk-table rows."""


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
) -> dict[str, object]:
    """One decoded code of a coded or Vs-code dataset."""
    selection = ([] if frame is None else [frame]) + [int(v) for v in index]
    code = int(view.codes(path, selection))
    point: dict[str, object] = {
        "dataset": path,
        "frame": frame,
        "index": [int(v) for v in index],
        "code": code,
    }
    if "/material/" not in path:
        point["value_m_s"] = float(
            fmt.expand(np.uint8(code), view.vref, view.vclip, view.decades)
        )
    return point


def _points(view: ViewStore, frame: int) -> list[dict[str, object]]:
    """Points of every coded and Vs-code dataset, surfaces included."""
    points: list[dict[str, object]] = []
    for level in range(view.layout.levels):
        path = fmt.SURFACE.format(level=level, field="mag")
        _, ni, nj = view._dataset(path)[0].shape
        points += [
            _point(view, path, frame, (ni // 3, nj // 2)),
            _point(view, path, 5, (0, 0)),
        ]
    ni, nj = view._dataset(fmt.SURFACE_PEAK.format(field="mag"))[0].shape
    points.append(_point(view, fmt.SURFACE_PEAK.format(field="mag"), None, (7, nj - 6)))
    with h5py.File(view.path, "r") as file:
        material = (
            [fmt.MATERIAL_VS_SURFACE_CODE]
            if fmt.MATERIAL_VS_SURFACE_CODE in file
            else []
        )
        for meta in view.grids:
            group = file[fmt.GRIDS_GROUP.format(grid=meta.position)]
            material += sorted(
                f"{group.name}/material/{name}/vs_code"
                for name in group.get("material", {})
            )
    for path in material:
        shape = view._dataset(path)[0].shape
        points += [
            _point(view, path, None, tuple(n // 2 for n in shape)),
            _point(view, path, None, tuple(0 for _ in shape)),
        ]
    for path in view.coded_paths():
        if not path.startswith("/grids/"):
            continue
        shape = view._dataset(path)[0].shape
        if "/vol" in path:
            ni, nj, nk = shape[1:]
            codes = view.codes(path, [frame, slice(None), slice(None), slice(None)])
            strongest = np.unravel_index(int(np.argmax(codes)), codes.shape)
            for index in (
                tuple(int(v) for v in strongest),
                (0, 0, 0),
                (ni // 2, nj // 3, nk - 1),
                (ni - 1, nj - 1, nk // 2),
            ):
                points.append(_point(view, path, frame, index))
        else:
            ni, nj, nk = shape
            points += [
                _point(view, path, None, (ni // 2, nj // 2, nk - 1)),
                _point(view, path, None, (ni // 3, nj // 3, 0)),
            ]
    return points


def _slab_points(view: ViewStore, frame: int) -> list[dict[str, object]]:
    """Codes on both sides of each grid's slab boundary, at one (i, j)."""
    out = []
    for meta in view.grids:
        if not meta.level0_nk:
            continue
        level = meta.volume_finest_level
        f = meta.layout.factors[level]
        i, j = meta.shape[0] // 2, meta.shape[1] // 3
        out.append(
            {
                "grid": meta.position,
                "level0_nk": meta.level0_nk,
                "level0_last": _point(
                    view,
                    fmt.GRIDS_VOLUME.format(grid=meta.position, level=0, field="mag"),
                    frame,
                    (i, j, meta.level0_nk - 1),
                ),
                "finest_below": _point(
                    view,
                    fmt.GRIDS_VOLUME.format(
                        grid=meta.position, level=level, field="mag"
                    ),
                    frame,
                    (i // f[0], j // f[1], meta.level0_nk // f[2]),
                ),
            }
        )
    return out


def _interface_points(view: ViewStore, frame: int) -> list[dict[str, object]]:
    """Codes at one (x, y) on both sides of each grid interface."""
    interface = []
    for upper, lower in zip(view.grids, view.grids[1:], strict=False):
        # A lateral node of the lower grid that is also a node of the upper one.
        x = lower.origin_m[0] + 4 * lower.h_m
        y = lower.origin_m[1] + 3 * lower.h_m
        iu = round((x - upper.origin_m[0]) / upper.h_m)
        ju = round((y - upper.origin_m[1]) / upper.h_m)
        lu, ll = upper.volume_finest_level, lower.volume_finest_level
        fu, fl = upper.layout.factors[lu], lower.layout.factors[ll]
        up = fmt.GRIDS_VOLUME.format(grid=upper.position, level=lu, field="mag")
        low = fmt.GRIDS_VOLUME.format(grid=lower.position, level=ll, field="mag")
        last = view.level_shape(lu, upper.position)[2] - 1
        interface.append(
            {
                "upper_grid": upper.position,
                "lower_grid": lower.position,
                "ratio": round(lower.h_m / upper.h_m),
                "xy_m": [x, y],
                "upper_last_layer": _point(
                    view, up, frame, (iu // fu[0], ju // fu[1], last)
                ),
                "lower_first_layer": _point(
                    view, low, frame, (4 // fl[0], 3 // fl[1], 0)
                ),
            }
        )
    return interface


def _depth_to_grid(view: ViewStore) -> list[dict[str, object]]:
    """`ViewStore.locate_depth` around every grid's bounds."""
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
    return depths


def _jsonable(value: object) -> object:
    """An HDF5 attribute value as JSON (non-finite floats as None)."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _grids(view: ViewStore) -> list[dict[str, object]]:
    """Every grid group's attributes."""
    with h5py.File(view.path, "r") as file:
        return [
            {
                key: _jsonable(value)
                for key, value in sorted(
                    file[fmt.GRIDS_GROUP.format(grid=meta.position)].attrs.items()
                )
            }
            for meta in view.grids
        ]


def _chunk_rows(view: ViewStore, frame: int) -> list[dict[str, object]]:
    """Chunk-table rows of `frame` of every grid's stored volume levels."""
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
                "frame": frame,
                "chunks": [list(dataset.chunks)],
                "rows": [
                    {
                        "chunk": [frame, *map(int, coord)],
                        "offset": int(table[frame, n, 0]),
                        "size": int(table[frame, n, 1]),
                    }
                    for n, coord in enumerate(coords)
                ],
            }
        )
    return rows


def _moment_rate(view: ViewStore) -> dict[str, object] | None:
    """The first values and the peak of the stored moment rate."""
    rupture = view.rupture()
    if rupture is None:
        return None
    rate, time = rupture.moment_rate, rupture.moment_time_s
    peak = int(np.argmax(rate))
    return {
        "dataset": fmt.MOMENT_RATE,
        "length": int(rate.size),
        "time_s": [float(t) for t in time[:8]],
        "rate_n_m_s": [float(v) for v in rate[:8]],
        "peak_index": peak,
        "peak_time_s": float(time[peak]),
        "peak_rate_n_m_s": float(rate[peak]),
        "m0_generator_nm": rupture.m0_nm["generator"],
        "m0_sw4_nm": rupture.m0_nm.get("sw4"),
    }


def generate(directory: Path, name: str) -> dict[str, object]:
    """Write fixture `name` into `directory` and return its sidecar."""
    store = directory / f"{name}.svs.h5"
    options = dataclasses.replace(
        pp.PrepareOptions(),
        workers=1,
        pyramid_max_values=PYRAMID_MAX_VALUES[name],
        overwrite=True,
    )
    fields = None
    if name == SINGLE:
        case = fake_sw4.write_fake_case(directory / f"case_{name}")
        fields = fake_rupture.write_fake_fields(directory / f"fields_{name}.h5").path
    else:
        case = fake_sw4.write_fake_allgrids_case(directory / f"case_{name}", zfp=True)
        options = dataclasses.replace(options, slab_depth_m=MULTIGRID_SLAB_M)
    pp.prepare(
        case.input_path, case.ssi_path, store, rupture_fields=fields, options=options
    )
    context = _synthetic_context(store) if name == SINGLE else None
    with ViewStore(store) as view, h5py.File(store, "r") as file:
        frame = int(np.argmax(view.frame_max()))
        vol = file[fmt.GRIDS_VOLUME.format(grid=0, level=1, field="mag")]
        return {
            "store": store.name,
            "generator": "scripts/make_fixture_store.py",
            "format_version": int(file.attrs[fmt.ATTR_FORMAT_VERSION]),
            "grid_count": len(view.grids),
            "interface_layer": str(file.attrs[fmt.ATTR_INTERFACE_LAYER]),
            "volume_finest_level": view.volume_finest_level,
            "vref": view.vref,
            "vclip": view.vclip,
            "decades": view.decades,
            "code_step": int(vol.attrs[fmt.ATTR_CODE_STEP]),
            "volume_codec": str(vol.attrs[fmt.ATTR_CODEC]),
            "surface_levels": view.layout.levels,
            "strongest_frame": frame,
            "grids": _grids(view),
            "points": _points(view, frame),
            "slab_points": _slab_points(view, frame),
            "interface_points": _interface_points(view, frame),
            "depth_to_grid": _depth_to_grid(view),
            "chunk_rows": _chunk_rows(view, CHUNK_FRAME[name]),
            "context": context,
            "moment_rate": _moment_rate(view),
        }


def _render(sidecar: dict[str, object]) -> str:
    """Canonical JSON text."""
    return json.dumps(sidecar, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write or check the fixtures; 1 if the check fails."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", choices=FIXTURES, action="append")
    args = parser.parse_args(argv)
    stale = False
    for name in args.only or FIXTURES:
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
