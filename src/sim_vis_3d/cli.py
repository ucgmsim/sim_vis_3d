"""The ``sim-vis-3d`` command line: prepare, info, context, verify and schema.

Every command exits 0 on success and non-zero on failure (2 for bad input).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:
    import h5py

    from sim_vis_3d.store.viewstore import ViewStore

app = typer.Typer(
    name="sim-vis-3d",
    help="Scene stores for 3D viewing of SW4 simulations.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def prepare(
    sw4_input: Annotated[Path, typer.Argument(help="The SW4 input file (.in).")],
    ssi: Annotated[Path, typer.Option(help="The .ssi velocity wavefield.")],
    out: Annotated[
        Path, typer.Option("-o", "--out", help="The store to write (*.svs.h5).")
    ],
    rupture: Annotated[
        Path | None, typer.Option(help="The rupture_generator fields file.")
    ] = None,
    material_dir: Annotated[
        Path | None,
        typer.Option(
            help="Directory of the *.s/*.p/*.rho.3Dimg material volimages, when"
            " not where the SW4 input says (default: SW4's output).",
        ),
    ] = None,
    preset: Annotated[
        str,
        typer.Option(
            help="default (every frame) or small (per-node max over 0.5 s windows)."
        ),
    ] = "default",
    finest_spacing_m: Annotated[
        float,
        typer.Option(help="Finest stored spacing (m); a finer input is decimated."),
    ] = 200.0,
    slab_depth_m: Annotated[
        float,
        typer.Option(
            help="Keep the volume, peak and Vs at level 0 down to this depth (m below"
            " the free surface); 0: no slab."
        ),
    ] = 3000.0,
    code_step: Annotated[
        int,
        typer.Option(
            help="Code quantisation step of the volume and surface time series: 3"
            " (at most 1 code of error, code 0 exact) or 1 (lossless codes)."
        ),
    ] = 3,
    workers: Annotated[
        int, typer.Option(help="Worker processes (default: SLURM_CPUS_PER_TASK or 8).")
    ] = int(os.environ.get("SLURM_CPUS_PER_TASK", "8")),
    memory_gb: Annotated[
        float, typer.Option(help="Memory cap for all processes (GB).")
    ] = 8.0,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing store.")] = False,
    context: Annotated[
        bool,
        typer.Option(
            help="Add geographic context (towns, stations, coast, lakes, basins) when"
            " the data are available; a failure only warns."
        ),
    ] = True,
    context_dir: Annotated[
        Path | None,
        typer.Option(help="Directory of the context tables (default: data/context)."),
    ] = None,
) -> None:
    """Convert an SW4 run into a display store and print the report as JSON."""
    from sim_vis_3d.store.layout import Preset
    from sim_vis_3d.store.prepare import PrepareError, PrepareOptions, report_json
    from sim_vis_3d.store.prepare import prepare as run_prepare

    if preset not in {p.value for p in Preset}:
        typer.echo(
            f"error: --preset must be one of {[p.value for p in Preset]}.", err=True
        )
        raise typer.Exit(2)
    options = PrepareOptions(
        slab_depth_m=slab_depth_m,
        preset=preset,
        finest_spacing_m=finest_spacing_m,
        workers=workers,
        memory_gb=memory_gb,
        overwrite=overwrite,
        code_step=code_step,
    )
    try:
        report = run_prepare(
            sw4_input,
            ssi,
            out,
            material=material_dir,
            rupture_fields=rupture,
            options=options,
        )
    except (PrepareError, FileExistsError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    if context:
        from sim_vis_3d import context as ctx

        try:
            counts = ctx.add_context(out, context_dir or ctx.DEFAULT_CONTEXT_DIR)
            typer.echo(f"context: {json.dumps(counts)}", err=True)
        except (OSError, ValueError, KeyError) as error:
            typer.echo(f"warning: no geographic context added: {error}", err=True)
    typer.echo(report_json(report))


@app.command("context")
def context_command(
    store: Annotated[
        Path, typer.Argument(help="The *.svs.h5 store to update in place.")
    ],
    context_dir: Annotated[
        Path | None,
        typer.Option(help="Directory of the context tables (default: data/context)."),
    ] = None,
    basins: Annotated[
        bool, typer.Option(help="Include the vendored NZCVM basin outlines.")
    ] = True,
) -> None:
    """Add or refresh a store's geographic context (the /context group) in place.

    The group is built in full under a temporary name, then swapped in, so an
    interrupted run never leaves half a group.
    """
    from sim_vis_3d import context as ctx

    try:
        counts = ctx.add_context(store, context_dir or ctx.DEFAULT_CONTEXT_DIR, basins)
    except (OSError, KeyError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(json.dumps({"store": str(store), "context": counts}))


def _context_summary(file: h5py.File) -> dict[str, Any] | None:
    """Counts and attribution of a store's /context group, or None."""
    from sim_vis_3d import context as ctx

    stored = ctx.read_context(file)
    if stored is None:
        return None
    counts = {
        f"{kind}s": int(sum(1 for k in stored.places.kind if k == code))
        for code, kind in enumerate(ctx.fmt.CONTEXT_PLACE_KINDS)
    }
    counts |= {kind: len(lines) for kind, lines in stored.lines.items()}
    return {
        "counts": counts,
        "attribution": stored.attribution,
        "sources": [s["key"] for s in stored.sources],
    }


def _open_store(store: Path) -> ViewStore:
    """A `ViewStore`, or exit 2 with a message."""
    from sim_vis_3d.store.viewstore import ViewStore

    try:
        return ViewStore(store)
    except (OSError, ValueError, KeyError) as error:
        typer.echo(f"error: cannot open {store}: {error}", err=True)
        raise typer.Exit(2) from error


@app.command()
def info(
    store: Annotated[Path, typer.Argument(help="The *.svs.h5 store.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Show a store's grids, frames, levels, companding and sizes per group."""
    import h5py

    from sim_vis_3d.store import format as fmt
    from sim_vis_3d.store.prepare import grid_sizes, group_sizes

    view = _open_store(store)
    with view, h5py.File(store, "r") as file:
        meta, layout = view.meta, view.layout
        times = meta.frame_times_s
        record = {
            "path": str(store),
            "format_version": int(file.attrs[fmt.ATTR_FORMAT_VERSION]),
            "preset": layout.preset,
            "grid": {
                "shape": list(meta.grid.shape),
                "h_m": meta.grid.h_m,
                "source_h_m": view.source_h_m,
                "source_factors": list(view.source_factors),
                "origin_m": list(meta.grid.origin_m),
                "azimuth_deg": meta.georef.azimuth_deg,
                "curvilinear": meta.curvilinear,
            },
            "frames": {
                "count": int(times.size),
                "first_s": float(times[0]) if times.size else None,
                "last_s": float(times[-1]) if times.size else None,
                "dt_s": float(file.attrs[fmt.ATTR_FRAME_DT_S]),
                "time_stride": layout.time_stride,
                "time_aggregate": layout.time_aggregate,
            },
            "volume_finest_level": view.volume_finest_level,
            "volume_spacing_m": meta.grid.h_m
            * layout.factors[view.volume_finest_level][0],
            "surface_spacing_m": meta.grid.h_m,
            "level0_nk": view.grids[0].level0_nk or None,
            "levels": [
                {
                    "level": level,
                    "shape": list(layout.volume_shape(level)),
                    "factors": list(layout.factors[level]),
                    "volume": view.grids[0].stores(level),
                }
                for level in range(layout.levels)
            ],
            "companding": {
                "kind": fmt.COMPANDING_LOG,
                "vref": view.vref,
                "vclip": view.vclip,
                "decades": view.decades,
                "floor": view.vref * 10.0**-view.decades,
                "input_tolerance_m_s": view.input_tolerance,
                "bits": fmt.BITS,
            },
            "f_max_hz": meta.f_max_hz,
            "rupture": fmt.RUPTURE in file,
            "context": _context_summary(file),
            "bytes": store.stat().st_size,
            "bytes_by_group": group_sizes(file),
        }
        sizes = grid_sizes(file)
        record["grids"] = [
            {
                "grid": g.position,
                "sw4_grid_index": g.sw4_index,
                "shape": list(g.shape),
                "h_m": g.h_m,
                "origin_m": list(g.origin_m),
                "curvilinear": g.curvilinear,
                "depth_m": [g.depth_top_m, g.depth_bottom_m],
                "levels": g.layout.levels,
                "volume_finest_level": g.volume_finest_level,
                "level0_nk": g.level0_nk or None,
                "volume_spacing_m": g.h_m * g.layout.factors[g.volume_finest_level][0],
                "bytes": sizes.get(g.position, 0),
            }
            for g in view.grids
        ]
    if as_json:
        typer.echo(json.dumps(record, indent=2))
        return
    for line in _text(record):
        typer.echo(line)


def _text(record: dict[str, Any]) -> Iterator[str]:
    """One line per entry of the `info` record (one per item of a list of records)."""

    def show(value: Any) -> str:
        if isinstance(value, dict):
            return ", ".join(f"{k} {show(v)}" for k, v in value.items())
        return f"{value:.6g}" if isinstance(value, float) else str(value)

    for key, value in record.items():
        items = value if isinstance(value, list) else [value]
        if not (items and all(isinstance(item, dict) for item in items)):
            items = [value]
        for item in items:
            yield f"{key:<20} {show(item)}"


@app.command()
def verify(store: Annotated[Path, typer.Argument(help="The *.svs.h5 store.")]) -> None:
    """Check a store against the schema and every chunk-table row against HDF5."""
    from sim_vis_3d.store.schema import validate_store

    problems = validate_store(store)
    if not problems:
        with _open_store(store) as view:
            problems = view.check_chunk_tables()
    for problem in problems:
        typer.echo(problem, err=True)
    if problems:
        raise typer.Exit(1)
    typer.echo(f"{store}: ok")


@app.command()
def schema(
    check: Annotated[bool, typer.Option(help="Check instead of writing.")] = False,
    path: Annotated[Path | None, typer.Option(help="The schema file.")] = None,
) -> None:
    """Write schema/svs-format.json from format.py, or check it is up to date."""
    from sim_vis_3d.store import schema as store_schema

    target = path or store_schema.DEFAULT_PATH
    if check:
        message = store_schema.check(target)
        if message:
            typer.echo(message, err=True)
            raise typer.Exit(1)
        typer.echo(f"{target} is up to date.")
        return
    store_schema.write(target)
    typer.echo(str(target))
