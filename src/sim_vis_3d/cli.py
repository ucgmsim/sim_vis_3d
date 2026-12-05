"""The ``sim-vis-3d`` command line: convert, inspect and check scene stores.

Commands:

- ``prepare``: convert an SW4 run into a store (`sim_vis_3d.store.prepare`);
- ``info``: what a store holds (grid, frames, levels, companding, sizes);
- ``context``: add or refresh a store's geographic context in place
  (`sim_vis_3d.context`);
- ``verify``: check a store against the schema and its chunk tables;
- ``schema``: write ``schema/svs-format.json``, or ``--check`` it;
- ``golden``: write the golden vectors, or ``--check`` them.

Every command exits 0 on success and non-zero on failure (2 for bad input).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:
    import h5py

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
    material: Annotated[
        Path | None,
        typer.Option(
            "--material",
            "--material-dir",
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
    floor_decades: Annotated[
        float | None,
        typer.Option(
            help="Force the companding's decades below vref (default: noise-aware,"
            " max(vref 1e-4, the .ssi's ZFP tolerance))."
        ),
    ] = None,
    finest_spacing_m: Annotated[
        float,
        typer.Option(
            help="Finest stored spacing (m); a finer input is block-meaned. 0 keeps it."
        ),
    ] = 200.0,
    volume_finest_level: Annotated[
        int,
        typer.Option(
            help="Finest pyramid level of the stored volume, peak and Vs (the surface"
            " always starts at level 0); 0 stores the volume at full resolution with"
            " float material (the format before DESIGN.md §31)."
        ),
    ] = 1,
    slab_depth_m: Annotated[
        float,
        typer.Option(
            help="Keep the volume, peak and Vs at level 0 (full stored resolution) down"
            " to this depth (m below the free surface) when --volume-finest-level > 0;"
            " 0: no slab (DESIGN.md §32.3)."
        ),
    ] = 3000.0,
    grids: Annotated[
        str,
        typer.Option(
            help="all: every grid of an all-grid .ssi (ssioutput grids=all), as a"
            " multi-grid store (DESIGN.md §32); top: the top grid only (single-grid"
            " layout)."
        ),
    ] = "all",
    ssi_quantity: Annotated[
        str | None,
        typer.Option(
            help="What the .ssi holds (velocity); by default inferred from the source."
        ),
    ] = None,
    workers: Annotated[
        int, typer.Option(help="Worker processes (default: SLURM_CPUS_PER_TASK or 8).")
    ] = int(os.environ.get("SLURM_CPUS_PER_TASK", "8")),
    memory_gb: Annotated[
        float, typer.Option(help="Memory cap for all processes (GB).")
    ] = 8.0,
    force: Annotated[
        bool,
        typer.Option(help="Convert despite a truncated input or a V1 contradiction."),
    ] = False,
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
    code_step: Annotated[
        int,
        typer.Option(
            help="Code quantisation step of the volume and surface time series: 3"
            " (the default: at most 1 code of error, code 0 exact), 1 (lossless"
            " codes) or 5 (at most 2 codes of error); DESIGN.md §34, §36."
        ),
    ] = 3,
    volume_codec: Annotated[
        str | None,
        typer.Option(
            help="Codec of the datasets with a k axis, e.g. idiff+jdiff+zstd"
            " (default: chosen by --code-step)."
        ),
    ] = None,
    surface_codec: Annotated[
        str | None,
        typer.Option(help="Codec of the surface datasets (default: lorenzo2+zstd)."),
    ] = None,
    exact_range: Annotated[
        bool,
        typer.Option(
            help="Read every frame first for the exact vref and vclip (default:"
            " estimate them from every 8th time block)."
        ),
    ] = False,
) -> None:
    """Convert an SW4 run into a scene store and print the report as JSON."""
    from sim_vis_3d.store.layout import Preset
    from sim_vis_3d.store.prepare import PrepareError, PrepareOptions, report_json
    from sim_vis_3d.store.prepare import prepare as run_prepare

    if preset not in {p.value for p in Preset}:
        typer.echo(
            f"error: --preset must be one of {[p.value for p in Preset]}.", err=True
        )
        raise typer.Exit(2)
    if grids not in ("all", "top"):
        typer.echo("error: --grids must be all or top.", err=True)
        raise typer.Exit(2)
    from sim_vis_3d.store.api import Quantity

    options = PrepareOptions(
        grids=grids,
        slab_depth_m=slab_depth_m,
        ssi_quantity=None if ssi_quantity is None else Quantity(ssi_quantity),
        preset=preset,
        floor_decades=floor_decades,
        finest_spacing_m=finest_spacing_m,
        volume_finest_level=volume_finest_level,
        workers=workers,
        memory_gb=memory_gb,
        force=force,
        overwrite=overwrite,
        code_step=code_step,
        volume_codec=volume_codec,
        surface_codec=surface_codec,
        exact_range=exact_range,
    )
    try:
        report = run_prepare(
            sw4_input,
            ssi,
            out,
            material=material,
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
    place_margin_km: Annotated[
        float, typer.Option(help="Keep places this far outside the extent (km).")
    ] = 1.0,
    remove: Annotated[
        bool, typer.Option(help="Remove the store's context instead.")
    ] = False,
) -> None:
    """Add or refresh a store's geographic context (the /context group) in place.

    The group is built in full under a temporary name, then swapped in, so an
    interrupted run never leaves half a group.
    """
    import h5py

    from sim_vis_3d import context as ctx

    if remove:
        with h5py.File(store, "r+") as file:
            had = ctx.remove_context(file)
        typer.echo(f"{store}: context {'removed' if had else 'absent'}")
        return
    try:
        counts = ctx.add_context(
            store, context_dir or ctx.DEFAULT_CONTEXT_DIR, basins, place_margin_km
        )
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


def _open_store(store: Path) -> object:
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
    """Show a store's grid, frames, levels, companding and sizes per group."""
    import h5py

    from sim_vis_3d.store import format as fmt
    from sim_vis_3d.store.prepare import grid_sizes, group_sizes
    from sim_vis_3d.store.viewstore import ViewStore

    view = _open_store(store)
    assert isinstance(view, ViewStore)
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
            "fields": list(fmt.FIELDS),
            "volume_finest_level": view.volume_finest_level,
            "volume_spacing_m": meta.grid.h_m
            * layout.factors[view.volume_finest_level][0],
            "surface_spacing_m": meta.grid.h_m,
            "level0_nk": view.slab_nk or None,
            "levels": [
                {
                    "level": level,
                    "shape": list(layout.volume_shape(level)),
                    "factors": list(layout.factors[level]),
                    "volume": level >= view.volume_finest_level
                    or (level == 0 and view.slab_nk > 0),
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
    grid, frames = record["grid"], record["frames"]
    typer.echo(
        f"{store}  (format {record['format_version']}, preset {record['preset']})"
    )
    typer.echo(
        f"grid     {grid['shape']} nodes, h = {grid['h_m']} m (source {grid['source_h_m']} m"
        f" x {grid['source_factors']}), origin {grid['origin_m']},"
        f" azimuth {grid['azimuth_deg']}, curvilinear {grid['curvilinear']}"
    )
    typer.echo(
        f"frames   {frames['count']} every {frames['dt_s']:.4g} s"
        f" ({frames['first_s']} .. {frames['last_s']} s), stride {frames['time_stride']},"
        f" aggregate {frames['time_aggregate']}"
    )
    typer.echo(f"fields   {', '.join(record['fields'])}")
    typer.echo(
        f"volume   from level {record['volume_finest_level']}"
        f" ({record['volume_spacing_m']:g} m), surface {record['surface_spacing_m']:g} m"
    )
    for level in record["levels"]:
        typer.echo(
            f"level {level['level']}  {level['shape']}  factors {level['factors']}"
            + ("" if level["volume"] else "  (surface only)")
            + (
                f"  (volume k < {record['level0_nk']})"
                if level["level"] == 0 and record["level0_nk"]
                else ""
            )
        )
    c = record["companding"]
    typer.echo(
        f"compand  {c['kind']}, vref {c['vref']:.6g} m/s, vclip {c['vclip']:.6g} m/s,"
        f" {c['decades']:.4g} decades (floor {c['floor']:.3g} m/s, input tolerance"
        f" {c['input_tolerance_m_s']:.3g} m/s), {c['bits']} bits"
    )
    context = record["context"]
    if context is None:
        typer.echo("context  none")
    else:
        typer.echo(
            "context  "
            + ", ".join(f"{n} {k}" for k, n in context["counts"].items())
            + f"  ({context['attribution']})"
        )
    grids: list[dict[str, Any]] = record["grids"]
    for g in grids:
        typer.echo(
            f"grid {g['grid']}   SW4 {g['sw4_grid_index']}, {g['shape']} nodes, h ="
            f" {g['h_m']:g} m, z {g['depth_m'][0]:g} .. {g['depth_m'][1]:g} m, volume"
            f" from level {g['volume_finest_level']} ({g['volume_spacing_m']:g} m),"
            f" curvilinear {g['curvilinear']}, {g['bytes'] / 1e6:.3f} MB"
        )
    typer.echo(f"total    {record['bytes'] / 1e6:.2f} MB")
    for group, size in record["bytes_by_group"].items():
        typer.echo(f"  {group:<12} {size / 1e6:10.3f} MB")


@app.command()
def verify(store: Annotated[Path, typer.Argument(help="The *.svs.h5 store.")]) -> None:
    """Check a store against the schema and every chunk-table row against HDF5."""
    from sim_vis_3d.store.schema import validate_store
    from sim_vis_3d.store.viewstore import ViewStore

    problems = validate_store(store)
    if not problems:
        view = _open_store(store)
        assert isinstance(view, ViewStore)
        with view:
            problems = view.check_chunk_tables(samples=None)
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


@app.command()
def golden(
    check: Annotated[bool, typer.Option(help="Check instead of writing.")] = False,
    out: Annotated[
        Path | None, typer.Option(help="Directory of the golden files.")
    ] = None,
) -> None:
    """Write the golden test vectors, or check they are up to date."""
    from sim_vis_3d import golden as golden_vectors

    args = ["--out", str(out or golden_vectors.DEFAULT_OUT)] + (
        ["--check"] if check else []
    )
    code = golden_vectors.main(args)
    if code:
        raise typer.Exit(code)
