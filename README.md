# sim-vis-3d

Scene stores for 3D viewing of SW4 earthquake simulations.

A one-off `prepare` step turns SW4's `.ssi` output, the material volimages and
the rupture fields file into a self-contained scene store (`*.svs.h5`): the
wavefield at several resolution levels, Vs, statistics and colour
normalisation, the rupture mesh, slip history and moment rate, and all
transforms. The viewer, a separate Rust application, reads only the store.

The on-disk format is the contract between the two. Its dataset paths,
attribute names, dtypes, units and version are in
`src/sim_vis_3d/store/format.py`; the design is in [DESIGN.md](DESIGN.md).

## Usage

```
sim-vis-3d prepare SW4_INPUT SSI OUT.svs.h5 [--rupture FIELDS.h5] [--receivers GLOB] ...
sim-vis-3d info STORE [--json]
```

Run `prepare` for production-sized simulations as a Slurm job, not on a login
node.

## Development

```
uv sync --all-extras --dev
uvx lefthook install
uv run pytest
uv run pytest --cov            # with the 90% coverage gate CI applies
uv run ruff check && uv run ruff format --check && uv run ty check
```
