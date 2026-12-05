# Fixture stores

Both are written by `prepare` with its defaults (code step 3, `kdiff+idiff+zstd` volume
codec, `lorenzo2+zstd` surface codec, volume from level 1 with a level-0 slab), except a
small pyramid bound so the tiny grids have two levels. Both use the one store layout:
every grid under `/grids/{n}`, `grid_count` at the root.

- `fake_single.svs.h5` (about 0.5 MB): the fake SW4 case of `tests/fake_sw4.py` (one
  Cartesian grid, 40 x 36 x 20 nodes at 200 m, 60 stored frames) with the fake
  two-segment rupture of `tests/fake_rupture.py` and a tiny synthetic `/context` group.
  Default 3000 m slab: `/grids/0` has `level0_nk` 16, so `vol0/mag`,
  `material/vol0/vs_code` and `peak/mag_level0` hold layers k < 16 of 20; `vol1/mag` is
  20 x 18 x 20.
- `fake_multigrid.svs.h5` (about 0.1 MB): `fake_sw4.write_fake_allgrids_case`, a
  curvilinear 200 m top grid over a 300 m hill (41 x 37 x 6, slab 600 m: `level0_nk` 4),
  a Cartesian 400 m grid (21 x 19 x 4 after its interface layer is dropped) and a
  Cartesian 800 m grid (12 x 11 x 4, origin x = 5600 m), 8 frames, ZFP input, with the
  same tiny `/context` group draped on the hill.
- `*.expected.json`: what a reader must get back (see the docstring of
  `scripts/make_fixture_store.py`): every grid's attributes, decoded codes and
  magnitudes at points of every coded and Vs-code dataset, both sides of each slab
  boundary and grid interface, the depth-to-grid map, chunk-table rows of one frame of
  every stored volume level, the context and the moment rate.

Regenerate with `uv run python scripts/make_fixture_store.py`; `--check` regenerates in a
temporary directory and compares the sidecars (run by `scripts/ci.sh`). The stores' bytes
are not reproducible (`created_utc` and absolute source paths are attributes), but their
datasets, and therefore the sidecars, are.
