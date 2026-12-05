# Fixture stores

- `fake_v2.svs.h5` (about 0.3 MB): a format-2 store written by `prepare` from the fake
  SW4 case of `tests/fake_sw4.py` (40 x 36 x 20 nodes at 200 m, 60 frames) with the fake
  two-segment rupture of `tests/fake_rupture.py`, and a pyramid bound of 8000 values so
  it has two levels, in the default form of DESIGN.md §31: the volume, its peak and the
  Vs codes from level 1 (`/vol1/mag` is 20 x 18 x 20; no `/vol0`), the surface pyramid
  from level 0, Vs as u8 log codes (`/material/vol1/vs_code`, `/material/surface_vs_code`).
- `fake_v2_full.svs.h5` (about 0.8 MB): the same with `volume_finest_level` 0, the form
  written before §31 (volume from level 0, float `/material/{vs,vp,rho}`), kept so readers
  are tested on old stores too.
- `fake_v2_slab.svs.h5` (about 0.5 MB): `fake_v2` in the current default form, with the
  level-0 slab of DESIGN.md §32.3 down to 3000 m: root `level0_nk` 16, `/vol0/mag`,
  `/material/vol0/vs_code` and `/peak/mag_level0` hold layers k < 16 of 20; levels >= 1 as
  in `fake_v2`.
- `fake_v3_multigrid.svs.h5` (about 0.1 MB): a format-3 multi-grid store (DESIGN.md §32)
  from `fake_sw4.write_fake_allgrids_case`: a curvilinear 200 m top grid over a 300 m hill
  (41 x 37 x 6, slab 600 m: `level0_nk` 4), a Cartesian 400 m grid (21 x 19 x 4 after its
  interface layer is dropped) and a Cartesian 800 m grid (12 x 11 x 4, origin x = 5600 m,
  not 6000 m), 8 frames, ZFP input. Its sidecar adds every grid's attributes, points in
  every grid, the codes on both sides of each interface and the depth-to-grid map.
- `*.expected.json`: what a reader must get back: vref/vclip, volume_finest_level, level
  shapes, decoded codes (predictor undone) and magnitudes at a dozen (dataset, frame, i, j,
  k) points, and the chunk-table rows (offset, size, chunk coordinate) of frame 30 at every
  stored volume level.

Regenerate all with `uv run python scripts/make_fixture_store.py`; `--check` regenerates
in a temporary directory and compares the sidecars (run by `scripts/ci.sh`). The stores'
bytes are not reproducible (`created_utc` and absolute source paths are attributes), but
their datasets, and therefore the sidecars, are.
