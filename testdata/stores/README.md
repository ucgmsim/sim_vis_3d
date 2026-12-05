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
- `*.expected.json`: what a reader must get back: vref/vclip, volume_finest_level, level
  shapes, decoded codes (predictor undone) and magnitudes at a dozen (dataset, frame, i, j,
  k) points, and the chunk-table rows (offset, size, chunk coordinate) of frame 30 at every
  stored volume level.

Regenerate all with `uv run python scripts/make_fixture_store.py`; `--check` regenerates
in a temporary directory and compares the sidecars (run by `scripts/ci.sh`). The stores'
bytes are not reproducible (`created_utc` and absolute source paths are attributes), but
their datasets, and therefore the sidecars, are.
