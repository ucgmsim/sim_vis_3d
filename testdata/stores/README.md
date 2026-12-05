# Fixture stores

- `fake_v2.svs.h5` (about 0.7 MB): a format-2 store written by `prepare` from the fake
  SW4 case of `tests/fake_sw4.py` (40 x 36 x 20 nodes at 200 m, 60 frames) with the fake
  two-segment rupture of `tests/fake_rupture.py`, and a pyramid bound of 8000 values so
  it has two levels (`/vol1/mag` is 20 x 18 x 20).
- `fake_v2.expected.json`: what a reader must get back: vref/vclip, level shapes, decoded
  codes (predictor undone) and magnitudes at a dozen (dataset, frame, i, j, k) points, and
  the chunk-table rows (offset, size, chunk coordinate) of frame 30 at levels 0 and 1.

Regenerate both with `uv run python scripts/make_fixture_store.py`; `--check` regenerates
in a temporary directory and compares the sidecar (run by `scripts/ci.sh`). The store's
bytes are not reproducible (`created_utc` and absolute source paths are attributes), but
its datasets, and therefore the sidecar, are.
