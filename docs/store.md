# The display store and its size levers

`sim-vis-3d prepare SW4_INPUT --ssi FILE.ssi -o STORE.svs.h5 [options]` reads the `.ssi` block
by block with bounded memory, writes the store, verifies it, and prints a JSON report (also
saved by convention as `*.report.json` next to the store). `sim-vis-3d info STORE` shows the
grid, frames, levels, companding and bytes per group; `sim-vis-3d verify STORE` checks it
against the schema. All figures below are from `info` and the report files in
`.scratch/stores/`, converted with 3 workers and `--memory-gb 8` on the workstation.

## What is stored

- **The wavefield:** `mag = |v|` in m/s, log-companded to 8-bit codes between a floor and
  `vclip` (code 0 means below the floor). `vref` is the p99.9 of the per-node peaks, `vclip`
  1.05 × the maximum. Frames as SW4 wrote them (0.1 s in the test cases).
- **A pyramid** of 2× block-mean levels per grid, chunked `(1, 64, 64, 32)` so a plane reads
  only the chunks it crosses. The free surface keeps level 0 (`/surface0`, `/surface1`, ...).
- **The volume from level 1** (`--volume-finest-level 1`) except a full-resolution
  **slab** down to `--slab-depth-m` (3000 m): on RCH, level 0 for the top 21 of 77 layers
  (to about 2.85 km mean depth) and 400 m below.
- **Peaks** (`/peak`), **Vs** as 8-bit log codes (`/material`), the **rupture** mesh, slip
  and moment rate, statistics, display defaults, and on curvilinear grids the surface
  elevation and layer depths.
- **Context** (`/context`): towns, stations, coast, lakes, rivers, roads and NZCVM basin
  outlines inside the extent, from `data/context/`. Added by `prepare` unless `--no-context`;
  `sim-vis-3d context STORE [--remove] [--no-basins] [--place-margin-km 1.0]` adds, refreshes
  or removes it in place.
- **Multi-grid stores** (format 3): an all-grid `.ssi` (`ssioutput grids=all`) gives one
  `/grids/{n}` group per SW4 grid, top first, with one shared companding. A coarser grid is
  stored at its own spacing; the volume is about 400 m everywhere for a 200 m top grid.
  `--grids top` or a plain `.ssi` gives a single-grid store (format 2).

## Options that change the size

| Option | Default | Effect |
|---|---|---|
| `--preset` | `default` | `default`: every source frame. `small`: one frame per 0.5 s holding the per-node maximum over the window (an envelope). |
| `--finest-spacing-m` | 200 | Finer input is low-pass decimated (centred [1,2,1]/4) to at least this spacing; 0 keeps it. |
| `--volume-finest-level` | 1 | Finest stored volume level; 0 stores the whole volume at level 0 (the old layout). |
| `--slab-depth-m` | 3000 | Level 0 kept down to this depth when the volume starts at level 1; 0 for no slab. |
| `--code-step` | 3 | 3 stores at most 1 code of error (86 levels, about ±2.9 % amplitude, code 0 exact) in the volume and surface time series; 1 lossless codes; 5 at most 2 codes. Peaks and Vs stay exact. |
| `--volume-codec`, `--surface-codec` | `idiff+jdiff+zstd` (step 1), `kdiff+idiff+zstd` (step 3/5); surface `lorenzo2+zstd` | Predictor stages (`kdiff`, `idiff`, `jdiff`, `lorenzo2`) then `zstd`, all lossless. |
| `--floor-decades` | noise-aware | Force the decades below vref. By default the floor is `max(vref·1e-4, ZFP tolerance of the .ssi)`. |
| `--exact-range` | off | Read every frame first for exact vref and vclip; otherwise every 8th time block (all blocks under 32). |

The noise-aware floor is the input's ZFP accuracy rounded down to a power of two:
`zfp-accuracy=2e-5` gives 1.53e-5 m/s (RCH: 3.0 decades below vref), `1e-4` gives
6.1e-5 m/s (local: 3.6 decades). Other options: `--material-dir` (volimages not where the
input says), `--rupture`, `--ssi-quantity`, `--workers`, `--memory-gb`, `--force`,
`--overwrite`, `--context-dir`.

## Measured stores

Sizes from `sim-vis-3d info`; time, peak RSS and raw input from `*.report.json`.

| Store | Layout | Frames | Size | Raw input | Time | Peak RSS |
|---|---|---|---|---|---|---|
| `local` | single grid 161×161×71, one level (volume at 200 m) | 250 × 0.1 s | 123 MB | 5.5 GB | 26 s (exact range) | 0.81 GB |
| `rch` | single curvilinear grid 401×451×77, slab + 400 m, code step 3 | 900 × 0.1 s | 779 MB | 150 GB (vel) | 347 s | 2.33 GB |
| `rch_step3` | as `rch` (explicit `--code-step 3`, a duplicate) | 900 | 779 MB | 150 GB | 254 s | 2.28 GB |
| `rch_small` | `--preset small`, older converter, no slab | 180 × 0.5 s max | 93 MB | 150 GB | 276 s | 2.34 GB |
| `rch_allgrids` | 4 grids to 35.6 km (200/200/400/800 m) | 900 | 1226 MB | 62 GB (mag) | 200 s | 2.13 GB |
| `rch_parent` | parent stack, 2 curvilinear + 2 Cartesian grids, code step 3 | 900 | 933 MB | 22 GB (mag) | 141 s | 0.90 GB |
| `rch_parent_step3` | as `rch_parent` (explicit `--code-step 3`, a duplicate) | 900 | 933 MB | 22 GB | 114 s | 0.85 GB |

Where the RCH bytes go (`rch`, code step 3): `/vol0` (the slab) 491 MB, `/vol1` 239 MB,
surfaces 43 MB, everything else under 6 MB (lossless: 634, 311 and 56 MB). `local` and
`rch_allgrids` were converted before §36 and are still at code step 1. In `rch_allgrids` grid 0 is 953 MB, the three lower grids
213 MB together.

How the RCH default store got here (DESIGN.md §31–§34): volume at level 0, 2525 MB
(`rch_full.svs.h5`) → volume from level 1, 456 MB → level-0 slab to 3 km, 1212 MB → new
lossless codecs, 1008 MB → code step 3 (the default since §36), 779 MB. `small` was 92 MB before the slab, roughly
one fifth of the matching default store; it has not been re-measured with the slab.

## Storage policies at production scale

`.scratch/opts/policies.py` compares top-grid policies (slab depths, code step, envelope)
on blocks of the parent-stack run and projects them to a production run by node count
(3261 × 1541 top grid, 1500 frames, 300 for the envelope), calibrated against
`rch_parent.svs.h5` and `scale.svs.h5`. Its only saved output is the figure
`policies_t38.png`; the printed table was not kept, and running the script was not allowed
in this session, so no policy numbers are given here. To regenerate (reads the
untracked `.ssi`; run time not measured):

```sh
OMP_NUM_THREADS=3 uv run --with matplotlib python .scratch/opts/policies.py
```

Any production figure it prints is an extrapolation by node count from the 90 s RCH runs,
not a measured store.

## Storage policy for the 200 m top grid (measured 2026-12-06)

Measured with `.scratch/opts/policies.py` on the real natural-stack run
(`sw4_case/rch-allgrids/output_parent/all_mag.ssi`, 900 frames at 0.1 s), sampling 60
frames across the record. "Production" scales the measured bytes per node to the
production-dimension grids of `scripts/make_scale_store.py` and 1,500 frames; it assumes
this run's energy everywhere, so it is pessimistic. The surface is always kept at 200 m.
The figures are at code step 1; the default code step 3 (DESIGN.md §36) drops every figure
by about a quarter.

| Policy | This run | Production, 0.1 s | Production, 0.5 s envelope |
|---|---|---|---|
| P0: all layers at 200 m plus a (2,2,1) level (current default with a 3 km slab) | 1,216 MB | 58.9 GB | 12.0 GB |
| P3: 2.0 km slab at 200 m, 400 m below | 875 MB | 43.1 GB | 8.7 GB |
| P2: 1.5 km slab | 794 MB | 39.3 GB | 8.0 GB |
| P1: 1.0 km slab | 738 MB | 36.7 GB | 7.4 GB |
| P5: 400 m laterally, every layer kept, plus a 0.5 km slab | 764 MB | 37.9 GB | 7.6 GB |
| P4: 400 m laterally, every layer kept | 646 MB | 32.5 GB | 6.5 GB |
| P6: 400 m in all directions | 562 MB | 27.2 GB | 5.5 GB |

The converter's slab mode currently also keeps the whole (2,2,1) level, which costs
10–20 % more than the P1–P3 rows (P3 that way: 1,024 MB / 50.0 GB).

What each loses in a section along the Hāwea Flat basin at 38 s
(`.scratch/opts/policies_t38.png`): P3 is indistinguishable from full resolution in the
sediment; P4 merges the basin's two bright lobes into one and lowers the peak by 14 %; P5
restores the two lobes in the top 0.4 km only; P6 is a single diffuse plume with the peak
22 % lower. The default has not been changed from the 3 km slab; this table is for
choosing the slab depth.
