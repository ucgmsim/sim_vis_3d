# The display store and its size levers

`sim-vis-3d prepare SW4_INPUT --ssi FILE.ssi -o STORE.svs.h5 [options]` reads the `.ssi` block
by block with bounded memory, writes the store, verifies it, and prints a JSON report (saved
by convention as `*.report.json` next to the store). `sim-vis-3d info STORE` shows the grids,
frames, levels, companding and bytes per group; `sim-vis-3d verify STORE` checks it against
everything the viewer reads (see DESIGN.md 4.1). Figures below are from the report files in
`.scratch/stores/`, converted with 3 workers and `--memory-gb 8` on the workstation.

## What is stored

- **The wavefield:** `mag = |v|` in m/s, log-companded to 8-bit codes between a floor and
  `vclip` (code 0 means below the floor). `vref` is the p99.9 of the per-node peaks, `vclip`
  1.05 × the maximum. Frames as SW4 wrote them (0.1 s in the test cases).
- **Grids:** every SW4 grid of the `.ssi` (one for a plain top-grid file, all of them for
  `ssioutput grids=all`) is a `/grids/{n}` group, top first, with one shared companding. A
  coarser grid is stored at its own spacing; the volume is about 400 m everywhere for a
  200 m top grid.
- **A pyramid** of 2× block-mean levels per grid, chunked `(1, 64, 64, 32)` so a plane reads
  only the chunks it crosses. The free surface keeps level 0 (`/surface0`, `/surface1`, ...).
- **The volume from level 1** except a full-resolution **slab** down to `--slab-depth-m`
  (3000 m): on RCH, level 0 for the top 21 of 77 layers (to about 2.85 km mean depth) and
  400 m below.
- **Peaks**, **Vs** as 8-bit log codes, the **rupture** mesh, slip and one moment-rate curve
  (SW4 rigidity, SW4's prefilter), statistics, display defaults, and on curvilinear grids the
  surface elevation and layer fit.
- **Context** (`/context`): towns, stations, coast, lakes, rivers, roads and NZCVM basin
  outlines inside the extent, from `data/context/`. Added by `prepare` unless `--no-context`;
  `sim-vis-3d context STORE [--no-basins]` adds or refreshes it in place.

## Options that change the size

| Option | Default | Effect |
|---|---|---|
| `--preset` | `default` | `default`: every source frame. `small`: one frame per 0.5 s holding the per-node maximum over the window (an envelope). |
| `--finest-spacing-m` | 200 | Finer input is low-pass decimated (centred [1,2,1]/4) to at least this spacing. |
| `--slab-depth-m` | 3000 | Level 0 kept down to this depth; 0 for no slab (volume from level 1 only). |
| `--code-step` | 3 | 3 stores at most 1 code of error (86 levels, about ±2.9 % amplitude, code 0 exact) in the volume and surface time series; 1 stores lossless codes. Peaks and Vs stay exact. |

The floor is `max(vref·1e-4, the .ssi's ZFP tolerance)`, the tolerance being the input's
ZFP accuracy rounded down to a power of two: `zfp-accuracy=2e-5` gives 1.53e-5 m/s (RCH:
3.0 decades below vref), `1e-4` gives 6.1e-5 m/s (local: 3.6 decades). Other options:
`--rupture`, `--material-dir` (volimages not where the input says), `--workers`,
`--memory-gb`, `--overwrite`, `--context-dir`.

## Measured stores

All at the defaults (code step 3, 3 km slab), re-converted 2026-12-06.

| Store | Layout | Frames | Size | Raw input | Time | Peak RSS |
|---|---|---|---|---|---|---|
| `local` | 1 grid 161×161×71, one level (volume at 200 m) | 250 × 0.1 s | 95 MB | 5.5 GB | 35 s (every block read) | 0.77 GB |
| `rch` | 1 curvilinear grid 401×451×77, slab + 400 m | 900 × 0.1 s | 779 MB | 150 GB (vel) | 330 s | 2.32 GB |
| `rch_small` | as `rch`, `--preset small` | 180 × 0.5 s max | 158 MB | 150 GB | 189 s | 2.36 GB |
| `rch_allgrids` | 4 grids to 35.6 km (200/200/400/800 m) | 900 | 945 MB | 62 GB (mag) | 251 s | 2.23 GB |
| `rch_parent` | parent stack, 2 curvilinear + 2 Cartesian grids | 900 | 933 MB | 22 GB (mag) | 137 s | 0.92 GB |

In `rch`, `/grids` (volume, peaks, Vs) is 733 MB, the surfaces 43 MB, everything else under
2 MB. `small` is about a fifth of the matching default store.

How the RCH default store got here (DESIGN.md §9): volume at level 0, 2525 MB → volume from
level 1, 456 MB → level-0 slab to 3 km, 1212 MB → new lossless codecs, 1008 MB → code step 3,
779 MB.

## Storage policy for the 200 m top grid (measured 2026-12-06)

Measured with `.scratch/opts/policies.py` on the real natural-stack run
(`sw4_case/rch-allgrids/output_parent/all_mag.ssi`, 900 frames at 0.1 s), sampling 60
frames across the record. "Production" scales the measured bytes per node to the
production-dimension grids of `scripts/make_scale_store.py` and 1,500 frames; it assumes
this run's energy everywhere, so it is pessimistic. The surface is always kept at 200 m.
The figures are at code step 1; the default code step 3 drops every figure by about a
quarter.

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
