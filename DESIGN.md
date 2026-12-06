# sim-vis-3d: design

The current design of the converter, the display store and the viewer, and a short log of
the decisions behind it with the numbers that settled them. The store's exact contract is
`src/sim_vis_3d/store/format.py`, checked by `store/verify.py`; this document
explains it rather than repeating it.

## 1. Purpose and non-goals

sim-vis-3d shows an SW4 earthquake simulation in 3D: the ground-velocity wavefield through
the whole computational domain over time, the shear-wave speed model, the rupture's slip
and moment rate, and geographic context. Two programs:

- `sim-vis-3d` (Python) converts one SW4 run into a self-contained display store,
  `*.svs.h5`;
- `svs` (Rust) reads only the store: a native window (`svs view`) and one headless
  PNG per call from a km/seconds view state (`svs render`, for scripts, agents and figures).

**Display only.** The store keeps what is needed to draw pictures in the cheapest form that
still looks right. It holds one field, the velocity magnitude `|v| = sqrt(vx² + vy² + vz²)`,
as 8-bit log codes. Non-goals: components or signed fields, displacement, time series at a
point, receivers, picks with values, exact amplitudes, analysis of any kind. Figures made
with it are demonstrative; quantitative work belongs on the SW4 output.

The constraints that shape everything: the conversion runs on an HPC node with bounded
memory (a production run is 1500 frames of a 3261 × 1541 top grid plus three lower grids),
and the store must replay on a laptop.

## 2. Repository map

| Path | What |
|---|---|
| `src/sim_vis_3d/cli.py` | `sim-vis-3d prepare | info | verify | context` |
| `src/sim_vis_3d/store/format.py` | the store contract: paths, attributes, dtypes, units, companding, codecs |
| `src/sim_vis_3d/store/verify.py` | the store check (`verify` and `prepare`'s last step) |
| `src/sim_vis_3d/store/layout.py` | pyramid, chunk rules, predictor stages, chunk tables |
| `src/sim_vis_3d/store/prepare.py` | the converter |
| `src/sim_vis_3d/store/viewstore.py` | the Python reference reader (tests, `info`, `verify`) |
| `src/sim_vis_3d/sw4/` | SW4 readers: input file, `.ssi`, volimages, the replicated prefilter |
| `src/sim_vis_3d/rupture.py` | rupture products from a `rupture_generator` fields file |
| `src/sim_vis_3d/context.py` | towns, stations, coast, lakes, rivers, roads, basins in world km |
| `src/sim_vis_3d/geometry.py`, `colour.py` | world frame and georeference, the stored colour tables |
| `crates/` | `svs-store` (the schema constants, the HDF5 reader and the scene model: geometry, relief, context, rupture), `svs` (the viewer, lib + bin: `state`, `camera`, `colour`, `plan`, `engine`, `render`, `gui`, and the `view` and `render` commands) |
| `testdata/stores/` | the two fixture stores |
| `data/context/` | bundled context tables (built by `scripts/build_context_data.py`) |
| `sw4_case/` | the three SW4 test cases (local, rch, rch-allgrids with its parent stack) |
| `scripts/` | `ci.sh`, `heavy`, fixture generator, context-data builder, `ref_shots.sh`, `gui-smoke.sh` |
| `flake.nix`, `nix/` | dev shells (`default` host NVIDIA, `lavapipe`, `ci`), runtime wrapper |

## 3. World frame and geometry

SW4's frame is x along the grid azimuth (about north), y at azimuth + 90°, z down, in
metres. The world frame is right-handed in km: `X = y/1000`, `Y = x/1000`, `Z = −z/1000`,
so points below the free surface have negative Z (root attribute `world_frame`).

- A pyramid level L node n sits at level-0 index `f n + (f − 1)/2` for the level's
  cumulative factor f per axis; Rust's `NodeGrid::level_grid` gives its spacing and origin.
- Slice planes: a depth slice is `image[i, j]`; an east–west section has node
  `(i, j = col, k = nk − 1 − row)` and a north–south section `(i = col, j, k = nk − 1 − row)`,
  so up is up. A position maps to an index by `floor(u + 0.5)` (round half up), clamped.
- Map and CRS transforms go through pyproj (`Sw4Georef`): SW4 (x, y) → map projection of
  the grid command → any CRS (NZTM for the context tables, the fields file's CRS for the
  rupture).
- Curvilinear grids are stored in index space with the nominal spacing. Each carries a
  separable fit `z(i, j, k) = d(k) − (e(i, j) − ē) w(k)` (e the elevation of its top layer),
  exact to under 1 mm on the real cases; the viewer rebuilds every node's depth from it.

## 4. The display store

### 4.1 Layout

One HDF5 file, `libver ("v110", "latest")`, little-endian, `units` on every dataset,
**format version 3**, one layout for every store:

- `/grids/{n}` for every SW4 grid of the run, n = 0 the top grid, increasing downwards
  (root `grid_count` ≥ 1). Each group holds its wavefield pyramid `vol{L}/mag`, its peak
  `peak/mag` (and `peak/mag_level0` with a slab), its Vs codes `material/vol{L}/vs_code`,
  and for curvilinear grids `grid/layer_depth_m`, `grid/layer_weight` (and below the top
  `grid/surface_elevation_m`). Attributes: spacing, shape, origin, levels, layout,
  `volume_finest_level`, `level0_nk` with a slab, depth bounds, Cartesian `z_first_m` /
  `z_last_m`, curvilinear fit errors, per-grid statistics.
- The root holds what belongs to the whole scene or to the free surface: the surface
  pyramid `/surface{L}/mag`, `/peak/surface_mag`, `/material/surface_vs_code`, the top
  grid's `/grid/*` relief, `/time/frame_s`, `/stats`, `/display` with its LUTs, `/rupture`,
  `/context`, and chunk tables under `/index` (`/index/grids/{n}/...` for grid data). Root
  attributes describe the run and grid 0 (shape, spacing, levels, layout,
  `volume_finest_level`).
- Grids tile depth once: SW4 writes each interface layer in both grids, and the lower
  grid's copy is dropped (`interface_layer = "upper"`). Grid n owns
  `depth_top_m < z ≤ depth_bottom_m`.

`sim-vis-3d verify` derives every dataset a store must hold, with shape and dtype, from
`format.py`'s templates and each grid's `layout`, and checks the coded datasets' companding,
codec, code step, filter and chunks, every chunk-table row against HDF5's own index and the
file size, a decoded first and last frame of each, the grid tiling, frame times, rupture
indices and context offsets.

### 4.2 Pyramid, volume level and slab

- Each grid has a 2× pyramid: an axis halves while it keeps at least 16 nodes, up to the
  first level with at most 2 M values; level L + 1 is the block mean of level L's physical
  values, then companded. Lower grids get the levels their volume level needs.
- The free surface keeps level 0 (the stored spacing, 200 m by default). The volume and Vs
  start at level 1 of the top grid (400 m); a grid 2^m times coarser starts m levels finer,
  so the volume is about 400 m everywhere and a coarse grid keeps its own level 0.
- A **slab** keeps level 0 down to `--slab-depth-m` (3000 m below the free surface; mean
  depth for curvilinear grids) for the volume, its peak and Vs; levels from 1 cover the
  whole grid as well. Readers use level 0 where it exists and the finest other level
  elsewhere; across the slab bottom the viewer blends the two over one coarse cell.
- A finer input is decimated to `--finest-spacing-m` (200 m) by a centred `[1, 2, 1]/4`
  filter repeated, so stored node m is source node m·f (a block mean would shift nodes by
  (f − 1)h/2).
- Presets: `default` stores every SW4 frame (0.1 s in the test cases); `small` stores one
  frame per 0.5 s holding the per-node **maximum** over the window (an envelope; plain
  subsampling strobes).

### 4.3 Companding

`q = 0` at or below the floor, else `1 + rint(min(x, 1) · 254)` with
`x = (log10 v − lo)/span`, `lo = log10 vref − decades`, `span = decades + log10(vclip/vref)`.
`vref` is the p99.9 over level-0 nodes of every grid of the per-node peak; `vclip` is 1.05 ×
the maximum. The floor is `max(vref·10⁻⁴, the .ssi's ZFP tolerance)` (recorded as
`decades`, a float ≤ 4), so no bytes go on SW4's own compression noise. One companding is
shared by every coded dataset. `vref` and `vclip` come from a range pass over every 8th time
block (every block of a run under 32 blocks); values above `vclip` become 255 and the
report counts them.

### 4.4 Chunks, codecs and code step

- Coded datasets (u8, zstd level 3, one filter): volume chunks `(1, 64, 64, 32)` and
  surface chunks `(1, 256, 256)`, clipped to the extent, so a plane reads only the chunks
  it crosses. Each has a chunk table `(frames, chunks per frame, 2)` of byte offset and
  size, so the reader decodes from a memory map without libhdf5 on the hot path.
- `codec` is a `+`-pipeline of predictor stages (`kdiff`, `idiff`, `jdiff`, `lorenzo2`:
  wrapping u8 differences inside one chunk) ending in `zstd`. Defaults: volume time series
  `kdiff+idiff+zstd`, peaks and Vs volumes `idiff+jdiff+zstd`, everything without a k axis
  `lorenzo2+zstd`; `idiff+jdiff+zstd` for the volume at code step 1.
- `code_step` (always written; 1 or 3): at step 3 the volume and surface time series store
  bin indices `0 if c = 0 else 1 + (c − 1) // 3`, decoded through a 256-entry table to bin
  centres (code 0 exact, error ≤ 1 code ≈ ±2.9 % amplitude). Peaks and Vs are always step 1.
  Default 3; `--code-step 1` is lossless.

### 4.5 Material, rupture, context

- **Vs** as u8 log codes between the scene's minimum and maximum Vs (one range for every
  grid and the surface), with `p1`, `p99`, `min`, `max` and `vp_max`. Vp is kept only as its
  maximum, rho not at all; SW4's rigidity for the moment is computed in `prepare` from the
  volimages.
- **Rupture** (`/rupture`, with a fields file): each segment as unshared quads in world km
  with slip so far at every frame, final slip, onset, isochrone polylines, the hypocentre,
  M0 with the generator's and SW4's rigidity, and **one moment-rate curve**,
  `/rupture/moment_rate/sw4_mu_prefiltered`: SW4's rigidity with SW4's prefilter replicated
  (`sw4/filter.py`, Butterworth sections and two-pass padding as `Filter.C`), the
  generator's rigidity if the store has no SW4 material, unfiltered without a prefilter.
- **Context** (`/context`): places and line features clipped to the extent, names as UTF-8
  blobs with offsets, a sources list and attribution; replaced as a whole, never partially.

## 5. The converter

`prepare SW4_INPUT --ssi FILE.ssi -o STORE [--rupture FIELDS] [--material-dir DIR]` reads
the input file (grid, time, `ssioutput`, prefilter, source kind with SW4's defaults), the
`.ssi` (one grid, or every grid of `ssioutput grids=all`, `mode=vel` or `mag`), the
volimages and the fields file.

- **Bounded memory.** Blocks are SW4's time chunk × a slab of i rows (whole chunks at level
  0) × all j and k, read by a pool of spawned workers, at most `workers + 1` in flight; memory
  depends on the cross-section, not the frame count. The range pass, then one main pass:
  magnitude, pyramid, companding, quantisation and predictor in the worker; the main process
  assembles coarser levels per time block. Peaks, frame maxima and f_max samples come from
  the same pass.
- **Checks.** Truncated input (frame count or unwritten chunks) and a displacement-valued
  `.ssi` are refused (SW4's solution is velocity for a rupture or pulse-like point source).
  f_max is the prefilter's upper corner, else the 99 % energy frequency of sampled spectra.
- **Safety.** The store is written to a temporary file, verified (the strongest frame's codes
  recomputed from the `.ssi` in every grid, then `verify`), fsynced
  and renamed; any error or SIGTERM removes it. The report (JSON) gives sizes, ratio, timings,
  peak RSS, the companding and the range estimate.
- Options: `--preset default|small`, `--finest-spacing-m`, `--slab-depth-m`,
  `--code-step 1|3`, `--material-dir`, `--context/--no-context`, `--context-dir`,
  `--workers` (default `SLURM_CPUS_PER_TASK`), `--memory-gb`, `--overwrite`.
- `info` prints grids, frames, levels, companding and bytes per group; `verify` runs the
  store check; `context STORE [--no-basins]` adds or refreshes the context in place.

## 6. The viewer

### 6.1 Architecture

One process. Inside `svs view` the engine owns the authoritative `ViewState` and the GUI
applies commands to it; `svs render` starts the same engine headless for one picture.
Volume data goes store → mmap → parallel decode → `queue.write_texture`. Threads: the GUI
(eframe), residency (plans what each view needs,
queues decodes, uploads, advances playback), a rayon decode pool, and a screenshot worker
that renders offscreen on the same wgpu device, so screenshots never depend on the window
being drawn. Vulkan is forced on Linux.

- `svs-store`: `Hdf5Store` (opens the store and builds its `SceneInfo`; grid-indexed reads of
  frames, planes, lateral crops, statics and the surface; mmap, chunk rows bounds-checked on
  use, parallel zstd and predictor undo). It also holds the hand-written schema constants
  (`svs_store::schema`, checked against the fixture stores by a test) and the plain
  scene model.
  Its tests and those of `svs` read the two fixture stores in `testdata/stores`.
- `svs` (one crate, modules):
  - `engine`, `plan`, `pool`: residency, levels of detail, decode-ahead, playback and screenshots.
  - `render`: plane quads textured with R8 codes, decoded by the inverse companding in the
    shader, then the normaliser and LUT; relief, rupture, overlays, CPU ray marching for hover.
  - `state`: `ViewState`, the km/seconds state of `svs render` and `--state`, and its clamp; `gui`: the egui window.

### 6.2 What is drawn

- **The block.** The domain is a solid block of stacked grids; only faces turned towards the
  camera (at most three of six) are read and drawn, the top face from the surface pyramid. A
  **cut** moves a face inwards; **slices** are extra axis-aligned planes. Each face or slice is
  one piece per grid, meeting at the interfaces.
- **Level of detail.** Per piece, the coarsest level with one texel per screen pixel at its
  nearest visible point; one level coarser while playing over the decode budget. Each piece
  reads only the chunks of its visible lateral crop (chunk-aligned, one chunk of margin). The
  coarsest volume of every shown grid is always resident, so a frame is presented as soon as
  those are, and refined as finer pieces arrive; steady playback waits for complete frames.
- **Layers.** Wavefield (log scale, magnitude LUT, vmax and decades adjustable, the
  surface's own range optional), the Vs overlay, relief shading on curvilinear stores, the
  rupture (slip so far, isochrones, hypocentre), context labels and lines, colour bar,
  compass, and the moment-rate plot with the time cursor.

### 6.3 Session model and `svs render`

`ViewState` holds time and playback, camera, cuts, slices, layers and display settings;
every change is a `Command` applied by one reducer, which bumps the revision. Status
reports the levels shown, decode and render times and memory against budgets.

There is no agent API: an open window cannot be driven from another terminal. Scripts and
agents take pictures with `svs render STORE --state FILE|JSON|- -o OUT.png` (`--view`,
`--time`, `--set path=JSON` overrides, `--print-state` for the clamped state). The state is
in km and seconds (`svs::state`, docs/viewer.md "State reference"); `svs view
--state` takes the same state. Each call opens the store and renders one frame (about
0.25 s).

## 7. Testing and CI

- **Python** (`uv run pytest`): a fake SW4 case written in SW4's own layouts (`tests/fake_sw4.py`
  from `ESSI3D.C`, `Image3D.C`) with closed-form fields (`tests/analytic.py`), so codes are
  checked exactly against `format.compand` of the analytic magnitude; store corruptions (`tests/test_verify.py`);
  the real local case (`tests/test_case_alignment.py`, under `scripts/heavy`): codes within
  one code of the `.ssi`, frame times, onsets equal SW4's TINIT, M0 within 2 % of SW4's log.
- **Fixtures**: `scripts/make_fixture_store.py --check` regenerates and compares. The two fixtures,
  `fake_single` (one grid, rupture, context) and `fake_multigrid` (three grids, curvilinear
  top), have sidecars of decoded codes at points in every dataset, both sides of slab
  boundaries and interfaces, chunk-table rows, the depth map, context and moment rate.
- **Rust** (`cargo test --workspace`): unit tests, the fixtures against their
  sidecars, the reducer, `svs render` and the two-command CLI, golden screenshots on lavapipe.
- `scripts/ci.sh` (in `nix develop '.#ci'`) runs the contract checks, `cargo fmt --check`,
  clippy with `-D warnings` and the Rust tests. `scripts/gui-smoke.sh` opens `svs view` on
  `testdata/stores/fake_multigrid.svs.h5` under Xvfb. Heavy jobs (real conversions, real-case tests) go through
  `scripts/heavy`, a machine-wide lock.

## 8. Toolchain

Python ≥ 3.13 with uv (`uv run`; dependencies in `pyproject.toml`, lint `ruff`, types `ty`,
`deptry`). Rust edition 2024 from nixpkgs pinned by `flake.lock` (no rustup); wgpu and the
egui family exact-pinned and upgraded together. HDF5 from nixpkgs via pkg-config. On the
non-NixOS workstation `nix/hostgl.sh` exposes only the host NVIDIA ICD and driver libraries
to the Nix Vulkan loader; the runtime library path goes into `SVS_RUNTIME_LD_PATH` and is
applied by `nix/with-runtime` to the Rust process only, so uv's Python never loads Nix-glibc
libraries. `Cargo.lock`, `flake.lock` and `uv.lock` are committed.

## 9. Decision log

Sizes are from `sim-vis-3d info` and the `prepare` reports (3 workers, `--memory-gb 8`, i7-9700
workstation). The compression ablation (2026-12-05; local case `vol_ref.ssi`, 250 × 161 × 161
× 71, and RCH `vel.ssi`, 900 × 401 × 451 × 77) is in git history under `benchmarks/compression/`.

1. **Velocity magnitude only.** One field, no components, no signed or horizontal field, no
   time series or receivers: the tool is display-only, and three components were larger and
   worse for the magnitude (ablation: u8 xyz 445 MB vs magnitude-type fields 282 MB on the
   local case).
2. **8-bit log codes, 4 decades.** u8 + zstd with a predictor kept colour errors at p99 ≈ 1
   level; 10 bits cost +55 % for 0.6 levels; 6 bits gave 9.5 levels; D = 2 or 3 failed the
   lowered-range basin views.
3. **zstd-3 with chunk-local predictors, no lossy coder.** SZ3 was about 3× smaller but needs
   a GPL-3.0 crate, decodes about 4× slower (49 vs 12 ms per RCH frame on 8 threads) and does
   not build for the web; ZFP on codes was larger than u8 + zstd (598/509 MB) or blocky; video
   codecs had unbounded block-edge errors and no random access; lz4 +72 %, blosc+bitshuffle
   +87 %, zstd-9 −4 % at half the speed, key-frame deltas −2 % with 10× slower seeks.
4. **Pyramid and cube chunks.** A frame never costs more than the chunks its visible planes
   touch at the screen's resolution: 2× levels to ≤ 2 M values (+≈ 15 % of level 0), chunks
   `(1, 64, 64, 32)` so a plane touches about N^(2/3) of a frame's chunks.
5. **Finest stored spacing 200 m**, decimating finer input by the centred filter, which keeps
   node positions (the block mean put values (f − 1)h/2 off).
6. **Every SW4 frame by default; `small` is a 0.5 s per-node maximum.** At 0.5 s plain
   subsampling strobes; the window maximum gives a flicker-free envelope at about a fifth of
   the size (RCH 618 → 92 MB before the slab).
7. **Noise-aware floor.** `max(vref·10⁻⁴, ZFP tolerance)`: 2e-5 m/s (ZFP rounds to 1.53e-5)
   leaves 3.0 decades on RCH; 1e-4 (6.1e-5) leaves 3.6 on the local case.
8. **Volume from level 1, Vs as codes.** On RCH `/vol0` was 77 % of the bytes while the
   viewer mostly draws faces at level 1 or coarser: 2525 → 456 MB (`/material` 131 → 0.5 MB),
   `prepare` 428 → 294 s, SW4-rigidity moment identical; `small` 618 → 92 MB.
9. **All grids** (ucgmsim/sw4 PR 49, `ssioutput grids=all mode=mag`): stock SW4 wrote only the
   top grid, and all-grid volimages would be ≈ 17 GB per dump uncompressed. The lower grids of
   the production stack hold about half the top grid's points and their pyramids less.
10. **Level-0 slab to 3 km** (user decision): RCH 456 → 1212 MB (slab 21 of 77 layers, to
    2852 m, 753 MB), 294 → 325 s, 2.4 GB peak RSS.
11. **Lower curvilinear grids** are separable with their own fit (parent stack: fit error
    0.0005 m; e₁ − ē₁ = 0.628 (e₀ − ē₀)); drawn against grid 0's elevation they match SW4's z to
    0.001 m across the 1306–2986 m interface. Deep thin grids get the levels their volume level
    needs (`rch_allgrids` grid 1: 214 → 62 MB).
12. **Codec registry and a sampled range.** Defaults measured per chunk against
    `kdiff+zstd`/`zstd`: 0.835 (volume) and 0.610 (surface). The range pass reads every 8th time
    block: vclip exact on RCH, the parent stack and all grids, 0 clipped; vref −0.8 %, −1.4 %,
    −28 % (it only moves the floor). RCH 1212 → 1008 MB and 325 → 252 s; parent 1472 → 1218 MB;
    all grids 1484 → 1226 MB; decode speed within ±15 % of `kdiff+zstd`.
13. **Code step 3 by default** (user decision): at most one code of error. RCH 1008 → 779 MB,
    parent stack 1218 → 933 MB; the step-3 parent store renders the Hāwea Flat basin section at
    t = 38 s and 70 s within 5/255 per channel of the lossless one.
14. **Load time at production scale** (`scale.svs.h5`, grid 0 3261 × 1541 × 18): lazy chunk
    tables (opening no longer reads ≈ 80 MB of rows), the store opened in parallel with the
    GPU device, engine start 63 → 18 ms warm; cropped reads took close-up playback from 26 to
    79 frames/s (3.0 M → 2.2 M values a frame, 148 → 9 MB/s read). The benchmark harness
    (`load_bench`, the scale-store generator) has since been removed; these numbers are historical.
15. **One store layout, one moment-rate curve** (2026-12-06): single-grid stores use
    `/grids/0` like any other; format 2, legacy codecs, the `predictor` attribute, float
    material, the velocity pattern check, signed display kinds and the curve choice are gone.
16. **No agent API** (user decision, 2026-12-06): `svs serve`, `svs ctl`, `svs check-store`
    and the HTTP server are gone. A stateless `svs render` call costs about 0.25 s, and a
    server saved only about 0.3 s a picture while bringing back process lifetime, protocol
    and state-sync code. An open window can no longer be driven from another terminal.
17. **No schema JSON** (2026-12-06): `schema/svs-format.json`, its generator, `sim-vis-3d
    schema` and the schema-driven validator (1,642 lines) are gone; their consumer, Rust code
    generation, went earlier, and the Rust constants are checked against the fixture stores.
    `verify` (`store/verify.py`) derives the expected datasets from `format.py` and the stored
    layouts directly, and adds a chunk-table bound against the file size and a sampled decode.

### Storage policy for the 200 m top grid

Measured on the parent stack (`rch-allgrids/output_parent/all_mag.ssi`, 900 frames, 60
sampled), projected by node count to the production grids and 1500 frames (pessimistic: this
run's energy everywhere), at code step 1 (step 3 is about a quarter smaller). The surface is
always 200 m.

| Policy | This run | Production, 0.1 s | Production, 0.5 s envelope |
|---|---|---|---|
| P0: all layers at 200 m plus a (2,2,1) level (the 3 km slab default) | 1,216 MB | 58.9 GB | 12.0 GB |
| P3: 2.0 km slab at 200 m, 400 m below | 875 MB | 43.1 GB | 8.7 GB |
| P2: 1.5 km slab | 794 MB | 39.3 GB | 8.0 GB |
| P1: 1.0 km slab | 738 MB | 36.7 GB | 7.4 GB |
| P5: 400 m laterally, every layer, plus a 0.5 km slab | 764 MB | 37.9 GB | 7.6 GB |
| P4: 400 m laterally, every layer | 646 MB | 32.5 GB | 6.5 GB |
| P6: 400 m in all directions | 562 MB | 27.2 GB | 5.5 GB |

The slab mode also keeps the whole level 1 (10–20 % above P1–P3; P3 that way 1,024 MB /
50.0 GB). In a section through the Hāwea Flat basin at 38 s, P3 is indistinguishable from
full resolution in the sediment; P4 merges the basin's two lobes and lowers the peak 14 %; P5
restores them in the top 0.4 km; P6 is one diffuse plume with the peak 22 % lower. The default
stays the 3 km slab.
