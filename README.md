# sim-vis-3d

A display-only 3D viewer for SW4 earthquake simulations. Two parts:

- `sim-vis-3d` (Python, `src/sim_vis_3d/`): converts one SW4 run (the `.ssi` volume
  output, the material volimages and optionally the `rupture_generator` fields file) into a
  self-contained display store, `*.svs.h5`.
- `svs` (Rust, `crates/`): reads only the store. `svs view` opens a window, `svs serve` runs
  the same session headless, and both expose a local HTTP API that `svs ctl` (or an agent)
  drives.

**What it is not.** The store holds one field: the velocity magnitude
`sqrt(vx² + vy² + vz²)`, log-companded to 8-bit codes. There are no components, no
displacement, no time series at a point and no receiver data. A pick is a marker with a
position label. The plot under the view is the rupture's moment rate. Figures made with it
are demonstrative, not quantitative; analysis belongs on the SW4 output itself.

See [docs/viewer.md](docs/viewer.md) (controls, agent API), [docs/store.md](docs/store.md)
(store contents, size levers, measured sizes) and [DESIGN.md](DESIGN.md) (decision record;
Part IV, §23–§35, overrides earlier parts).

## Quick start

The environment is a Nix flake (Rust toolchain, Vulkan through the host NVIDIA driver,
`svs` on PATH) plus uv for Python. `uv run` creates the Python environment on first use.

```sh
# 1. Convert a run (the local Canterbury case, about 26 s with 3 workers)
uv run sim-vis-3d prepare sw4_case/sw4_case.in \
    --ssi sw4_case/output/vol_zfp_acc1e-4.ssi \
    --rupture sw4_case/inputs/rupture/rupture.h5 \
    -o .scratch/stores/local.svs.h5 --workers 3 --memory-gb 8 --overwrite
uv run sim-vis-3d info .scratch/stores/local.svs.h5

# 2. Open the window (or `svs serve STORE` for no window; it prints URL, token, discovery file)
nix develop --command svs view .scratch/stores/local.svs.h5

# 3. From another terminal: drive the running session and take a screenshot
nix develop --command svs ctl time 12 --wait
nix develop --command svs ctl cut depth hi 4 --wait
nix develop --command svs ctl view map --wait
nix develop --command svs ctl screenshot -o shot.png --size 1600x1000
```

`svs ctl` finds the newest running session through its discovery file, so no URL or token
is needed. Step 3 was checked against `svs serve` on the local store; `svs view` has not yet
been run on a real desktop session (see Known limitations). Run `prepare` for
production-sized runs as a Slurm job, not on a login node (`--workers` defaults to
`SLURM_CPUS_PER_TASK`, `--memory-gb` caps all processes, default 8).

## The SW4 side

Add one `ssioutput` line to the SW4 input. For the full domain (every refinement grid), use
the SW4 branch `ssioutput-all-grids` (ucgmsim/sw4 PR #49), as in `sw4_case/rch-allgrids/run.in`:

```
ssioutput file=all_mag grids=all mode=mag depth=35416.3 precision=4 dumpInterval=4 bufferInterval=10 xmin=12000 xmax=92000 ymin=12000 ymax=102000 zfp-accuracy=2e-05
```

- `grids=all mode=mag` writes every grid, and the magnitude only (a third of the bytes).
  `prepare --grids all` (the default) turns it into a multi-grid store (format 3).
- Plain stock-SW4 output also works: the top grid, three components
  (`ssioutput file=vel precision=4 dumpInterval=4 bufferInterval=10 ... depth=16000.0 zfp-accuracy=2e-05`,
  `sw4_case/rch/run.in`). The store then covers the top grid only (format 2).
- `precision=4` (SW4's default is float64). `depth=` defaults to 0 (one layer); always set it.
- `bufferInterval`: always set it when compressing. Unset (or 1), SW4 silently uses 100
  frames per rank, about 94 GB per node at production size.
- `dumpInterval` counts solver steps; the time step must divide the frame interval (0.1 s)
  exactly. See `sw4_case/README.md` (A.1, "Run design").
- `zfp-accuracy` is an absolute bound in m/s. ZFP rounds it down to a power of two
  (2e-5 becomes 1.53e-5, 1e-4 becomes 6.1e-5), and `prepare` uses that value as the
  store's floor: the lowest stored value is `max(vref·1e-4, tolerance)`, so no bytes go on
  SW4's own compression noise. 2e-5 m/s gave about three decades below vref on the RCH cases.

The wavefield is ground velocity for `rupturehdf5`/SRF sources even though SW4 labels it
"displacement" (`sw4_case/README.md`, "Read this first").

## Test cases and their stores

| Case | SW4 input | What | Store (`.scratch/stores/`, untracked) |
|---|---|---|---|
| local | `sw4_case/sw4_case.in` | Canterbury, flat surface, 161×161×71 at 200 m, 25 s | `local.svs.h5` (123 MB) |
| rch | `sw4_case/rch/run.in` | Fiordland Mw 5.15, curvilinear top grid to 14 km, 90 s, top grid only | `rch.svs.h5` (779 MB), `rch_step3.svs.h5`, `rch_small.svs.h5` |
| rch-allgrids | `sw4_case/rch-allgrids/run.in` | same event, four grids to 35.6 km, `grids=all mode=mag` | `rch_allgrids.svs.h5` (1226 MB) |
| rch-allgrids parent | `sw4_case/rch-allgrids/run_parent.in` | the production grid stack (two curvilinear grids) | `rch_parent.svs.h5` (933 MB), `rch_parent_step3.svs.h5` |

The large SW4 outputs are untracked; each case's README says where they came from.
Regenerate the stores with the commands recorded on the first line of each
`.scratch/stores/*.convert.log` (shown here without the `scripts/heavy /usr/bin/time -v`
wrapper):

```sh
R=sw4_case/rch/inputs/rupture/realisation_v1.h5
uv run sim-vis-3d prepare sw4_case/rch/run.in --ssi sw4_case/rch/output/vel.ssi --rupture $R \
    --material-dir sw4_case/rch/output -o .scratch/stores/rch.svs.h5 --workers 3 --memory-gb 8 --overwrite
uv run sim-vis-3d prepare sw4_case/rch-allgrids/run.in --ssi sw4_case/rch-allgrids/output/all_mag.ssi --rupture $R \
    --material sw4_case/rch-allgrids/output -o .scratch/stores/rch_allgrids.svs.h5 --workers 3 --memory-gb 8 --overwrite
uv run sim-vis-3d prepare sw4_case/rch-allgrids/run_parent.in --ssi sw4_case/rch-allgrids/output_parent/all_mag.ssi --rupture $R \
    --material sw4_case/rch-allgrids/output_parent -o .scratch/stores/rch_parent.svs.h5 --workers 3 --memory-gb 8 --overwrite
```

These commands use the default code step 3 (DESIGN.md §36); add `--code-step 1` for
lossless codes. The `*_step3` stores were made with an explicit `--code-step 3` before it
became the default and now duplicate `rch` and `rch_parent`. `rch_small.svs.h5` has no logged command; its
report says `--preset small` on the rch inputs, made by an older converter (before the
level-0 slab and the codec defaults). `rch_full`, `rch_kdiff` are older layouts kept for
comparison, `scale.svs.h5` is a synthetic store at production dimensions
(`scripts/make_scale_store.py`), and `allgrids_flat`/`allgrids_topo` are tiny multi-grid
fixtures from `allgrids_inputs/` (no logged command).

## Repository layout

- `src/sim_vis_3d/`: converter (`cli.py`; `store/format.py` is the format contract);
  `schema/svs-format.json` is generated from it; `testdata/` holds golden vectors and fixtures.
- `crates/`: `svs` (CLI), `svs-store` (reader), `svs-engine` (residency, levels of detail),
  `svs-render`, `svs-gui`, `svs-server` (HTTP API), `svs-session`, `svs-core`, `svs-schema`.
- `data/context/`: towns, stations, coast, lakes, rivers, roads, NZCVM basin outlines.
- `sw4_case/`: the SW4 test cases with READMEs; `scripts/`: `ci.sh`, fixture and scale-store
  generators, GUI smoke test; `flake.nix`: shells `default` (host NVIDIA), `lavapipe`, `ci`.

## Checks

```sh
uv run pytest                                                   # 821 passed, 1 skipped
SVS_EXPECT_ADAPTER=NVIDIA RUST_TEST_THREADS=2 nix develop --command cargo test --workspace  # 248 passed
nix develop '.#ci' --command scripts/ci.sh       # schema, golden, fmt, clippy, tests, wasm: passes
```

`SVS_EXPECT_ADAPTER` fails the GPU tests unless the adapter name contains the substring (no
silent software fallback); `RUST_TEST_THREADS=2` suits a shared machine. `scripts/ci.sh` runs
on lavapipe and sets `RUST_TEST_THREADS=2` itself. Store checks:
`uv run sim-vis-3d verify STORE` and `nix develop --command svs check-store [--deep] STORE`.

## Known limitations

- **The window is unverified on a real desktop.** `svs view` (KDE Wayland, NVIDIA) has not
  yet been opened on the user's session; everything above was checked headless
  (`svs serve`, screenshots, tests). Gate G1 in DESIGN.md §19 lists what to check.
- **`small` is an envelope.** Each stored frame is the per-node maximum of the magnitude
  over 0.5 s, not a snapshot; the viewer shows "envelope (max over 0.50 s)". It shows where
  energy is and how it decays, not wave motion. The only `small` store was made before the
  slab and codec changes; its size under the current defaults is not measured.
- **Sampled companding range.** vref and vclip come from every 8th time block (all blocks
  for runs under 32 blocks, or with `--exact-range`). vref was 28 % low on the parent stack;
  it only moves the floor, which on ZFP inputs is the tolerance anyway. Values above the
  estimated vclip are clipped to code 255 and counted in the report (`range.clipped`, 0 so far).
- **Oblique slices** exist in the API (`svs ctl cmd` with an `add_slice` oblique spec) but
  have no button or key in the window, and were not exercised for this guide.
- **Curvilinear grids** are stored in index space with the nominal spacing; the viewer
  rebuilds depths from a per-grid layer fit (matches SW4 to 1 mm on the parent stack).
- **rch_parent** has no SW4-rigidity moment (1296 rupture cells lie outside the material
  grid). `svs mcp` (MCP stdio server) exists but was not tested for this guide.
