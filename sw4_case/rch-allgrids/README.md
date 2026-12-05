# RCH all-grid rerun: the cut-down Fiordland case with `ssioutput grids=all mode=mag`

> **Removed from the tree (2026-12-06):** the study scripts, check outputs, gate scripts,
> overhead inputs and large run logs this README cites are in git history (commit
> `c2bc3d6`); the inputs and job scripts needed to rerun the case are kept.

This reruns `sw4_case/rch` (read its README first: Fiordland Mw 5.15, cut-down domain, source,
material, receivers) on RCH on 2026-12-05 with the SW4 branch `ssioutput-all-grids`
(ucgmsim/sw4 PR 49, commit e8da5b05).

**Read first: which grid stack the production run used.**
- **Production (`output/`) uses the FALLBACK stack**, the same one as `sw4_case/rch`: one 200 m
  curvilinear grid to 14 km, then Cartesian grids. It does **not** use the parent's stack.
- **The reason is a bug in my in-job gate (`gate.py`), not in SW4.** It expected a `z first`
  attribute on curvilinear grids. That attribute only exists on Cartesian grids, so the gate
  raised `KeyError` and fell back.
- **The smoke run (`output/smoke/`, 4 s, no prefilter) does use the parent's natural stack**,
  with two curvilinear grids. Its output checks out (section D). `gate.py` is fixed, and run on
  that smoke it chooses the parent stack (`gate_parent.json`).
- **A parent-stack production run is ready but was never submitted**, because the 4-job budget
  was used up (section G).

## A. Build (job 595524; binary `/scratch/jobs/jfa92/sim_vis_3d/sw4-allgrids/build/bin/sw4`)

- **Source:** `git clone --branch ssioutput-all-grids https://github.com/ucgmsim/sw4`, at
  e8da5b052544 (the same as the local checkout and the PR head).
- **Settings copied from the production spack build** of `sw4@git.5b31a786 /vgue2hq`:
  - CMake options from `.spack/spack-configure-args.txt` and the cmake line in
    `spack-build-out` (`logs/production_cmake_line.txt`).
  - `-DUSE_DOUBLE=OFF` (single precision), `SW4_TARGET=hpc3-genoa`, and
    `SW4_EXTRA_RELEASE_FLAGS=-mprefer-vector-width=256`. Compile flags are identical:
    `-O3 -march=znver4 -mtune=znver4 -funroll-loops ... -fopenmp`.
  - Compilers: GCCcore 14.3.0 `gcc/g++/gfortran` (spack's `SPACK_CXX`); OpenMPI 5.0.8
    (`MPI_*_COMPILER`).
  - Dependencies: the same spack prefixes, used read-only. HDF5 1.14.6 `rq5j47r`, ZFP 1.0.1
    `wp6g6ef`, H5Z-ZFP 1.1.1 `nzyrlrw` (static), PROJ 9.7.0 `sy6pbwp`, FFTW 3.3.10 `mq7ujte`,
    OpenBLAS 0.3.30.
- **Commands:** the exact cmake/make lines are in `build_smoke.sbatch`
  (`cmake ... && make -j 96 sw4`). The logs are `logs/cmake.log` and `logs/make.log.gz`.
- **Differences from spack:**
  - Spack's compiler wrapper adds `-rpath` for every dependency. Here that is done with
    `CMAKE_EXE_LINKER_FLAGS`, which needs both `-Wl,-rpath,<dir>` and
    `-Wl,-rpath-link,<dir>`. The Gentoo-prefix `ld` (sysroot `/shared/prefix2025`) ignores
    `-rpath` when it resolves libproj's own dependencies (libtiff).
  - That cost two failed link jobs (595522, 595523). Job 595524 then built the binary but
    looked for it at `build/sw4` instead of `build/bin/sw4`.
- **`ldd`** (`logs/ldd.txt`): nothing missing. Every library resolves to the same spack prefix
  as the production binary, gcc-runtime included.
- **Parser:** `grids=all` and `mode=mag` are accepted. The log reports, for example,
  `ssioutput file=all_mag.ssi: grids=all (4 written), mode=mag, bufferInterval=10, buffer
  memory max 45.2 MB per rank, 654.8 MB total`.

## B. Inputs (`make_inputs.py`, `smoke.in`, `run.in`, `run_parent.in`)

- **Kept from `sw4_case/rch`:** the domain, source, sfile, supergrid, attenuation, prefilter
  (production only) and the 8 receivers.
- **Volume outputs:**
  - `ssioutput file=all_mag grids=all mode=mag depth=<domain bottom - 12000>`
  - `ssioutput file=top_vel grids=top mode=vel depth=3000`
  - Both use the interior box x 12–92 km, y 12–102 km, with `precision=4`, `dumpInterval=4`,
    `bufferInterval=10` and `zfp-accuracy=2e-5`.
- **Other outputs:** three material volimages, the `topo`, `surf_vs` and `surf_pgv(z)` images,
  and the receivers.
- **Grid stacks:**
  - Parent: `refinement zmax=3000, 25000`, `topography zmax=9016.30517578125`, verbatim.
  - Fallback: `refinement zmax=25000, 16000`, `topography zmax=14000`.
- **Time step:**
  - Production (fallback): cfl 1.14180876287, dt 0.025 s, 3600 steps plus 358 pre-roll
    steps.
  - Parent stack: the smoke gives dt_cfl 0.0278732646 at cfl 1.3, so cfl 1.165991828 gives
    dt 0.025 and frames every 0.1 s.

| stack | grid | h | nx×ny×nz | z | type | points |
|---|---|---|---|---|---|---|
| **production (fallback)** | 3 | 200 | 521×573×77 | surface–14000 | curvilinear | 22.99 M |
| | 2 | 200 | 521×573×11 | 14000–16000 | Cartesian | 3.28 M |
| | 1 | 400 | 261×287×24 | 16000–25200 | Cartesian | 1.80 M |
| | 0 | 800 | 131×144×29 | 25200–47600 | Cartesian | 0.55 M (total 28.62 M) |
| **smoke (parent)** | 3 | 200 | 521×573×18 | surface–(1306…2986) | curvilinear | 5.37 M |
| | 2 | 400 | 261×287×18 | (1306…2986)–9016.3 | curvilinear | 1.35 M |
| | 1 | 400 | 261×287×41 | 9016.3–25016.3 | Cartesian | 3.07 M |
| | 0 | 800 | 131×144×29 | 25016.3–47416.3 | Cartesian | 0.55 M (total 10.34 M) |

**Note on the parent stack:** the curvilinear–curvilinear interface is **not flat at 3 km**.
SW4 places it between the topography and the 9016 m flat bottom. Here its z runs from 1306 to
2986 m. The domain bottom is 47416.3 m, not 47600 m, because the interfaces are offset by
the 16.3 m.

## C. The file: `output/all_mag.ssi` (production, 2 344 534 599 B)

**Root attributes:**

| attribute | value |
|---|---|
| `number of grids` | int [4] |
| `grids` | int [0, 1, 2, 3] |
| `top grid` | [3] |
| `grid layout` | string |
| `grid index` | 3 |
| `curvilinear` | **int [1]**, not a string |
| `grid spacing` | [200.0] |
| `origin` | [12000, 12000, 0] |
| `index start` | [61, 61, 1] |
| `index count` | [401, 451, 77] |

**Datasets.** All `mag ijk layout` datasets are float32, (frame, i, j, k) with k fastest, ZFP
filter 32013.

| path | shape | chunks | stored B | attrs (`grid spacing`, `origin`, `index start`, `z first`/`z last`) |
|---|---|---|---|---|
| `/mag ijk layout` | (900, 401, 451, 77) | (10,128,96,77) | 1 787 036 886 | 200; (12000,12000,0); (61,61,1); none (curvilinear) |
| `/z coordinates` | (401, 451, 77) float32, contiguous, uncompressed | – | 55 702 108 | z −2538.6 … 14000 |
| `/grid2/mag ijk layout` | (900, 401, 451, 11) | (10,128,96,11) | 263 742 151 | 200; (12000,12000,14000); (61,61,1); 14000 / 16000 |
| `/grid1/mag ijk layout` | (900, 201, 226, 24) | (10,64,48,24) | 183 842 918 | 400; (12000,12000,16000); (31,31,1); 16000 / 25200 |
| `/grid0/mag ijk layout` | (900, 101, 114, 14) | (10,32,24,14) | 54 072 690 | 800; (12000,12000,25200); (16,16,1); 25200 / 35600 |

**Legacy root datasets:**
- They are `ESSI xyz origin` (12000, 12000, 0), `ESSI xyz grid spacing` 200, `time start` and
  `timestep` 0.025, `Grid lon-lat origin` and `Grid azimuth`.
- They are float64 datasets, but the values are float32-rounded. Take lon/lat/az from
  `run.in`.

**Attributes:**
- **Group attributes:** the same keys as the root group, minus `grids`, `number of grids`,
  `top grid` and `grid layout`.
- **`curvilinear`:** an int, 0 or 1.
- **`z first` / `z last`:** only on Cartesian grids. On a curvilinear grid, `origin[2]` is
  not a depth. It is 0 on the root group, and 2153.02 on the smoke's grid2 (where it is
  meaningless). Use `z coordinates` instead.

**Node positions:** node (i, j, k) of grid g is at x = 12000 + h_g·i, y = 12000 + h_g·j.
- Cartesian grids: z = `z first` + h_g·k.
- Curvilinear grids: z = `z coordinates`[i, j, k]. It is positive down, with z = 0 at sea
  level.

**Lateral windows:**
- Every grid starts at (12000, 12000). Its index window snaps outwards to its own nodes:
  `i_start = floor(xmin/h) + 1`, `i_end = ceil(xmax/h) + 1`.
- So 200 m grids cover 12–92 × 12–102 km, and 400 m grids cover the same box.
- The 800 m grid has 114 j nodes, reaching y = 102.4 km: one column beyond the finer grids.
  Its last column has no fine partner.

**Vertical windows:**
- The top grid writes all 77 layers.
- `depth=35600` makes grid 0 write its layers down to 35600 m, the first at or below depth:
  14 layers, 25200–35600 m. That is the interior bottom (domain bottom 47600 m minus the
  12 km sponge).

**Interface layers are duplicated:** the finer grid's last k and the coarser grid's k = 0 are
the same physical nodes.
- Where the refinement ratio is 2 (1/0), every other fine node coincides with a coarse node.
- Where the ratio is 1 (3/2), every node coincides.

Checked over the first 50 frames (`check_run.json`):

| interface | coincident nodes | max abs Δ of mag (m/s) | z |
|---|---|---|---|
| 3 (curv, k=76) / 2 (k=0) | 401×451 | 1.8e-6 | 14000 = 14000 everywhere |
| 2 (k=10) / 1 (k=0) | 201×226 | 2.0e-6 | 16000 = 16000 |
| 1 (k=23) / 0 (k=0) | 101×113 | 1.9e-6 | 25200 = 25200 |

All of these are below the ZFP tolerance of 2e-5.

**Frames:**
- Frame n is at t = (n + 1)·4·0.025 = 0.1(n + 1) s: 900 frames, 0.1–90.0 s. There is no
  t = 0 frame, and every grid has the same frame axis.
- The prefilter pre-roll steps (from −8.95 s) are not written.

**`output/top_vel.ssi`** (1 105 485 890 B):
- It is the legacy layout (no grid attributes): `vel_{0,1,2} ijk layout` (900, 401, 451, 16),
  chunks (10,128,96,16), plus `z coordinates` (401, 451, 16).
- `depth=3000` gives ceil(3000/200)+1 = 16 layers: curvilinear layers, not "3 km".
- **|vel| against `mag`:** over the first 50 frames and the 16 common layers, max |Δ| is
  5.1e-6 m/s (p99 5.9e-7). The peak is 0.018. `z coordinates` are identical.

**Material and topography for each grid:**
- **`output/material.cycle=0000.{s,p,rho}.3Dimg`:** 206 MB each, 4 whole-domain patches
  (sponge included), coarsest first. The layout is exactly as in `sw4_case/rch` C.2.

  | patch | h (m) | zmin (m) | type |
  |---|---|---|---|
  | 0 | 800 | 25200 | Cartesian |
  | 1 | 400 | 16000 | Cartesian |
  | 2 | 200 | 14000 | Cartesian |
  | 3 | 200 | – | curvilinear, 521×573×77, z after the data |

- **Mapping to the volume:** volimage patch p is volume grid p. Its node (I, J) maps to volume
  (i, j) = (I − (index start − 1)): offset 60 at 200 m, 30 at 400 m, 15 at 800 m.
- **In the smoke's volimages:** patch 2 (400 m) is curvilinear too, and its z is stored after
  the data as well. `read_volimage` reads both curvilinear patches.
- **`topo` / `surf_vs` images:** 521×573, on the top grid.
- **Use `z coordinates[..., 0]` for the surface the waves saw.** It is SW4's smoothed surface,
  not the raw DEM surface in `topo` (see `sw4_case/rch` C.1).

## D. Smoke run on the parent stack (`output/smoke/`, job 595525 step 0)

**The two curvilinear grids are written correctly** (`check_smoke.json`, all 36 frames):
- **3/2 (curvilinear–curvilinear):**
  - All 201×226 coincident nodes match. Grid 3's k = 17 has z 1306.038–2986.166 m and grid
    2's k = 0 has 1306.038–2986.166 m; max |Δz| is 2.4e-4 m (float32 rounding).
  - Max |Δmag| is 1.7e-6 m/s, with a peak of 3.9 m/s (unfiltered smoke).
- **2/1:** z 9016.3047 on both sides; max |Δmag| 2.5e-6.
- **1/0:** z 25016.3047 on both sides; max |Δmag| 1.8e-6.
- **`top_vel` |vel| against `mag`:** max |Δ| 6.4e-6, identical z.
- **Start-up:** bufferInterval 10 as set. Buffer memory is 16.0 MB per rank (233 MB total)
  for `all_mag` and 22.9 MB per rank (331 MB) for `top_vel`.
- **Chunks:** (10,128,96,18), (10,64,48,18), (10,64,48,41), (10,32,24,15).

## E. Receivers against the volume (production, all 900 frames; `check_receivers_run.json`)

**Surface receivers:** the 7 `depth=0` receivers sit on top-grid nodes k = 0 (the same nodes
as `sw4_case/rch` E). Their |v| from the three components matches `mag`:

| receiver | max abs Δ (m/s) | receiver peak (m/s) |
|---|---|---|
| SRC | 9.2e-7 | 7.8e-3 |
| VALLEY | 1.1e-6 | 2.5e-3 |
| RIDGE | 8.6e-7 | 2.2e-3 |
| PEAK | 7.7e-7 | 2.3e-3 |
| BEDGE | 8.4e-7 | 1.0e-3 |
| BDEEP | 1.1e-6 | 2.6e-3 |
| WAKA | 8.8e-7 | 6.1e-4 |

**SRC9KM (z = 9000):** it lies in the top (curvilinear) grid at node (141, 47, 51), z 9000.8.
Max |Δ| is 6.8e-7 against a peak of 3.0e-2.

**Times** match to 1.3e-6 s.

**In the smoke (parent stack)**, SRC9KM falls in curvilinear grid 2 (400 m). Its x = 40200 is
not a 400 m node, so SW4 snaps it and there is no exact volume node to compare. Not checked.

## F. Cost (job 595525 step 1, production; 1 node, 24 ranks × 4 threads = 96 cores)

| | earlier `sw4_case/rch` (595163) | this run (fallback stack, same grid) |
|---|---|---|
| SW4 wall | 21 min 16 s = 34.0 core-h | 21 min 06 s = 33.8 core-h |
| time stepping | 1254 s | 1231.5 s |
| ESSI time (max rank) | 63.2 s = 5.0 % | **77.4 s = 6.3 %**, for both outputs together (`all_mag` 4 grids plus `top_vel`) |
| volume per frame | 3.97 MB (vel ×3, top grid) | `all_mag` **2.54 MB**: top 1.99, g2 0.293, g1 0.204, g0 0.060; `top_vel` 1.22 MB |
| compression ratio | 42.1 | `all_mag`: top 28.1, g2 27.2, g1 21.3, g0 10.7; `top_vel` 28.6 |
| MaxRSS (largest task) | 0.91 GB | 0.92 GB (smoke: 0.62 GB) |

**Why the ratio is lower than before:** probably because the magnitude compresses worse than
signed components (it has kinks where the components cross zero). This was not tested.

## G. Budget, files, what is not done

**Jobs:**

| job | what happened | cost |
|---|---|---|
| 595522 | compiled, link failed | 3:04 = 4.9 core-h |
| 595523 | link failed (`-rpath` only) | 0:17 = 0.45 core-h |
| 595524 | built, then checked the wrong binary path | 0:17 = 0.45 core-h |
| 595525 | smoke + gate + production | 22:56 = 36.7 core-h |

That is **about 42.5 core-hours** and all 4 submissions.

**Not done:** a parent-stack 90 s production run. It is ready on RCH:
- `cd /scratch/jobs/jfa92/sim_vis_3d/allgrids && sbatch run_parent.sbatch`
- It runs SW4 on `run_parent/run_parent.in` (cfl 1.165991828241, dt 0.025, frames 0.1 s),
  writing to `run_parent/output_run/`.
- Expected about 10 min and about 16 core-hours. It must finish before the 7 December outage.

**Files:**
- **Remote originals:** `/scratch/jobs/jfa92/sim_vis_3d/allgrids/{smoke,run}/`, the build in
  `/scratch/jobs/jfa92/sim_vis_3d/sw4-allgrids/`.
- **`.gitignore`:** it covers `*.h5` but **not** `output/*.ssi`, `*.3Dimg` or `*.txt`. It was
  left unedited.

## H. Parent-stack production run (job 595526, 2026-12-06)

The run that section G left undone, submitted unchanged (`run_parent.sbatch` on
`run_parent/run_parent.in`). Copied locally: `output_parent/` (2.4 GB, git-ignored),
`parent_sw4_run.log`, `parent_run_parent.in`, `parent_slurm-595526.out`,
`parent_timers_run_parent.csv`.

**Cost:** COMPLETED, 1 node n18, 24 ranks × 4 threads = 96 cores. Job wall 10:48 = 62 208
core-s = **17.3 core-h**. SW4 wall 634 s (parse_input 28.6 s, time stepping 602.0 s for 3958
steps). MaxRSS (largest task) 0.63 GB.

**ssioutput time:** max rank 62.3 s (`Max wallclock time to open/write ESSI`) = **10.4 %** of
time stepping, for `all_mag` (4 grids) and `top_vel` together. The fallback run spent 77.4 s =
6.3 %: less absolute time here, but a larger share because stepping is half as long.

**Grid stack** (as the smoke, section B/D; 10.34 M points in total):

| grid | h | type | points (whole grid) | written shape (frame, i, j, k) | z | stored B | B/frame | ratio |
|---|---|---|---|---|---|---|---|---|
| 3 | 200 | curvilinear | 5.37 M | (900, 401, 451, 18) | −2538.6 … 2986.5 | 637 919 468 | 0.709 MB | 18.4 |
| 2 | 400 | curvilinear | 1.35 M | (900, 201, 226, 18) | 1306.0 … 9016.3 | 160 290 420 | 0.178 MB | 18.4 |
| 1 | 400 | Cartesian | 3.07 M | (900, 201, 226, 41) | 9016.3 – 25016.3 | 327 021 856 | 0.363 MB | 20.5 |
| 0 | 800 | Cartesian | 0.55 M | (900, 101, 114, 14) | 25016.3 – 35416.3 | 54 026 136 | 0.060 MB | 10.7 |

`all_mag` is **1.31 MB per frame** (fallback run 2.54 MB); `top_vel` 1.21 MB per frame (vel ×3,
16 layers, legacy layout). Plus `z coordinates` for grid 3 (13.0 MB) and grid 2 (3.3 MB).
Chunks as in the smoke. Frames are 0.1–90.0 s (dt 0.025, dumpInterval 4), 900 per grid.

**Files:** `all_mag.ssi` 1 195 686 819 B, `top_vel.ssi` 1 099 013 457 B, three volimages
68 248 553 B each, four surface images 1.26 MB each, 8 receivers.

**Checks:**
- `check_parent_ssi.json` (first 50 frames): all four grids present with the shapes and
  attributes above (`curvilinear` int, `z first`/`z last` on Cartesian grids only, index
  starts 61/31/31/16).
  - 3/2 curvilinear–curvilinear: 201×226 coincident nodes, z 1306.038–2986.166 on both sides,
    max |Δz| 2.4e-4 m; max |Δmag| 1.7e-6 m/s (p99 6.3e-7, peak 0.010).
  - 2/1: z 9016.3047 both sides; max |Δmag| 2.6e-6. 1/0: z 25016.3047; max |Δmag| 1.7e-6.
  - `top_vel` |vel| against grid 3 of `all_mag` (16 layers): max |Δ| 5.0e-6 (p99 6.0e-7,
    peak 0.018); identical z.
- `check_parent_receivers.json` (all 900 frames): the 7 surface receivers sit on grid 3 k = 0
  and match `mag` to ≤ 1.1e-6 m/s (peaks 6.1e-4 … 7.8e-3), times to 1.3e-6 s. SRC9KM lies in
  curvilinear grid 2; x = 40200 is not a 400 m node, so the script compares against a nearby
  node (i 70, k 17, z 9016.3) and the 3.4e-3 difference (peak 3.7e-2) is a position offset,
  not an error. Not a valid check, as predicted in section E.
