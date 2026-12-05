# RCH cut-down SW4 case: Fiordland / Wanaka basin, real topography, real rupture

> **Removed from the tree (2026-12-06):** the study scripts, check outputs, gate scripts,
> overhead inputs and large run logs this README cites are in git history (commit
> `c2bc3d6`); the inputs and job scripts needed to rerun the case are kept.

A 90 s, 0.5 Hz-class SW4 run cut out of one of the realtime workflow's production
simulations. It is the "big, structured" test case for the viewer: NZCVM basins,
2.5 km of topographic relief and the real kinematic rupture. Everything here was run on
the RCH cluster on 2026-12-05 with the same SW4 binary and launch environment as the
production runs.

**Read first**
- **The wavefield is ground velocity (m/s).** The source is `rupturehdf5` (slip-rate
  pulses), so SW4's "displacement" (`vel_0/1/2 ijk layout`, receivers with
  `variables=displacement`) is velocity. `surf_pgv` (`hmax`) is horizontal PGV and
  `surf_pgvz` (`vmax`) is vertical PGV.
- **The top grid is curvilinear.** The `.ssi` and the material images follow the
  topography. Layer k is **not** a constant depth. Section C says how to get z.
- **Large files** (`output/`, about 4.3 GB) are not in git. They are on RCH under
  `/scratch/jobs/jfa92/sim_vis_3d/run/output_run/`, which may be purged after the
  7 December 2026 outage.

## A. Parent run and why

**Parent:** cylc `realtime/run1`, cycle 16, resolution `0_5hz`.
- Event: GeoNet `2026p660160`, Mw 5.15, "40 km north-east of Milford Sound".
- Inputs: `/scratch/jobs/jfa92/cylc-run/realtime/run1/share/cycles/16/`
  - `0_5hz/sw4/input.in`
  - `0_5hz/velocity_model/sw4.sfile`, 2.55 GB
  - `srf.h5` and `realisation.*`
- Log: `log/job/16/sw4_0_5hz/01/sw4.log`, Slurm job 559480.

**Why this run:**
- It is the only surviving run with a finite rupture and topography that still has
  both its sfile and its SRF on disk.
- The other surviving inputs do not fit:
  - Cycles 9 and 13 are M4.3 offshore events with tiny domains.
  - `joint_ruptures` are M6.8–7.8, with faults far too long for a cut-down box.
  - The topography-paper runs (`topography_1hz*`) were run elsewhere and their inputs
    were cleaned up; only the analysis remains on RCH.
- The rupture is shallow (top 7.6 km, bottom 10.4 km below the local surface) and small
  (3.6 × 3.6 km, dip 50°), so it fits in a ~100 km box.
- It sits in the Fiordland / Mt Aspiring mountains (≈2.9 km relief). Two NZCVM basins
  lie 50–80 km away: **Wanaka** (sediments to 938 m, surface Vs 509 m/s) and the
  northern arms of **Wakatipu**.
- The production model includes topography (`topography input=sfile`) and the NZCVM
  basin models (`TeAnau`, `Wakatipu`, `Wanaka` among the model globs).

**The parent's grid stack** (`grid h=800`, `refinement zmax=3000, 25000`,
`topography zmax=9016`, 397 × 253 × 60 base cells, 316.8 × 201.6 × 47.4 km):

| grid | h (m) | nz | z range | type |
|---|---|---|---|---|
| 3 (top) | 200 | 18 | surface to 3.0 km | curvilinear |
| 2 | 400 | 18 | 3.0 to 9.0 km | curvilinear |
| 1 | 400 | 41 | 9.0 to 25.0 km | Cartesian |
| 0 | 800 | 29 | 25.0 to 47.4 km | Cartesian |

The parent has 55.3 M points, dt 0.02742 s and 3395 steps for 93 s. It ran on
96 cores in 54 min.

**Consequence for production:** `ssioutput` writes only the top grid
(`ESSI3D::setup`, `g = mNumberOfGrids - 1`; checked at commit 5b31a786). With the
production stack, a volume reaches **only the top 3 km**:
- It would show basins, topography and the surface-wave field.
- It would show neither the rupture (7.6–10.4 km) nor the deeper body-wave field.

To capture rupture depth, production must give up the shallow curvilinear refinement.
A 200 m curvilinear grid to about 14 km roughly doubles the 200 m point count. Here
that was 23.0 M of 28.6 M points.

## B. How the cut was made

- **Same frame.** The projection (`tmerc`, lon_p 173, scale 0.9996), azimuth
  38.56092566° and base h = 800 m are the parent's.
- **Origin.** The new origin is the parent's SW4 point (x, y) = (118 000, 22 000) m.
  - Its lon/lat (167.782003965886, −44.602437579415) comes from
    `sim_vis_3d.geometry.Sw4Georef.sw4_to_crs`; the map-frame round-trip error is
    < 3e-8 m.
  - Both offsets are multiples of 200 m, so every top-grid node of the cut is a
    top-grid node of the parent.
- **Domain.** 104.0 × 114.4 × 47.6 km (SW4 rounds z to 47.6). The 12 km supergrid is
  the parent's, on all sides except the free surface.
- **Material and topography.** Read from the **parent's own sfile**, with no copy and
  no regeneration. SW4 georeferences an sfile by its own origin attribute, so a shifted
  grid reads it correctly; the log shows `mat-lon0 166.5081` either way.
- **Source.** The parent's `srf.h5`, copied to `inputs/rupture/srf_sw4.h5`.
- **Physics settings, as the parent:**
  - `attenuation maxfreq=0.5 bandwidth=12 phasefreq=0.5 nmech=2`
  - `prefilter order=4 passes=2 fc2=0.558235 type=lowpass`
  - `topography order=4 input=sfile`
- **Changed grid stack**, so the top grid reaches below the rupture:
  `topography zmax=14000`, `refinement zmax=16000, 25000`. A 200 m Cartesian slab at
  14–16 km is needed because SW4 needs at least 8 z points per grid; a first attempt
  with a 1 km slab (6 points) failed.

| grid | h (m) | nx × ny × nz | z range | type |
|---|---|---|---|---|
| 3 (top) | 200 | 521 × 573 × 77 | surface to 14.0 km | curvilinear |
| 2 | 200 | 521 × 573 × 11 | 14.0 to 16.0 km | Cartesian |
| 1 | 400 | 261 × 287 × 24 | 16.0 to 25.2 km | Cartesian |
| 0 | 800 | 131 × 144 × 29 | 25.2 to 47.6 km | Cartesian |

That is 28.6 M points in total.

- **Time.**
  - At cfl 1.3, dt_cfl = 0.0284636 s.
  - `developer cfl=1.1418087629` gives a provisional dt of exactly 0.025 s (it is ≤ 1.3,
    so stable), N = 3600 for t = 90 s, and `dumpInterval=4` → frames every
    **0.100 s exactly**.
  - SW4 adds 358 prefilter pre-roll steps from t = −8.95 s; these are not written to
    the volume.
  - `plan_run.py` computed all this from the smoke run.

## C. Grid, time and the curvilinear layout (the converter's input)

### C.1 The `.ssi` file (`output/vel.ssi`, 3.63 GB)

| dataset | value |
|---|---|
| `vel_{0,1,2} ijk layout` | (900, 401, 451, 77) float32. ZFP filter 32013, `zfp-accuracy=2e-5` m/s, chunks **(10, 128, 96, 77)** (`bufferInterval=10`; SW4 log "SSI ouput chunk sizes: 10 128 96 77"). vel_0 = v_x (along az 38.56°), vel_1 = v_y (az + 90°), vel_2 = v_z (**down**). m/s. |
| `ESSI xyz origin` | (12000, 12000, 0) m. **The z component is 0 and means "curvilinear layer k = 0", not z = 0.** |
| `ESSI xyz grid spacing` | 200 m. Horizontal spacing is exact. **Vertically it is only nominal** (see z below). |
| `z coordinates` | **(401, 451, 77) float32, uncompressed, contiguous**. The true SW4 z of every node in m: positive down, z = 0 at sea level (the sfile datum), so it is negative above sea level. It is written once, before the first frame (`ESSI3D.C`: `if (mEW->topographyExists()) write_topo`). |
| `time start`, `timestep` | 0.025, 0.025 s (stored as float32 values). |
| `Grid lon-lat origin`, `Grid azimuth` | 167.78199768, −44.60243607; 38.56092453. **Single-precision values**: the build is `precision=single`, so the origin is off by about 0.5 m. Take lon/lat/az from `run.in`. |

**Node (i, j, k)** is at x = 12000 + 200 i, y = 12000 + 200 j (SW4 m), and
z = `z coordinates[i, j, k]`.

Properties of z, checked on the file:
- **k = 0 is the free surface.**
  - `-z[:, :, 0]` is the elevation of SW4's grid surface, 20 to 2539 m in the volume
    window.
  - This is SW4's **smoothed** topography, not the raw sfile/DEM surface. The
    `topo` image (`imagehdf5 mode=topo`) reports the raw surface: 2 to 2828 m in the
    same window, and "Topo variation on comp grid: max 2661 m" for the whole domain.
  - Use `z[..., 0]` for the surface the waves saw.
- **k = 76 is the flat bottom of the curvilinear grid**, at z = 14 000 m exactly in
  every column.
- **Spacing.** z is monotone in k within each column. The spacing dz ranges from 136 to
  273 m: about 200 m on average, stretched under mountains. Columns are not uniform in
  k either, because SW4's grid generator blends the surface into the flat bottom.
- **Coverage.** `ssioutput depth=16000` asks for ceil(16000/200) + 1 = 81 layers. SW4
  caps that at the top grid's 77, so the volume is the **whole curvilinear grid**.
  Asking for depth = 14000 would have given 71 layers and silently dropped the bottom
  6.
- **Only the top grid is written.** The Cartesian grids below 14 km are never in the
  `.ssi`, and there is one `.ssi` grid per file.
- **Frames.** Frame n is at t = (n + 1) × 4 × 0.025 = 0.1 (n + 1) s: **900 frames,
  0.1–90.0 s**. There is no t = 0 frame. N = 3600 is a multiple of 4, so the
  last-frame overwrite quirk does not occur.

### C.2 Material images (`output/material.cycle=0000.{s,p,rho}.3Dimg`, 206 MB each)

- **Format.** `volimage` binary, as in `sw4_case/README.md` A.2.
  - Header `gridinfo = 1`, precision 4.
  - **Four patches, coarsest first.** Each is whole-domain and includes the sponge:

    | patch | h (m) | zmin (m) | shape | type |
    |---|---|---|---|---|
    | 0 | 800 | 25200 | 131×144×29 | Cartesian |
    | 1 | 400 | 16000 | 261×287×24 | Cartesian |
    | 2 | 200 | 14000 | 521×573×11 | Cartesian |
    | 3 | 200 | (meaningless, −1269) | 521×573×77 | curvilinear |

  - After all the data comes the z of **every curvilinear patch**: here only patch 3,
    521×573×77 float32, i fastest.
- **Mapping to the `.ssi`.** The top patch's node (I, J, k) is SW4 (200 I, 200 J). The
  `.ssi` window is I = 60…460, J = 60…510.
- **Checked:** the volimage z in that window equals the `.ssi` `z coordinates`
  **exactly** (max |Δ| = 0).
- **Material at cycle 0, in the `.ssi` window:**
  - Vs 509–3943 m/s
  - Vp 1807–6813 m/s
  - rho 1810–3003 kg/m³
  - The 500 m/s clamp shows as 509: SW4's attenuation correction raises Vs at
    `phasefreq`, as in the local case.
- **Surface images** (`imagehdf5`, 521 × 573, i fastest after transpose):
  - `surf_vs` (k = 0 Vs)
  - `topo` (raw surface elevation)
  - `surf_pgv` / `surf_pgvz` (at cycle 3600)

### C.3 Depth conventions (checked in the 5b31a786 source and the output)

- **Receiver `depth=`** is below the local surface (`topodepth=true`). The seven
  `depth=0` receivers match `.ssi` node k = 0 exactly (see E).
- **Receiver `z=`** is absolute. `SRC9KM` (`z=9000`) matches node (141, 47, 51), whose
  z is 9000.8 m.
- **`rupturehdf5` depths** are below the local surface:
  - Source: `readhdf5.C:1072`, `topodepth = true` for every SRF point.
  - Output check, not conclusive: the energy centroid of the first 0.1–0.8 s of the
    unfiltered smoke run lies at absolute z ≈ 8.1–8.4 km, under the hypocentre, where
    the grid surface is at about +1.2 km. The prediction is 7.8 km with topodepth and
    9.0 km without. The source spreading kernel and the growing rupture blur this, so
    it supports topodepth but does not prove it.
  - **Placing the rupture for display:** the fields file's depths (positive down, km)
    are below the local free surface. Absolute z = depth − elevation of the SW4 grid
    surface at that (x, y). This is DESIGN.md's PROVISIONAL P8.

## D. Rupture files (`inputs/rupture/`)

The parent's rupture was drawn by the workflow's `generate-rupture` (container
`cycles/16/build/runner.sif`, rupture_generator e5a23c9). It draws in the NZCVM medium
and wrote **only an SRF**; no fields file existed for cycle 16.

| file | what |
|---|---|
| `realisation.h5` | **fields DataTree** drawn by `draw_fields.py`, which is `generate_rupture` itself in the parent's container plus `write_fields`. The SRF drawn in the same run has **data identical** to the parent's `realisation.srf` (header comments excluded), and `rupture-generator realisation.h5 x.srf` in that container is also data-identical. It is in the **old layout (no `format_version`, no pulse samples)**, so `sim_vis_3d.rupture.read_rupture` refuses it. |
| `realisation_v1.h5` | the same, **repackaged as format_version 1** by `fields_v0_to_v1.py`. All old fields are unchanged. Pulses, areas and angles come from the SRF; the match is checked (onset 5e-8 s, slip 3e-8 m, centres 1.2 m). `read_rupture` reads it: Mw 5.149 with the generator's rigidity. The current rupture_generator (77be388) converts it back to an SRF equal to the parent's to float32 rounding (max rel 1.3e-7). Use this one with the viewer. |
| `realisation.srf` | the SRF from the same draw (data-identical to the parent's) |
| `srf_sw4.h5` | the parent's `srf.h5`, which SW4 read |
| `realisation.toml`, `realisation.geojson`, `realisation_input.json` | the rupture-generator input and fault, and the copy of the cycle's `realisation.json` it was drawn from |

**Note:** `rupture-generator realisation.toml` alone (either version) does **not**
reproduce the parent. It uses the TOML's 1D `[medium]` instead of NZCVM, giving
different Vs, rho and onsets. On RCH those attempts are kept as
`rupture/toml_1d_medium_*NOT_parent*`.

**Rupture geometry and hypocentre:**
- 36 × 36 cells of 0.1 km, strike 6.0°, dip 50°.
- Onsets 0–0.96 s; peak slip 0.46 m.
- Hypocentre at `.ssi` (i, j) ≈ (144.5, 45.1), world (X, Y) = (21.03, 40.91) km,
  9.0 km below the local surface (surface ≈ +1.2 km).

## E. Receivers

All are USGS text files with columns t, v_x, v_y, v_z (down), recorded every 0.025 s.
Each sits exactly on a `.ssi` node.

| name | .ssi node (i, j, k) | grid surface elevation | surface Vs | what |
|---|---|---|---|---|
| SRC | 141, 47, 0 | 1092 m | 1193 | rock, above the hypocentre |
| SRC9KM | 141, 47, 51 | (z = 9000.8 m) | – | at depth, near the hypocentre |
| VALLEY | 180, 139, 0 | 1065 m | 1107 | valley floor beside the ridge |
| RIDGE | 190, 161, 0 | 2079 m | 2086 | ridge crest on the source–basin path |
| PEAK | 281, 139, 0 | 2525 m | 2396 | highest node in the window |
| BEDGE | 235, 267, 0 | 452 m | 849 | first node inside the Wanaka basin outline on the source–basin path |
| BDEEP | 298, 415, 0 | 368 m | 509 | Wanaka basin, deepest sediments (938 m) |
| WAKA | 10, 388, 0 | 405 m | 578 | Wakatipu basin, northern arm |

**Check against the volume** (first 400 frames, 0.1–40 s):
- Volume node and receiver agree to **≤ 1.03e-6 m/s** at every receiver, below the ZFP
  tolerance of 2e-5. Relative to each receiver's peak that is 3e-5 to 1.5e-3.
- Times match to < 1e-6 s.

## F. Where to look (the four use cases)

Coordinates are `.ssi` (i, j); world X = (12000 + 200 j)/1000 km and
Y = (12000 + 200 i)/1000 km. `overview.png` shows the maps and the receiver traces.

1. **Basin resonance and coda: yes, clearly.**
   - BDEEP (298, 415):
     - The first arrival above 5 % of its peak is at 13 s.
     - Its **peak is at 37.8 s**, well after the direct S.
     - The 60–90 s RMS is **2.3e-4 m/s**, 10–20 times every rock site (1–2e-5).
     - RMS over 40–90 s is 0.19 of its peak, against ≤ 0.02 on rock.
   - In the volume: the Wanaka basin, i ≈ 240–330, j ≈ 330–450, top 1 km, from
     ~20 s to 90 s.
   - The PGV map shows amplification along the basin's lake arms (top right of
     `overview.png`).
   - WAKA (10, 388) is a weaker second basin, 0.09 of its peak over 40–90 s.
2. **Topographic path effects and scattering: yes.**
   - The source sits under the main divide. The whole window to i ≈ 330, j ≈ 250 is
     ridges and valleys with 1.5–2.5 km of relief.
   - Compare RIDGE (190, 161; 2079 m) with VALLEY (180, 139; 1065 m), 4.5 km apart:
     the peak is 2.2e-3 m/s at 12.5 s against 2.5e-3 m/s at 7.3 s. The ridge has the
     later and longer-lasting energy (40–90 s RMS/peak 0.016 against 0.011).
   - The PGV map shows the scattered, ridge-aligned pattern around the source in the
     first ~5–15 s.
   - The topography-only effect has not been isolated: there is no flat-surface twin.
3. **Wave guide in tomography: weak and unverified.**
   - The low-Vs (≈ 500–900 m/s) glacial valleys and lake troughs (yellow channels in the
     Vs map) are candidate surface wave guides.
   - Nothing here shows guided propagation. The rock-site coda is near the ZFP
     tolerance after ~60 s (G), and I did not look at the volume for it.
4. **Source propagation: limited.**
   - The rupture is small: 3.6 × 3.6 km, onsets 0–0.96 s, at 7.6–10.4 km below the
     local surface, under (i, j) ≈ (135–150, 38–55).
   - At 0.5 Hz with frames every 0.1 s the volume shows a radiating source, not a
     resolved rupture front. The zero-phase prefilter makes radiation start before
     t = 0 (pre-roll from −8.95 s), so frames 1–30 (0.1–3 s) show the source already
     radiating. I did not measure the precursor for this rupture.
   - SRC9KM peaks at 0.5 s (3.0e-2 m/s, the largest of the 8 receivers). Use the
     fields file's isochrones for the front itself.

## G. Cost (Slurm job 595163; 1 node n16, 24 ranks × 4 OpenMP threads = 96 physical cores)

| quantity | value |
|---|---|
| SW4 production step (`595163.2`) | **21 min 16 s wall = 34.0 core-hours** (96 physical cores; Slurm bills 192 hardware threads) |
| of which time stepping | 1254 s for 3958 steps (358 pre-roll + 3600) = 0.317 s/step; setup 16 s |
| **ssioutput cost** | SW4 `essi` timer **63.2 s** (max rank 64.0 s) = **5.0 %** of time stepping, **5.5 %** of the 3600-step main loop. That is 0.070 s per frame, or 0.0175 s per step. It includes file creation and the 55.7 MB `z coordinates` write (3.8 s, in the first 10 steps). |
| per-step overhead (smoke A/B, 141 steps, 4 s, no prefilter) | 0.303 s/step without ssioutput. With it the smoke gave 0.619 s/step, but 35 s of its 45 s `essi` time came in the first 10 steps. That one-off was slow there and not in production (3.8 s), cause not investigated (file-system variability on create is a guess). After that the smoke spent about 10 s on 4 buffer writes, about 2.5 s per 10-frame buffer, against about 0.66 s per buffer in production; also unexplained. The production non-essi rate (0.299 s/step) matches the smoke without ssioutput (0.303 s/step), so the production figure of about 5 % is the one to use. With a single production run it is an n = 1 measurement. |
| volume size | 3 571 219 050 B of compressed velocity = **3.97 MB per frame** (3 components), against 167.1 MB raw float32: **ratio 42.1**. Plus 55.7 MB of z. File 3.63 GB. |
| peak memory | per rank 0.70–1.00 GB (`numa_bind.sh` getrusage); sacct MaxRSS 0.91 GB (largest task). About 24 GB in total, against a 200 GB request. The ssioutput buffer is 10 × 3 × window × 4 B, about 0.2 GB in total. |
| I/O fraction | ESSI 5.0 % of stepping. Images and receivers 0.01 %. The log's "Max wallclock time to open/write ESSI hdf5 output" is 64.0 s. |
| projection to production | ssioutput cost scales with frames × window points. With ZFP at about 1e-3 of peak it is about 5 % of runtime and about 4 MB per frame per 14 M nodes. |

**Whole budget used on RCH:**

| job | what | wall | cost (96 cores) |
|---|---|---|---|
| 595161 | failed in 29 s: my script called `rupture-to-srf`, which does not exist in that container; SW4 never ran | 29 s | 0.8 core-h |
| 595162 | failed in 26 s: SW4 precondition, grid 2 had 6 < 8 z points | 26 s | 0.7 core-h |
| 595163 | smoke A + smoke B + production | 24 min 18 s | 38.9 core-h |
| **total** | | | **≈ 40 core-hours** |

An earlier `sbatch` was rejected at submission (48 ranks × 4 threads asked for 192
physical cores on a 96-core node) and never ran.

## H. Reproduce

On RCH, in `/scratch/jobs/jfa92/sim_vis_3d/` (copies of these scripts):

```sh
# environment: env.sh (modules GCC/14.3.0 OpenMPI/5.0.8-GCC-14.3.0; SW4 =
#   readlink -f cylc-run/realtime/run1/share/cycles/16/build/sw4
#   = /scratch/projects/rch-quakecore/realtime/builds/sw4/spack-prefix/spack/opt/spack/linux-x86_64_v4/
#     sw4-git.5b31a786c002d8d51a4f5d0510b7d70b634ebd95_2026.07.30-vgue2hqrn2ilfomab3rmrqj7vhboenpn/bin/sw4
#   spack sw4@git.5b31a786 /vgue2hq +zfp+hdf5+proj precision=single, h5z-zfp 1.1.1, zfp 1.0.1 (bsws=8), HDF5 1.14.6;
#   srun --mpi=pmix --cpus-per-task=4 --cpu-bind=cores numa_bind.sh, OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close)
mkdir -p inputs logs smoke run
cp cylc-run/realtime/run1/share/cycles/16/{srf.h5,realisation.json} inputs/
python3 make_inputs.py smoke smoke_a; python3 make_inputs.py smoke smoke_b
sbatch combined.sbatch      # smoke_a, smoke_b, plan_run.py (-> run/run.in, plan.json), production
# rupture fields file (login node, ~20 s, 0.3 GB):
C=/scratch/jobs/jfa92/cylc-run/realtime/run1/share/cycles/16
mkdir -p rupture/fields && cp $C/realisation.json rupture/fields/realisation_input.json && cd rupture/fields
APPTAINER_BIND="$PWD/../..,$C/build/nzcvm_data:/nzcvm" apptainer exec -c --pwd $PWD $C/build/runner.sif \
    python ../../draw_fields.py $PWD/realisation_input.json $PWD
```

Locally, from the repo root:

```sh
cd sw4_case/rch/inputs/rupture && uv run --no-project --with h5py --with h5netcdf --with xarray --with numpy \
    --with pyproj python ../../fields_v0_to_v1.py realisation.h5 realisation.srf realisation_v1.h5 && cd -
```

`smoke.sbatch` is the first, failed job script; `combined.sbatch` replaced it.

## I. Reader results (`check_local.json`)

- **`read_case(run.in)` works** and finds 8 receivers, rupture source, the ssi spec
  (dumpInterval 4, buffer 10, window, zfp-accuracy) and t_end 90.
  - **But `h_m` = 800**, the base (coarsest) `grid h=`, **not the 200 m top grid** the
    `.ssi` uses. A converter that takes h from `read_case` on a mesh-refinement input
    gets the wrong spacing. Use `SsiFile.header.h_m` (200).
- **`SsiFile`:**
  - It works and reports `has_z_coordinates=True`.
  - `z_coordinates()` returns (401, 451, 77).
  - `read()` returns the expected values. The ZFP plugin decodes through the repo's
    environment.
  - The header's origin z of 0 is "layer 0" here. `SsiHeader` does not say that z is
    nominal on a curvilinear grid.
- **`frame_times(header, 4)`:** 900 frames, 0.1–90.0 s, spacing 0.1 s exactly (to
  float32 dt).
- **`read_volimage`:** works on all three, giving 4 patches with the curvilinear z
  returned for the top patch.
- **`read_usgs`:** works on all 8.
- No reader raised an exception. I did not run `prepare` or the topography path of
  DESIGN §3; those were not in scope.

## J. Limitations

- **0.5 Hz-class content in a 200 m grid** (prefilter fc2 = 0.558 Hz). Frames at 0.1 s
  oversample the signal about 18 times.
- **Late rock-site coda is at the compression floor.**
  - The ZFP accuracy is 2e-5 m/s: about 1.1e-3 of the surface PGV peak (0.018 m/s) and
    6.6e-4 of the largest receiver value (0.030 m/s at depth).
  - After ~60 s the rock sites (1–2e-5 m/s RMS) are at or below that tolerance. Only
    the basin coda (≈ 2e-4) stands well above it.
  - For coda studies outside basins use a tighter tolerance; the size cost is not
    measured here.
- **The grid stack differs from the parent** (A, B). The material and topography are the
  parent's, but the 3–14 km part of the top grid is finer (200 m against the parent's
  400 m). This run is therefore not bit-comparable with the parent's waveforms.
- **The sfile and SW4 binary are read in place** from the parent cycle and the
  realtime build tree. If those are cleaned up, `run.in` stops working. The outputs
  themselves are complete.
- **`.gitignore`** covers `*.h5` and `*.srf` but **not** `sw4_case/rch/output/`. The
  `sw4_case/output*/` pattern does not match it, and `vel.ssi` and the `*.3Dimg` and
  `*.txt` outputs are not otherwise ignored. It was left unedited, as instructed.
- **Not verified:**
  - that SW4's rupture depths are topodepth on the output itself (C.3, suggestive only);
  - the cause of the slow first ESSI write in the smoke run;
  - any wave-guide behaviour.
