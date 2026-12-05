# SW4 test dataset for sim_vis_3d

A small, realistic SW4 run for the viewer:
- a Mw 5.9 kinematic rupture from `rupture_generator`;
- the NZCVM 3D model of the Canterbury basin under Christchurch;
- the wavefield on a 161 x 161 x 71 volume every 0.1 s for 25 s;
- Vs/Vp/rho/Qs on the same nodes;
- surface images and receivers.

This file covers:
- how SW4 writes 3D output, in enough detail to write a reader;
- how to reproduce the run;
- ZFP measurements and the production storage projection.

**Read this first:**
- **The 3D wavefield is ground velocity in m/s.** SW4's `ssioutput` datasets (`vel_0/1/2 ijk layout`) hold SW4's solution `u`. SW4 calls `u` "displacement", but with an SRF / `rupturehdf5` source each subfault is driven by its slip-*rate* function, normalised to unit integral (`readhdf5.C`), so `u` is velocity. The SW4 user guide says so: "when using a rupture file, the default SW4 time-series output is usually velocity instead of displacement". The data agree: near the fault the frames return to ~0 at late time (median final/peak 0.9 %) instead of keeping a static offset, and their time integral gives a ~0.1 m static offset. The volume matches the `variables=displacement` receiver bit for bit (see D.7).
- **Every SW4 output label is therefore one derivative off** for this source: "displacement" receivers and `ux/uy/uz/mag` modes are velocity; "velocity" receivers and `velmag/hvelmax` images are acceleration. Moment-tensor sources with a displacement-type time function would give displacement. A displacement volume, if wanted, is the running time integral of the frames.
- **Flat free surface.** There is no `topography` command, so the grid is Cartesian and every `z` is a depth below a flat surface at z = 0. This matches the production "no-topography" variant, which uses the NZCVM "squashed" decay. Format notes for the curvilinear (topography) case are in A.1 and A.2. That case was not run here.

**Results in brief:**
- **Format:** `ssioutput` writes one HDF5 file with three datasets `[t, i, j, k]` float32, top grid only, frames at `(n+1)·dumpInterval·dt`. There is no stride option, and ZFP works through H5Z-ZFP (A.1, A.5).
- **Compression (D.1):** in SW4's own files, ZFP accuracy 1e-3 m/s gives 35x with max error 6e-4 of PGV, and 1e-4 m/s gives 14x. Offline, 3e-2·PGV gives 82x and 1e-1·PGV gives 153x with max error ≤ 8.5e-3·PGV, about one 8-bit step.
- **Cost here (D.4):** volume output took 1.9 % of the run's wall time for three files.
- **Production (D.5):** the recommended setting is `bufferInterval=4 dumpInterval=15 depth=3000 zfp-accuracy≈0.01`. That projects to about 76 GB transient and about 2.4 % wall (~150 core-h of 6,316) for the 1 Hz production run. Always set `bufferInterval`: the default of 100 would add about 94 GB per node. The transient file can be converted and deleted in the same job (D.6).
- **What to show (B):** basin reverberation is strong. At 20–25 s the basin surface is 25x the rock surface.

---

## A. How SW4 writes 3D output

Commands that write volumes or surfaces, as parsed by `src/parseInputFile.C`:

| command | what | format | time control | space control | compression |
|---|---|---|---|---|---|
| `ssioutput` (alias `essioutput`) | SW4 solution u: ux, uy, uz (3 datasets per file); velocity for SRF/rupturehdf5 sources, top grid only | one HDF5 file for all frames (`<file>.ssi`) | `dumpInterval=` in **time steps** (cycles); no time-based option | box `xmin xmax ymin ymax` (m) + `depth=` (m) on the top grid; **no downsampling** | ZFP (rate, precision, accuracy, reversible), zlib, szip, SZ |
| `volimage` | `ux uy uz` (u: velocity here), `rho p s mu lambda qp qs` | raw binary, one file per frame and mode (`<file>.cycle=<NNNN>.<mode>.3Dimg`) | `time cycle timeInterval cycleInterval startTime` | whole domain, every grid (one patch per refinement level, sponge included); no subdomain or downsampling | none |
| `sfileoutput` | material Cp, Cs, Rho, Qp, Qs | HDF5 sfile, written at the end of the run | n/a | `sampleFactor`, `sampleFactorH`, `sampleFactorV` | none |
| `image` / `imagehdf5` | 2D plane at `x=`, `y=` or `z=`. Modes include `ux uy uz mag hmag` (u; velocity here), `velmag hvelmag` (\|du/dt\|; acceleration here), `hmax vmax` and `hvelmax vvelmax` (running maxima of u and du/dt: PGV and PGA here), `div curl veldiv velcurl`, `p s rho`, `topo`, `grid`, `lat`, `lon` | binary or HDF5, one file per frame | as volimage | plane only | none |
| `checkpoint` | full restart state | binary or HDF5 (`hdf5=yes`) | `cycleInterval` | n/a | same ZFP options as `ssioutput` |

No 3D command writes du/dt. That does not matter here, because u is already velocity. (For a displacement-type source, a velocity volume would have to come from differencing frames; the error of doing that on 0.1 s frames is measured in D as the acceleration check.)

### A.1 `ssioutput` (the wavefield file)

Syntax:

```
ssioutput file=PREFIX [dumpInterval=N] [bufferInterval=B] [xmin= xmax= ymin= ymax=] depth=D [precision=4|8]
          [zfp-accuracy=TOL | zfp-precision=BITS | zfp-rate=BITSPERVALUE | zfp-reversible=1 | zlib=LEVEL | szip=1 | sz=1]
```

Behaviour, from `src/ESSI3D.C` and `src/ESSI3DHDF5.C`, confirmed on this run:
- **Only the top grid is written.** That is the topmost grid: the curvilinear one when there is topography, otherwise the finest Cartesian grid. With mesh refinement the volume stops at the bottom of the top grid. There is no multi-level output.
- **`depth=` defaults to 0**, which gives one k-layer. Always set it. SW4 writes `kmax = ceil(depth/h) + 1` layers, capped at the top grid's bottom.
- **`precision` defaults to 8 (float64).** Use `precision=4`.
- **The box is snapped to grid nodes.** `i_start = floor(xmin/h) + 1` and `i_end = ceil(xmax/h) + 1`, 1-based. The same rule applies to j.
- **`dumpInterval` counts solver steps.** To get frames every 0.1 s, dt must divide 0.1 exactly. SW4 sets `N = round(T/dt_cfl)` and `dt = T/N`, so tune `developer cfl=` until `T/dt_cfl` is just under `T*10*dumpInterval` (see "Run design").
- **Frame times.**
  - Frame n (0-based) is at `t_n = (n+1) * dumpInterval * dt`. There is no t = 0 frame.
  - The time axis length is `floor(N/dumpInterval)`.
  - If N is not a multiple of `dumpInterval`, the last step is written over the last frame. Make N a multiple.
  - The `time start` dataset holds the time of the first solver step (= dt). It is **not** the time of frame 0, and `dumpInterval` is not stored, so the viewer has to be told it.
- **Prefilter pre-roll.** With `prefilter`, this SW4 fork first runs pre-roll steps at negative times. Frames are written only from the main stepping loop, so t > 0.
- **Buffering.** Each rank keeps `bufferInterval` frames x 3 components of its own window in memory before a collective `H5Dwrite`. With compression on and `bufferInterval` unset **or set to 1**, SW4 silently uses 100 (`if (compressionMode != 0 && bufferInterval == 1) bufferInterval = 100;`, `parseInputFile.C:4149`; the default is 1). That costs 100 x 3 x window x precision bytes in total, which is about 2.2 GB here, so set it yourself (10 here; 4 is better, see D.2, and in production 100 would cost ~94 GB per node, see D.5). A one-frame-deep compressed chunk is therefore not reachable without a source change; the smallest is 2.
- **Chunks.** They are used only when compressing: `(bufferInterval, cx, cy, nk)`, where `cx`, `cy` are the largest per-rank window, rounded down to a multiple of 4. Here that is `(10, 80, 52, 71)`, on a 2 x 4 rank grid. The environment variables `SSI_CHUNK_X`, `SSI_CHUNK_Y`, `SSI_CHUNK_Z` (read in `ESSI3DHDF5.C`) override the three spatial sizes; the time size is always `bufferInterval`. ZFP compresses each chunk as a **4D block**, so time is compressed too. Uncompressed datasets are contiguous.
- **Compression and the build.**
  - Compression needs SW4 built with `USE_ZFP=ON`, and a parallel HDF5 that supports parallel filtered writes (HDF5 >= 1.10.2; this build uses 2.2.0).
  - Without ZFP support, SW4 prints `WARNING: SW4 is not compiled with ZFP but ZFP command is used` and writes uncompressed.
- **The ZFP modes** (H5Z-ZFP filter id 32013):
  - `zfp-accuracy=TOL`: absolute error bound, in the units of the data (m/s here). This is the useful mode: choose TOL as a fraction of the expected peak velocity (here 1e-4 and 1e-3 m/s against a volume peak component of 0.49 m/s, i.e. 2e-4 and 2e-3 of peak; see D).
  - `zfp-precision=P`: P bit planes, a relative precision.
  - `zfp-rate=R`: R bits per value, a fixed size.
  - `zfp-reversible=…`: lossless. The value is ignored, but the `=` is required.

On-disk layout. Everything is at the HDF5 root, there are no groups or attributes, and the byte order is little-endian:

| dataset | shape, type | meaning |
|---|---|---|
| `vel_0 ijk layout` | (nt, ni, nj, nk) f32 (or f64 with `precision=8`) | **x component of u** (velocity, m/s, for this source). SW4 x points along the grid azimuth (here ≈ north). |
| `vel_1 ijk layout` | same | **y component** (m/s). y points along azimuth + 90° (≈ east). |
| `vel_2 ijk layout` | same | **z component** (m/s), **positive down** |
| `ESSI xyz grid spacing` | (1,) f64 | h (m); dx = dy = dz = h on the top grid |
| `ESSI xyz origin` | (3,) f64 | SW4 (x, y, z) of index (0, 0, 0), in m. It equals `((i_start-1)h, (j_start-1)h, (k_start-1)h)`. Here it is (6000, 6000, 0). |
| `Grid azimuth` | (1,) f64 | azimuth of the SW4 x axis, degrees clockwise from north. Here 359.7657, which is −0.234°. |
| `Grid lon-lat origin` | (2,) f64 | **(lon, lat)** of SW4 (x, y) = (0, 0), the domain's SW corner, *not* the ssi origin |
| `time start` | (1,) f64 | time of the first solver step (= dt). Not the time of frame 0. |
| `timestep` | (1,) f64 | solver dt (s). Frame spacing = `dumpInterval * dt`. |
| `z coordinates` | (ni, nj, nk), same dtype | **only with topography**: true z (m, positive down, negative above sea level) of every node of the curvilinear top grid. x and y stay uniform. Not present in this flat run. |

The user guide also lists a `cycle start, end` dataset. The code that writes it is commented out, so it is not in the file.

The axis order is `[t, i, j, k]` in C order: k varies fastest. x = origin_x + i h, y = origin_y + j h, z = origin_z + k h.

### A.2 `volimage` (used here for the material)

Each file is a raw little-endian binary (`src/Image3D.C`):
- **Header (61 bytes):**
  - `int prec` (4 or 8)
  - `int npatch`
  - `double t`
  - `int plane` (= −1)
  - `double coord` (= −1)
  - `int mode`: 1 ux, 2 uy, 3 uz (u = velocity for this source), 4 rho, 5 lambda, 6 mu, 7 p, 8 s, 14 qp, 15 qs
  - `int gridinfo` (1 if curvilinear z follows)
  - `char[25]` creation time
- **Per patch (40 bytes):** `double h`, `double zmin`, `int 1, ni, 1, nj, 1, nk`.
- **Data:** for each patch, `ni*nj*nk` values with **i fastest**. In NumPy that is `reshape(nk, nj, ni).transpose(2, 1, 0)`, giving `[i, j, k]`.
- **Patches:**
  - There is one patch per grid, in SW4 grid order: g = 0 is the coarsest, deepest Cartesian grid, and the top grid comes last.
  - z on a Cartesian patch is `zmin + k h`.
  - With topography (`gridinfo=1`), the curvilinear z of the last patch is appended after all the data, in the same layout.
- **Coverage:** the whole domain, including the supergrid sponge. Here that is 221 x 221 x 101.

`scripts/sw4io.py:read_volimage` reads this format.

### A.3 `sfileoutput` and the input sfile

Both are HDF5 "sfiles".
- **Root attributes:**
  - `Origin longitude, latitude, azimuth`: (lon, lat) of the SW corner, plus the azimuth.
  - `Min, max depth`, `ngrids`, `Attenuation`, `Finest horizontal grid spacing` (plus `Coarsest …` in the SW4-written file).
- **Groups:**
  - `Material_model/grid_<n>/{Cp,Cs,Rho,Qp,Qs}` as float32 `(ni, nj, nk)`. Each grid group carries the attribute `Horizontal grid size`.
  - `Z_interfaces/z_values_<n>`, float32 `(ni, nj)`.

- **Axis order:** `[i, j, k]` with i along SW4 x, the same orientation as SW4's grid.
- **Grids:**
  - Grid n = 0 is the top grid.
  - `z_values_n` and `z_values_n+1` are the top and bottom of block n.
  - These depths are nominal: here 0 and 20000 m, and the model input (squashed) goes to 22000 m.
- **Values:** `sfileoutput` writes the material as specified. Here it reproduces `inputs/model.sfile` to 1e-5. `volimage mode=s/p` instead writes SW4's internal velocities after its attenuation adjustment, which are up to about 6 % higher.
- **`output/material_ssigrid.h5`** (written by `scripts/make_material_ssigrid.py`) is the convenience file for the viewer:
  - `vs`, `vp`, `rho`, `qs`, `qp` come from `sfileoutput`.
  - `vs_sw4_internal` comes from `volimage`.
  - All are float32 with shape (161, 161, 71), on the **same nodes as the wavefield**. The file carries the same header datasets as the `.ssi` file.

### A.4 Surface images (`imagehdf5`)

**File name:** `<file>.cycle=<NNNN>.z=0.<mode>.sw4img.h5`, one file per frame. The mode in the name is SW4's internal name, for example `magdudt` for `velmag` and `hmaxdudt` for `hvelmax`.

**Timing:** `timeInterval=0.1` writes cycles 0, 4, 8, …, so **t = 0 is included** (unlike `ssioutput`), and t = cycle · dt.

**Datasets** (all at the root):

| dataset | meaning |
|---|---|
| `patches` | float32, `ni*nj` values with **i fastest**: `patches.reshape(nj, ni).T` gives `[i, j]` (checked against the volume). |
| `ni`, `nj` | patch dimensions |
| `npatch` | number of patches (1 here) |
| `grid_size` | h |
| `zmin` | |
| `coordinate` | the plane's z |
| `plane` | 2 = z-plane |
| `mode` | int code: 25 = magdudt, 27 = hmaxdudt, … |
| `gridinfo` | |
| `time` | |
| attribute `creationtime` | |

**Coverage:** the whole surface, including the sponge (221 x 221 here).

**Delivered:**
- `surf_velmag.*`: \|du/dt\|, which is \|**acceleration**\| (m/s²) for this source, 251 frames from t = 0 to 25 s;
- `surf_vs.*`;
- `surf_pgvh.*`: the running maximum of horizontal \|du/dt\| at t = 25 s, i.e. horizontal **PGA** (m/s²) despite the file name.

For surface velocity maps use `mode=mag`/`hmag` (\|u\| = \|velocity\| here) and `mode=hmax` for PGV. They were not requested in this run; the top layer (k = 0) of the volume gives the same thing at 0.1 s.

### A.5 Reading the ZFP data

**Python.** `uv run --with h5py --with hdf5plugin`, then `import hdf5plugin` before reading. hdf5plugin ships its own H5Z-ZFP, and decoding is then transparent. This was checked on every SW4-written ZFP file here.

**C tools (h5dump, ParaView, …).** Set the plugin path:

```
HDF5_PLUGIN_PATH=sw4_case/build/h5z-zfp-u8/plugin
```

This is built against Arch's HDF5 2.2.0. Without it, `h5dump` prints an **empty `DATA {}` block and no error**.

**Required ZFP build.** The ZFP that H5Z-ZFP links must be built with `ZFP_BIT_STREAM_WORD_SIZE=8` (uint8 words). Arch's `zfp` package uses 64-bit words, and with it SW4 aborts at dataset creation with `H5Z_zfp_can_apply(): ZFP lib not compiled with -DBIT_STREAM_WORD_TYPE=uint8`.

### A.6 Topography in SW4 outputs (from the source; not run here)

Production topography runs use `topography input=sfile zmax=<curvilinear bottom> order=4 file=<model.sfile>`, as `create-sw4-input` writes it. The surface comes from the sfile's top `z_values`. SW4 z is positive down from sea level, so a ridge has negative z.

- **`ssioutput`:**
  - It writes the curvilinear top grid on its (i, j) lattice, with x and y uniform as in the flat case.
  - The extra root dataset `z coordinates` gives the true z of every node, shape (ni, nj, nk), same precision as the data. It is written once, **uncompressed and contiguous** (`ESSI3DHDF5.C:256–266`): 2.5 GB for the production top-grid interior.
  - k = 0 is the free surface. Layer spacing stretches with the local topography and becomes uniform at the bottom of the curvilinear grid.
  - `depth=` counts layers as `ceil(depth/h)+1` from the surface, so it is a nominal depth, not a true one.
- **`volimage`:** the header's `gridinfo` = 1, and the z of the curvilinear patch is appended after all patches in the same i-fastest layout (`sw4io.read_volimage` returns it as `header['z']`). Cartesian patches below are still `zmin + k h`.
- **`imagehdf5` z=0:** with topography, this samples the free surface, not the plane z = 0 (user guide: "When topography is used, an image plane along the free surface is specified by the z=0 option"). `mode=topo` gives the elevation.
- **Receivers:** `depth=` is below the local free surface (`topodepth`); `z=` is absolute (from sea level, positive down). The USGS header gives the actual location.
- **SRF and `rupturehdf5` depths are below the local free surface, not sea level.**
  - Both readers set `topodepth = true` (`readhdf5.C:1072`, `parseInputFile.C:6336`).
  - `Source.C:606` then adds the topography z interpolated above each subfault (`mZ0 += m_zTopo`).
  - So a subfault at SRF depth 5 km under a 500 m ridge sits at z = 4.5 km.
  - The SW4 log prints the applied shift only implicitly. A converter that places the fault in 3D should apply the same rule, using the `z coordinates` of the surface node above each subfault.

---

## B. The test case

### Setup

| item | value |
|---|---|
| Region | Christchurch and the Canterbury basin. The domain centre is (172.66 E, 43.56 S). It takes in the basin under the city, the Port Hills and northern Banks Peninsula volcanics, and part of Pegasus Bay offshore. |
| Velocity model | NZCVM, new `nzcvm` package (`/home/jake/src/nzcvm` @ 5741010, local models and resources). The layer stack is copied verbatim from the paper's production realisation `events_0p5Hz_squashed/2013p543824`: clamp (Vs ≥ 500 m/s, ≥ 1600 m/s below 3 km; Qs = 0.05 Vs; Qp = 2 Qs; Vp/Vs between 1.73 and 4), backus, coastline, offshore, ely (Vs30), query (3D basins and tomography). The grid is one 200 m `sw4` grid with decay `squashed`, so the sfile has nominal depths and SW4 runs without topography. File: `inputs/model.sfile`, 221 x 221 x 111. |
| Rupture | `rupture_generator` (@ 77be388), based on its `examples/crustal.toml`, with the slip CoV and slip-rate pulse shape (`beta` profile) taken from the production realisation. The fault is Port-Hills-like: a blind 10 x 7.7 km plane, strike 59°, dip 65° SSE, depth 1–8 km, rake 150 (oblique reverse), hypocentre at 30 % along strike and 70 % down dip, seed 20261205. The 1D medium is a laterally averaged column of the same NZCVM sfile. Result: Mw 5.87 in the generator (M0 7.94e17 N·m); SW4 reports M0 8.43e17 N·m (Mw 5.88) using its own μ. Peak slip is 1.21 m and mean slip 0.39 m, on 7700 subfaults of 100 m with a 5 ms slip-rate step. |
| SW4 | ucgmsim fork `/home/jake/src/sw4` @ 1f75e17e, rebuilt out of tree with HDF5 + ZFP in double precision (see C.1). |
| Grid | h = 200 m, 221 x 221 x 101 = 4.93 M points. Domain 44 x 44 x 20 km, including a 6 km (30-point) supergrid sponge on the four sides and the bottom. There is one grid and no mesh refinement. |
| Physics, as in the production 0.5 Hz set | `attenuation maxfreq=10 phasefreq=0.5 nmech=3`. `prefilter order=4 passes=2 fc2=0.558235 lowpass`. Minimum Vs 500 m/s, so PPW = 500/(200·0.558) ≈ 4.5 at fc2, the same as the 0.5 Hz production set. |
| Time | T = 25 s, dt = 0.025 s exactly, N = 1000 steps, plus 358 prefilter pre-roll steps. `developer cfl=1.169` instead of 1.3, so that dt divides 0.1 s (see A.1). This costs 11 % more steps. |
| Volume output | Interior only, sponge excluded: x and y from 6 to 38 km, z from 0 to 14 km, which is **161 x 161 x 71** nodes at 200 m. 3 components, float32, every 4 steps = **0.1 s**, giving **250 frames** at t = 0.1 … 25.0 s. Ground velocity (m/s). Three copies: uncompressed (`vol_ref.ssi`), `zfp-accuracy=1e-4` m/s and `zfp-accuracy=1e-3` m/s. |
| Material output | `volimage` of s, p, rho, qs at cycle 0 (whole domain); `sfileoutput`; and `material_ssigrid.h5`, a post-processed copy cut to the ssi nodes. |
| Surface images | `imagehdf5` of velmag (\|acceleration\|, m/s², see A.4) at z = 0 every 0.1 s, including t = 0; Vs at the surface; hvelmax (horizontal PGA) at t = 25 s. |
| Receivers | Every time step, USGS text (t, x, y, z). File names keep SW4's variable names, which are one derivative off; the file headers do too (e.g. "Column 2: X velocity (m/s)" in an acceleration file):<br>- `GRIDC_disp` (velocity, m/s) and `GRIDC_vel` (acceleration, m/s²) at the volume centre node (ssi index 80, 80, 0).<br>- `GRIDC4km_disp` (velocity) at node (80, 80, 20).<br>- Six sites at the *approximate* positions of GeoNet strong-motion stations CCCC, CBGS, RHSC, HVSC, LPCC and PRPC (`variables=velocity`, so acceleration, m/s²). |
| Machine | 8 cores, 30 GB RAM, of which about 8 GB was free because the desktop was in use. MPI 8 ranks x 1 OpenMP thread (Arch OpenMPI 5.0.11). |

### Coordinate conventions

- **SW4 local frame:**
  - x points along the grid azimuth, `az = 359.76569985°` (0.234° west of true north).
  - y points along az + 90° (≈ east).
  - z points **down**, with z = 0 at the free surface.
  - The frame is right-handed (x north, y east, z down).
  - SW4 (x, y) = (0, 0) is the SW corner, at (172.38546185 E, −43.75865283) = `Grid lon-lat origin`.
- **How SW4 projects (x, y) to geography** (`GeographicProjection.C`):
  - The projection is `+proj=tmerc +ellps=GRS80 +lon_0=173 +lat_0=0 +k=0.9996`.
  - Project (lon0, lat0) to (E0, N0).
  - Then E = E0 + x sin(az) + y cos(az) and N = N0 + x cos(az) − y sin(az).
  - `scripts/sw4io.py:sw4_xy_to_lonlat` implements this; it was checked against the receivers in "Verification".
- **ssi volume node (i, j, k):** x = 6000 + 200 i, y = 6000 + 200 j, z = 200 k, in m.
- **Velocity components (m/s):** `vel_0` = v_x (≈ north), `vel_1` = v_y (≈ east), `vel_2` = v_z (**down**). For "up", negate `vel_2`.
- **Rupture files:**
  - SRF and `rupture_sw4.h5` hold WGS84 lon/lat, depth in km and CGS units (slip in cm, slip rate in cm/s).
  - The generator's native file holds `centres_km`/`nodes_km` in NZTM-km (axis order east, north, depth), plus `lon_deg`/`lat_deg`.
  - To place the fault in the SW4 frame, use lon/lat and invert the mapping above.
- **sfile:** arrays are `[i, j, k]` in the same orientation as SW4's grid (i along SW4 x). This was checked against SW4's own material output.
- **Material on the ssi grid** (`output/material_ssigrid.h5`): `vs`, `vp`, `rho`, `qs`, `qp` with shape (161, 161, 71), on the same nodes as the wavefield, from `sfileoutput` (= the NZCVM model; Vs 500–3786 m/s). `vs_sw4_internal` is SW4's `volimage` Vs, up to about 6 % higher (surface minimum 530 m/s). This is most likely the attenuation model converting the phase velocity at `phasefreq` to unrelaxed moduli, but it was not traced further. For display, either is fine.

### What this case can demonstrate

These figures come from `scripts/basin_note.py` → `results/basin_note.json`. "Sediment thickness" is the depth to the first node with Vs ≥ 1500 m/s; the material is `material_ssigrid.h5`. The ssi indices are (i, j): i ≈ north, j ≈ east, x = 6000 + 200 i, y = 6000 + 200 j.

**Basin resonance (Canterbury basin).**
- **Where:** the northern half of the box. The basin edge runs diagonally from about (i 80, j 0) to (i 120, j 160). Sediment thickens northward to 1.4–1.8 km at i ≈ 100 and 1.8–2.2 km at i ≥ 120. The deepest column is (119, 111) at 2.2 km, which is k ≤ 11 of the 71 layers.
- **Rock:** south and south-east of the edge (i ≲ 70, j ≳ 40) are the Port Hills and Banks Peninsula volcanics, with ≤ 200 m of sediment. There is also a thinner (~1 km) sediment wedge in the south-west corner.
- **Contrast:** surface Vs is 500 m/s in the basin (the model's clamp) against a median of 794 m/s on rock. Vs is about 2.9 km/s at 3 km depth.
- **Sites:**
  - CBGS (98, 64) and RHSC (93, 42) are on 1.8 and 1.6 km of basin.
  - CCCC (93, 75) and PRPC (98, 90) are on about 0.6 km, near the edge.
  - LPCC (54, 107) is on rock (Vs 630 m/s).
  - HVSC (69, 100) is on rock in the model (Vs 1512 m/s at the surface). The real Heathcote Valley site is on soft sediment that this 200 m model does not resolve.
  - GRIDC (80, 80) is at the edge, with 200 m of sediment.
- **Late reverberation is clearly visible.** Max \|v\| on the surface, in 5 s windows:

  | window (s) | basin surface | rock surface | basin / rock | basin, decades below volume peak (0.516 m/s) |
  |---|---|---|---|---|
  | 0–5 | 0.107 | 0.141 | 0.8 | 0.68 |
  | 5–10 | 0.143 | 0.139 | 1.0 | 0.56 |
  | 10–15 | 0.109 | 0.046 | 2.4 | 0.67 |
  | 15–20 | 0.109 | 0.013 | 8.7 | 0.67 |
  | 20–25 | 0.088 | 0.0035 | **25** | 0.77 |

  Rock goes quiet (2.2 decades below the peak by 20–25 s), while the basin keeps ringing within one decade of the peak until the end. A linear colour map scaled to about 0.15 m/s shows it. The run ends at 25 s with the basin still ringing, so a longer run would show the decay.

**Source propagation.**
- **Fault:** the trace runs from ssi (i, j) ≈ (59, 59) to (85, 102), under the Port Hills and the southern basin edge. It dips 65° towards 149° (SSE, away from the basin) between 1 and 8 km depth (k = 5–40), with 7700 subfaults of 100 m.
- **Hypocentre:** 30 % along strike from the south-west end and 70 % down dip (about 5.9 km depth). So the rupture runs north-east and up-dip.
- **Display:** the first 2–3 s of frames show the rupture front inside the volume. The near-source nodes carry the volume's peak (0.49 m/s), so a colour scale clipped at about 0.15 m/s suits the far field.

**Not covered by this case:**
- Topography: the surface is flat. See "Topography in SW4 outputs" in A.
- A tomographic wave guide: the volume is 14 km deep, but the NZCVM tomography gives only a smooth increase with depth here.

## C. Reproduce

Run everything from `sw4_case/`. Large files (`build/`, `output*/`, `*.sfile`, `*.srf`, `*.h5`) are git-ignored.

### C.1 ZFP-capable SW4 (about 3 minutes)

None of the existing builds in `/home/jake/src/sw4` has ZFP. `build_fast` and `build` have HDF5 and PROJ but `USE_ZFP=OFF`. They use Arch system libraries: `hdf5-openmpi` 2.2.0 (parallel, with `H5_HAVE_PARALLEL_FILTERED_WRITES`), `openmpi` 5.0.11, `proj`, `openblas` and the system gcc/gfortran. They do not use the Spack environment. So this build uses the same system toolchain and builds only the two missing pieces locally:
- ZFP 1.0.1 with 8-bit stream words;
- H5Z-ZFP 1.1.1.

nixpkgs has `zfp`, but it has 64-bit words, and nixpkgs has no H5Z-ZFP. Both source trees are fetched pinned through Nix, as store paths:

```sh
nix flake prefetch --json 'github:LLNL/zfp/1.0.1'       # -> /nix/store/9gy2s80709f50ndf0q99s7fpbbi6byj1-source
nix flake prefetch --json 'github:LLNL/H5Z-ZFP/v1.1.1'  # -> /nix/store/4rn19m79z9379v3hpkksf488ayn6zlwf-source
R=$PWD/build; ZS=/nix/store/9gy2s80709f50ndf0q99s7fpbbi6byj1-source; HS=/nix/store/4rn19m79z9379v3hpkksf488ayn6zlwf-source

# ZFP with uint8 bit-stream words (required by H5Z-ZFP), static
mkdir -p $R/zfp-build && cd $R/zfp-build && cmake $ZS -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$R/zfp \
  -DZFP_BIT_STREAM_WORD_SIZE=8 -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DBUILD_TESTING=OFF -DBUILD_UTILITIES=OFF -DZFP_WITH_OPENMP=ON && make -j8 install

# H5Z-ZFP against the system parallel HDF5 (static lib for SW4, plugin .so for readers)
mkdir -p $R/h5z-zfp-build3 && cd $R/h5z-zfp-build3 && CC=mpicc cmake $HS -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$R/h5z-zfp-u8 -DZFP_DIR=$R/zfp/lib/cmake/zfp -DFORTRAN_INTERFACE=OFF \
  -DHDF5_BUILD_FORTRAN=OFF -DBUILD_TESTING=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON && make -j8 install
```

Two fixes were needed:
- **H5Z-ZFP 1.1.1 configure fails against HDF5 2.x.** The error is `if (FORTRAN_INTERFACE AND ${HDF5_BUILD_FORTRAN})`, because HDF5 2.x's CMake config no longer sets `HDF5_BUILD_FORTRAN`. Passing `-DHDF5_BUILD_FORTRAN=OFF` fixes it.
- **The installed `h5z_zfp-config.cmake` asks for a static HDF5.** It sets `HDF5_USE_STATIC_LIBRARIES` to `H5Z_ZFP_USE_STATIC_LIBS`, which SW4 sets ON, and Arch ships only a shared HDF5. In the *installed copy* (`build/h5z-zfp-u8/lib/cmake/h5z_zfp/h5z_zfp-config.cmake`, line ~39), that line was changed to `set(HDF5_USE_STATIC_LIBRARIES OFF)`, with a comment. The static `libh5zzfp.a` then links against the shared `libhdf5`.

Then SW4 itself, out of tree. The source is untouched.

```sh
P=$R/h5z-zfp-u8; mkdir -p $R/sw4 && cd $R/sw4
cmake /home/jake/src/sw4 -DCMAKE_BUILD_TYPE=Release -DUSE_DOUBLE=ON -DUSE_HDF5=ON -DUSE_PROJ=ON -DUSE_ZFP=ON \
  -DZFP_DIR=$R/zfp/lib/cmake/zfp -DH5Z_ZFP_DIR=$P/lib/cmake/h5z_zfp -DCMAKE_PREFIX_PATH="$P;$R/zfp" \
  -DH5Z_ZFP_INCLUDE_DIR=$P/include -DH5Z_ZFP_LIBRARY=$P/lib/libh5zzfp.a \
  -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_Fortran_COMPILER=/usr/bin/gfortran
make -j8 sw4        # -> build/sw4/bin/sw4  (~70 s)
```

`build/sw4-zfp`, `build/h5z-zfp` and `build/h5z-zfp-build*` are left over from a first attempt against Arch's `zfp`. That attempt failed at runtime with the uint8 error above, and the directories can be deleted.

### C.2 Velocity model (about 1 minute)

The `nzcvm` venv uses a Nix Python that needs the topography paper's devShell (`libstdc++`). The nzcvm repo has no flake of its own.

```sh
uv run --no-project python scripts/make_nzcvm_config.py \
  /home/jake/papers/topography-monorepo/workflow/events_0p5Hz_squashed/2013p543824/R1/realisation.json inputs/nzcvm.json
nix develop /home/jake/papers/topography-monorepo --command /home/jake/src/nzcvm/.venv/bin/nzcvm \
  generate inputs/nzcvm.json inputs/model.sfile --format sfile --n-threads 6 --log-level INFO --log-file logs/nzcvm.log
```

The sfile extends 2 km below the 20 km SW4 domain. SW4 refuses a model that does not cover its ghost points below z_max. The workflow pads the model for the same reason.

### C.3 Rupture (seconds)

```sh
uv run --no-project --with h5py --with numpy --with tomli-w python scripts/make_rupture_config.py \
  /home/jake/src/rupture_generator/examples/crustal.toml inputs/model.sfile inputs/rupture
cd inputs/rupture
/home/jake/src/rupture_generator/.venv/bin/rupture-generator rupture.toml rupture.h5   # native fields file (xarray DataTree, SI)
/home/jake/src/rupture_generator/.venv/bin/rupture-to-srf rupture.h5 rupture.srf       # SRF 2.0
/home/jake/src/workflow/.venv/bin/srf-to-hdf5 rupture.srf rupture_sw4.h5               # SW4 `rupturehdf5` input, as production
cd ../..
```

SW4 reads `rupture_sw4.h5`. `rupture file=inputs/rupture/rupture.srf` would also work.

### C.4 SW4 run, then post-processing

```sh
mpirun -np 8 -x OMP_NUM_THREADS=1 build/sw4/bin/sw4 sw4_case.in > logs/sw4_run.log 2>&1
scripts/make_material_ssigrid.py output/vol_ref.ssi output          # -> output/material_ssigrid.h5
scripts/check_receivers.py output results/receiver_check.json       # verification (D.7)
scripts/zfp_study.py output results/zfp_study.json                  # ZFP study, D.1-D.2 (~1 h, 1 core, resumable)
scripts/zfp_loose.py output results/zfp_loose.json                  # looser settings, D.1 (~10 min)
scripts/basin_note.py output inputs/rupture/rupture.toml results/basin_note.json   # B, "what this case can demonstrate"
scripts/read_example.py                                             # the minimal reader

# Overhead A/B runs (5 s, no prefilter, 200 steps, 50 frames); run one at a time
cd overhead
for t in none ref zfp; do
  /usr/bin/time -v mpirun -np 8 -x OMP_NUM_THREADS=1 ../build/sw4/bin/sw4 $t.in > ../logs/overhead_$t.log 2>&1
done
for s in 32 16; do
  SSI_CHUNK_X=$s SSI_CHUNK_Y=$s SSI_CHUNK_Z=$s /usr/bin/time -v mpirun -np 8 -x OMP_NUM_THREADS=1 \
    -x SSI_CHUNK_X -x SSI_CHUNK_Y -x SSI_CHUNK_Z ../build/sw4/bin/sw4 zfpchunk$s.in > ../logs/overhead_zfpchunk$s.log 2>&1
done
# (zfp_acc5e-3.in, zfp_acc1.5e-2.in, zfp_rate4.in, zfp_prec12.in exist but were not completed; see D.4)
cd ..
scripts/collect_overhead.py results/overhead.json
scripts/storage_projection.py results/zfp_study.json results/zfp_loose.json results/overhead.json \
  results/storage_projection.md
```

On a shared workstation, systemd-oomd kills jobs in the agent slice under memory pressure. The analysis scripts therefore stream 10-frame slabs and drop the page cache, and `zfp_study.py` checkpoints to `results/zfp_study.state.pkl` and resumes when rerun.

The `scripts/*.py` files carry inline uv metadata (`#!/usr/bin/env -S uv run --script`). They need numpy, h5py and hdf5plugin; `sw4io.sw4_xy_to_lonlat` also needs pyproj.

### C.5 Minimal reader

This is `scripts/read_example.py`. It was run on the delivered files, and its output is below.

```python
import h5py
import hdf5plugin  # noqa: F401  -- registers the ZFP HDF5 filter (id 32013) with h5py
import numpy as np

DUMP_INTERVAL = 4  # cycles between frames (sw4_case.in); not stored in the file

with h5py.File("output/vol_zfp_acc1e-4.ssi", "r") as f:
    h = f["ESSI xyz grid spacing"][0]            # 200.0 m (dx = dy = dz)
    x0, y0, z0 = f["ESSI xyz origin"][()]       # SW4 x, y, z of index (0, 0, 0), m
    dt = f["timestep"][0]                        # 0.025 s solver step
    nt, ni, nj, nk = f["vel_2 ijk layout"].shape  # (250, 161, 161, 71)
    n = 99                                       # frame index
    t = (n + 1) * DUMP_INTERVAL * dt             # 10.0 s
    vz = f["vel_2 ijk layout"][n]                # (ni, nj, nk) float32: z ground VELOCITY (m/s, + down)

with h5py.File("output/material_ssigrid.h5", "r") as f:
    vs = f["vs"][()]                             # (ni, nj, nk) float32, m/s (NZCVM), same nodes as vz

x = x0 + h * np.arange(ni)  # SW4 x (~north), m
y = y0 + h * np.arange(nj)  # SW4 y (~east), m
z = z0 + h * np.arange(nk)  # depth, m
```

Output (`uv run --script scripts/read_example.py`):

```
t = 10.00 s, vz (161, 161, 71) float32, max |vz| = 7.1446e-02 m/s
vs (161, 161, 71), surface Vs range 500-2175 m/s
x 6000..38000, y 6000..38000, z 0..14000 m
```

## D. Cost of the volume output, ZFP, and production projection

The goal here: the viewer is display-only, and the downstream store is 8-bit quantised and spatially decimated. The SW4 `.ssi` file is therefore transient and only has to survive that conversion. So the question is how cheap `ssioutput` can be made for every production run. For reference, an 8-bit linear map of [−PGV, PGV] has a step of 7.8e-3·PGV (max rounding error 3.9e-3·PGV).

All errors below are in m/s, relative to the volume's peak velocity component, PGV = 0.490 m/s. That peak sits at the source nodes; peak |v| is 0.516 m/s. Results files: `results/zfp_study.json`, `results/zfp_loose.json`, `results/overhead.json`, `results/receiver_check.json`, `results/storage_projection.md`.

### D.1 ZFP on the test case (250 frames, 161 x 161 x 71, 3 components)

The raw size is 5.52 GB (`vol_ref.ssi`). Unless marked "SW4", all rows used SW4's chunk shape (10, 80, 52, 71). Offline rows were run with hdf5plugin's H5Z-ZFP, the same filter id 32013.

| setting | abs. tolerance (m/s) | ratio | max err / PGV | rms err / PGV | d/dt max err / peak accel |
|---|---|---|---|---|---|
| **SW4** `zfp-accuracy=1e-4` | 1e-4 (2.0e-4 PGV) | **14.2** (390 MB) | 3.6e-5 | 2.3e-6 | 2.2e-4 |
| **SW4** `zfp-accuracy=1e-3` | 1e-3 (2.0e-3 PGV) | **35.1** (157 MB) | 5.8e-4 | 2.5e-5 | 3.5e-3 |
| accuracy 1e-4·PGV | 4.9e-5 | 11.7 | 2.0e-5 | 1.2e-6 | 1.2e-4 |
| accuracy 1e-3·PGV | 4.9e-4 | 27.3 | 2.8e-4 | 1.4e-5 | 1.8e-3 |
| accuracy 1e-2·PGV | 4.9e-3 | 60.8 | 2.1e-3 | 8.0e-5 | 1.3e-2 |
| accuracy 3e-2·PGV | 1.5e-2 | **81.7** | 2.7e-3 | – | – |
| accuracy 1e-1·PGV | 4.9e-2 | **153** | 8.5e-3 | – | – |
| precision 16 | (relative) | 11.2 | 3.6e-3 | 8.8e-6 | 2.1e-2 |
| precision 12 / 10 / 8 | (relative) | 27.2 / 46.5 / 85.8 | 2.8e-2 / 0.10 / 0.30 | – | – |
| rate 8 / rate 4 | (fixed) | 1.7 / 3.4 | 1.3e-2 / 0.17 | – | – |
| reversible (lossless) | – | 1.3 | 0 | 0 | 0 |

Points to note:
- **Accuracy mode is the right one.** The measured max error is 0.2–0.6 of the tolerance. Fixed-precision mode is relative per 4^d block, so it spends bits on quiet blocks and still makes errors of several % near the source. Fixed rate is useless at these sizes.
- **Up to 1e-1·PGV, the error stays at or below one 8-bit step** (8.5e-3·PGV). 3e-2·PGV keeps the max error under half an 8-bit step (2.7e-3 vs 3.9e-3) at a ratio of 82.
- **The d/dt column** is the 4th-order time derivative of the 0.1 s frames (acceleration). It is computed over centres inside each 10-frame slab, 150 of the 246 possible frames. ZFP errors are not smooth in time, so derived quantities degrade about 6x faster than the field itself.
- **Magnitude only** (\|v\|, computed offline; SW4 cannot write it): ratio 44.8 / 19.7 / 8.5 at 1e-2 / 1e-3 / 1e-4 of peak \|v\|. That is 1.36–1.4x below the component ratio, because \|v\| is rougher than the components, so one magnitude volume is only about 2.2x smaller than three components, not 3x.
- **Spatial decimation before compressing** (offline, 3 components): 2x gives ratio 16.9 at 1e-3 and 7.7 at 1e-4 (raw bytes ÷8, ratio ÷1.6, so about 5x smaller in total). 4x gives 8.9 and 4.4. Decimated data compress worse, but the total is still much smaller. SW4 itself cannot decimate (D.3).

**Ratio through time.** This is the per-10-frame-block ratio, 3 components, at the start times 0.1, 1.1, … 24.1 s:

| setting | 0.1 s | 2.1 | 4.1 | 6.1 (min) | 8.1 | 12.1 | 16.1 | 20.1 | 24.1 s |
|---|---|---|---|---|---|---|---|---|---|
| SW4 1e-3 m/s | 69 | 31 | 23 | 23 | 24 | 31 | 45 | 57 | 69 |
| SW4 1e-4 m/s | 25 | 13 | 10 | 9.8 | 10 | 13 | 17 | 21 | 24 |
| 1e-2·PGV | 122 | 52 | 39 | 38 | 41 | 55 | 79 | 102 | 125 |

The ratio is lowest when the wavefield fills the box (5–9 s) and recovers as energy leaves through the sponge, except in the basin. For a longer production run, the average ratio is set by how long the box stays full. The test case's 25 s is near the pessimistic end for the time-averaged ratio.

### D.2 Chunk layout and bufferInterval (for a viewer-friendly layout)

Offline, accuracy 1e-3·PGV / 1e-4·PGV, 3 components:

| chunks (t, x, y, z) | ratio | max err / PGV | note |
|---|---|---|---|
| (10, 80, 52, 71) (SW4's) | 27.3 / 11.7 | 2.8e-4 / 2.0e-5 | |
| (1, 16³), (1, 32³), (1, 64³) | 27.5 / 12.8, 27.3 / 12.8, 27.1 / 12.8 | 3.0e-4 / 1.8e-5 | single frame: H5Z-ZFP drops the length-1 axis and codes 3D blocks |
| (2, 16³), (2, 32³) | **14.1 / 6.4** | 1.2e-4 / 7.7e-6 | ZFP pads time to its 4-wide block, so half the bits are wasted |
| (10, 32³) | 26.4 / 11.4 | 1.8e-4 / 1.2e-5 | |

So per-frame cubic chunks cost nothing in ratio, and **2-frame chunks halve it**. SW4 cannot write per-frame compressed chunks: `bufferInterval=1` is silently raised to 100 when compressing (`parseInputFile.C:4149`), so its smallest option is 2, which is the worst case. **Use `bufferInterval=4`** (or 8). Its time extent fills ZFP blocks exactly. This is inferred from the 1 / 2 / 10 results and not measured directly.

SW4 runs with `SSI_CHUNK_X/Y/Z` (5 s, 50 frames, `zfp-accuracy=1e-4`, `bufferInterval=2`):

| run | chunks | essi time (s, avg/rank) | .ssi |
|---|---|---|---|
| default | (10, 80, 52, 71) | 3.2 | 413 MB |
| `SSI_CHUNK_*=32` | (2, 32, 32, 32) | 19.3 | 650 MB |
| `SSI_CHUNK_*=16` | (2, 16, 16, 16) | 6.7 | 650 MB |

These 5 s runs have no prefilter, so their field is rough and their ratios are not representative; only the relative numbers count. The 1.57x larger file is the 2-frame penalty. Write time goes up 2–6x, because cubic chunks straddle rank windows and parallel filtered writes must move data between ranks. The first `SSI_CHUNK_*=32` attempt failed with `H5FA__hdr_protect … unable to load fixed array header`. That was traced to a second SW4 job (a stale waiter of mine) writing the same file at the same time, not to SW4. The clean rerun succeeded.

**Recommendation.** Keep SW4's default spatial chunks, which are one per rank window, and set `bufferInterval=4`. Leave the viewer's cubic per-frame layout to the converter.

### D.3 What SW4 offers to write less (from the source, `parseInputFile.C` / `ESSI3D*.C` / `Image3D.C`)

- **`ssioutput` options** are, in full: `file`, `dumpInterval`, `bufferInterval`, `xmin xmax ymin ymax`, `depth`, `precision=4|8`, `zfp-rate|precision|accuracy|reversible`, `zlib`, `szip`, `sz`. There is **no stride, sampling or decimation option**, and no start time.
- **Lateral crop and depth limit:** the box snaps to nodes, and `depth` is capped at the bottom of the top grid. Always exclude the sponge (supergrid width on each side).
- **Top grid only** (`int g = mNumberOfGrids - 1; // top curvilinear grid only`). With topography that is the curvilinear grid; in production it is g3, 0–3 km. Deeper structure (the bottom of a basin deeper than the top grid, a mid-crustal wave guide) cannot be written by `ssioutput`.
- **Several windows:** yes. Each `ssioutput` line is independent, with its own file and settings (this run wrote three). So a cropped near-surface window plus a deeper one is possible, but all within the top grid.
- **`dumpInterval`:** any integer number of steps. In production dt = 0.013426 s, so 7 → 0.094 s, 8 → 0.107 s, 15 → 0.201 s. A larger interval reduces cost proportionally. For a 1 Hz simulation, 0.2 s frames still give 5 frames per period at fmax.
- **`precision=4`** halves size and work relative to the default 8 (float64).
- **`volimage`** covers every grid (one patch per level), but is raw, uncompressed, one file per frame and component, has no subdomain and no stride (options `time timeInterval startTime cycle cycleInterval file mode precision`). It is unsuitable for movies at production scale.
- **`sfileoutput`** has `sampleFactorH/V`, but writes material only.
- **`image`/`imagehdf5`** writes 2D planes. A few fixed-depth or vertical cross-section planes (`x=`/`y=`) per frame are a cheap complement for depths below the top grid.

### D.4 SW4-side overhead (test case)

**Main run** (`logs/sw4_run.log`, 1000 steps, 8 ranks):
- The `essi` timer is 32.1 s avg / 33.6 s max per rank, for three files totalling 6.07 GB (raw + two ZFP). That is **1.9 %** of the 1674.7 s of time stepping.
- Images cost 4.4 s (0.3 %).

**Overhead A/B runs** (`overhead/*.in`, 5 s = 200 steps, 50 frames, no prefilter, 8 ranks):

| run | essi s (avg/rank) | per value per rank | max RSS/rank | .ssi |
|---|---|---|---|---|
| none | 0 | – | 1210 MB | – |
| uncompressed (`bufferInterval=10`) | 1.95 | 56 ns | 1247 MB (+37) | 1104 MB |
| `zfp-accuracy=1e-4` (`bufferInterval=10`) | 3.20 | 93 ns | 1270 MB (+60) | 413 MB |
| `zfp-accuracy=1e-4`, 16³ chunks (`bufferInterval=2`) | 6.70 | 194 ns | 1227 MB | 650 MB |
| `zfp-accuracy=1e-4`, 32³ chunks (`bufferInterval=2`) | 19.3 | 559 ns | 1225 MB | 650 MB |

How to read these:
- **Time-stepping totals are not usable for A/B comparison.** They were 237–419 s, because the workstation was shared (load 10–20); the run with no output was slower than two runs with output. The `essi` timer is the direct cost.
- **The memory overhead is the frame buffer**: `bufferInterval x 3 x (values per rank) x 4 B`, plus filter scratch. Here that is 28 MB predicted against +37/+60 MB measured.
- **The looser settings were not measured in SW4.** Runs at 5e-3 and 1.5e-2 m/s, `zfp-rate=4` and `zfp-precision=12` were started after the offline work. The first was killed during start-up by systemd-oomd (the shared workstation's swap was full), and the rest were abandoned so as not to compete with other users' jobs. Their inputs are in `overhead/zfp_*.in`. Offline encode time falls as the tolerance loosens: 29 s (1e-4·PGV) → 24 s (1e-3) → 20 s (1e-2) for the 5.5 GB volume on one core. So their SW4 cost should be at or below the 1e-4 run's 93 ns/value.

### D.5 Production projection (topography-monorepo run 2013p543824, 1 Hz, topography)

The full table is in `results/storage_projection.md` (`scripts/storage_projection.py`).

**Assumptions:**
- Grid and timing come from that run's SW4 log and PBS job: 11957 steps of 0.013426 s (160.5 s); 384 ranks x 4 threads on 8 nodes; wall 14,802 s = 6,316 core-h.
- Its existing output (47,647 receivers + surface images) costs 182 s/rank (1.2 %).
- ZFP ratios are the test case's.
- SW4 cost is the measured `essi` ns/value scaled to the 1.63 M top-grid interior points each production rank owns. ZFP runs single-threaded inside the HDF5 filter, so OpenMP does not help.
- The parallel-file-system write is not measured.

| grid | h | Nx x Ny x Nz | points | type |
|---|---|---|---|---|
| g3 | 100 m | 6521 x 3081 x 35 | 703 M | curvilinear, 0–3 km: **the only grid `ssioutput` can write** |
| g2 | 200 m | 3261 x 1541 x 33 | 166 M | curvilinear, 3–8.55 km |
| g1 | 200 m | 3261 x 1541 x 83 | 417 M | Cartesian, 8.55–24.95 km |
| g0 | 400 m | 1631 x 771 x 104 | 131 M | Cartesian, 24.95–66.15 km |

The g3 interior (12 km sponge removed) is 6281 x 2841 x 35 = 625 M nodes, which is **7.5 GB per raw frame** (3 x float32). The uncompressed `z coordinates` adds 2.5 GB once.

Transient `.ssi` sizes:

| window | frames | raw | 1e-3·PGV (27x) | 1e-2·PGV (61x) | 3e-2·PGV (82x) | 1e-1·PGV (153x) |
|---|---|---|---|---|---|---|
| interior 0–3 km | D=8 (0.107 s): 1494 | 11.2 TB | 413 GB | 187 GB | **139 GB** | 76 GB |
| interior 0–3 km | D=15 (0.201 s): 797 | 6.0 TB | 221 GB | 101 GB | **76 GB** | 41 GB |
| interior 0–1 km | D=8: 1494 | 3.5 TB | 130 GB | 59 GB | 44 GB | 24 GB |
| interior 0–1 km | D=15: 797 | 1.9 TB | 70 GB | 32 GB | 24 GB | 13 GB |

Added SW4 wall time, using the 93 ns/value ZFP cost:

| window | frames | added wall | % of run | core-h |
|---|---|---|---|---|
| interior 0–3 km | D=8 | 677 s | 4.6 % | 289 |
| interior 0–3 km | D=15 | 361 s | 2.4 % | 154 |
| interior 0–1 km | D=8 | 213 s | 1.4 % | 91 |
| interior 0–1 km | D=15 | 114 s | 0.8 % | 48 |

An uncompressed write would be 0.6x of these times but 11 TB, so it is not an option. Exact 0.1 s frames would need dt = 0.0125 s, which is +7.4 % steps (~470 core-h). For display, use the nearest integer `dumpInterval` and store the true frame interval.

**Memory warning.** The default `bufferInterval` of 100 with compression would buffer 100 x 3 x 1.63 M x 4 B = **1.95 GB per rank**, which is 94 GB per 48-rank node on top of SW4's ~70 GB per node. That would probably exceed the job's 150 GB/node request. `bufferInterval=4` needs 78 MB per rank (3.7 GB per node).

**Cheapest setting that is still visually adequate** (recommended):
```
ssioutput file=vol precision=4 dumpInterval=15 bufferInterval=4 xmin=<sponge> xmax=<X-sponge> ymin=<sponge> ymax=<Y-sponge> depth=3000 zfp-accuracy=<0.03 x expected PGV, m/s>
```
- This gives about **76 GB transient, about 2.4 % wall (about 150 core-h) per run**, against the run's own 6,316 core-h and the existing 1.2 % output cost. Use `depth=1000` if only the near surface is wanted (24 GB, 0.8 %). Use `dumpInterval=8` for smoother movies (139 GB, 4.6 %).
- `zfp-accuracy` is absolute (m/s), so it needs a PGV guess before the run. For M6–7 events at 1 Hz, `zfp-accuracy=0.01` (about 1e-2–3e-2 of a 0.3–1 m/s PGV) is a safe default. Anything under one 8-bit step of the display maximum is invisible.
- These are extrapolations from a 4.9 M-point test case on a workstation. The ZFP ratio depends on how long the wavefield fills the box (D.1) and should be checked on the first production run. A larger quiet fraction will raise it.

### D.6 Converting and deleting the transient file in the same Slurm job

Yes. Run the converter as the next step of the SW4 job script, after `srun sw4 …`, and `rm` the `.ssi` only if the converter exits 0 and its output validates. For example:

```bash
srun sw4 input.in
srun -n <N> python convert_ssi.py vol.ssi store/ && rm vol.ssi
```

- **What the converter needs:** h5py + hdf5plugin (or `HDF5_PLUGIN_PATH` pointing at an H5Z-ZFP plugin built against the cluster's HDF5) and the run's `dumpInterval`.
- **Cost:** offline ZFP decode runs at about 10.6 ns per value per core at 1e-2·PGV (14.7 s for 1.38e9 values). The 0–3 km, D=15 case has 1.5e12 values, so about 4.4 core-h of decoding. 8-bit quantisation and decimation are cheap next to that.
- **Parallelism:** split by SW4's time-chunk rows (`bufferInterval` frames each). Each worker reads whole chunks: (4, cx, cy, 35) x 4 B ≈ 1 MB each, so memory is small.
- **Where to run it:** inside the 8-node SW4 allocation, use all ranks; 1–2 min of wall. Run serially, it would leave 7 nodes idle for about 4 h, so if it cannot be parallelised, submit it as a 1-node job with `--dependency=afterok:<sw4 job>`.

### D.7 Verification (`scripts/check_receivers.py` → `results/receiver_check.json`)

- **The volume is SW4's u, which is velocity here.** At ssi node (80, 80, 0), `vol_ref.ssi` matches the `GRIDC_disp` receiver (SW4's u, every step) sampled at the frame times to 3.3e-8 of its peak (0.0565 m/s). At (80, 80, 20) it matches `GRIDC4km_disp` (peak 0.0475 m/s) to 3.2e-8. This confirms the axis order `[t, i, j, k]`, the component order and signs, and the frame times t_n = (n+1)·0.1 s.
- **ZFP files at that node:** the max difference is 6.2e-5 / 6.9e-5 of the local peak at `zfp-accuracy=1e-4` m/s, and 1.2e-3 / 1.0e-3 at 1e-3 m/s.
- **Velocity, not displacement:**
  - On a 10 x 10 patch of near-fault surface nodes, the last frame is a median 0.9 % of each node's peak, so the motion returns to rest.
  - The time integral of the frames reaches 0.0999 m, a static offset, as displacement would.
  - The SW4 user guide says the same (quoted at the top of this file).
- **Acceleration from the 0.1 s frames:** central differences of the frames against `GRIDC_vel` (du/dt every step) give 1.2 % (2nd order) and 0.18 % (4th order, rms 0.012 %) of the peak acceleration (0.112 m/s²). At 1e-3 m/s ZFP the 4th-order error rises to 0.52 %.
- **Geography:** `sw4io.sw4_xy_to_lonlat` reproduces SW4's receiver "Actual location" to 6 decimals. Receivers are snapped to the nearest node, e.g. CCCC is snapped by 100 m.
- **ZFP decoding:** `h5dump` with `HDF5_PLUGIN_PATH=build/h5z-zfp-u8/plugin`, and h5py with hdf5plugin, decode all SW4-written ZFP datasets.
