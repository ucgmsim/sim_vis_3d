# Scene-store compression and layout ablation: results

Date 2026-12-05. Machine: i7-9700 (8 cores, no SMT), 31 GB RAM, NVMe SSD, RTX 2060 6 GB, shared
with other work (load average 4–28 during runs, recorded next to every timing in the CSVs). This
machine is used as the stand-in for the "floor laptop, comfortable case".

Provenance tags used below:
- **[real]** measured on `sw4_case/output/vol_ref.ssi` (250 frames × 161 × 161 × 71, 0.1 s frames).
- **[rch]** measured on `sw4_case/rch/output/vel.ssi` (900 frames × 401 × 451 × 77, Fiordland /
  Wanaka, real topography, 0.5 Hz class; input already ZFP-compressed at 2e-5 m/s).
- **[synthetic]** derived stress inputs (`hf`: 2× spatial, 3× temporal frequency per sample; `hfn`:
  hf plus 10 % noise; `big500`/`big1000`: mirror-tiled grids).
- **[extrapolated]** production numbers (2000 × 2000 × 100 nodes × 1500 frames) computed from the
  measured bits per stored value. They assume production has the same content per node as the case
  they came from. The stress cases show that this assumption can be off by 1.3–2.5× (§5).

Everything is rerunnable: see §11.

---

## 0. Recommendation

### 0.1 Common layout (all three presets)

One HDF5 file per scene, `libver=("v110","latest")`, little-endian, every chunk independently
decodable, one filter per dataset, all parameters in attributes.

```
/surface/hmag   (nt_stored, ni, nj)        surface k=0, full resolution, always stored
/surface/z      (nt_stored, ni, nj)
/vol0/hmag      (nt_stored, ni', nj', nk')  volume (vol1/... only for the depth-slab variant)
/vol0/z         (nt_stored, ni', nj', nk')
attrs on file:  pipeline (JSON), frame_index (stored frame -> original frame)
attrs per dataset: companding, vref, vclip, decades, bits, v0 (asinh), formula, k0, k1, factors
+ /index/<dataset> chunk-offset table (see §8), + Vs (full resolution, f32 or f16, once)
```

- **Derived scalars, not components.** Store `hmag = sqrt(vx² + vy²)` and `vz` (named `z`; positive
  down as in SW4), not vx, vy, vz. On every case, the three-component store is 1.5–1.6× larger, and its
  hmag display is *worse*: hmag is recomputed from two quantised components, giving 2.3 levels of
  error at p99.9 against 1.1 for stored hmag [real]. The "east" display of DESIGN §7 is lost. If it
  is wanted, add `/surface/x,y` only (+4 % size), not volume components.
- **Companding**, from a cheap pre-pass that streams the input once (per-node peak, 10 min for
  150 GB raw [rch]). The constants are stored as attributes and never change.
  - `hmag`, log:
    `x = (log10 h − (log10 vref − D)) / (D + log10(vclip/vref))`, `q = 0 if x ≤ 0 else 1 + round(x·(2^b − 2))`.
  - `z`, signed asinh with zero at mid-range:
    `q = round(Q·asinh(v/v0) / asinh(vclip/v0)) + 2^(b−1)`, `Q = 2^(b−1) − 1`, `v0 = vref·10^−D`.
  - Parameters:
    - `vref` = p99.9 over nodes of the per-node peak: `hmag_p999` for hmag, `absz_p999` for z.
    - `vclip` = 1.05 × run maximum.
    - **D = 4 decades**, b = 8 bits.
  - [real] values: vref_hmag 0.2204, vclip_hmag 0.528, vref_z 0.134, vclip_z 0.316 m/s.
  - [rch] values: vref_hmag 0.01238, vclip_hmag 0.122, vref_z 0.00985, vclip_z 0.0860 m/s.
- **Usable dynamic range.** With D = 4 and DESIGN §7's 2-decade display, the colour range can be
  lowered **100×** (vmax/100, the display floor at vref·10⁻⁴) with no change in error. On every
  preset, the error at range/100 equals the error at range/1 (tables below). D = 2 fails at range/30
  (21 levels p99) and D = 3 at range/100 (13 levels p99.9) [real]. For the basin numbers that set this,
  see §2.
- **Time:** every 0.1 s frame is kept. Stride 2 with lerp failed on [real] (surface hmag p99.9 54–67
  levels, wavefront smear); see §2.4 and the [rch] result in §6.
- **Chunks:** `(1, a, b, nk)` with a, b multiples of 4, about 0.5–1.6 M values per chunk. The test
  stores used `split:2,2,1`, i.e. (1, 84, 84, 71) [real] and (1, 204, 228, 77) [rch]. For production
  use **(1, 128, 128, 100)**: 1.6 M values, 256 chunks per field per frame, 0.77 M volume chunks per
  scene (§8).

### 0.1a Default, as an exact specification

- **Datasets:**
  - `/surface/{hmag,z}` with shape (nt, ni, nj);
  - `/vol0/{hmag,z}` with shape (nt, ni, nj, nk);
  - `/vol_L1/{hmag,z}`, the playback level (below).
- **Stored dtype:** `<f4` holding continuous codes `s` in [0, 255]. The reader decodes, then
  computes `q = clamp(rint(s), 0, 255)` as `u8` and uploads R8Unorm.
- **Transform:**
  - hmag: the log companding of §0.1;
  - z: asinh.
  - Parameters as attributes: `companding`, `vref`, `vclip`, `decades = 4`, `bits = 8`, `v0` (z
    only), `formula`.
  - vref and vclip come from a one-pass per-node-peak pre-pass.
- **Codec:** one filter, SZ3 (HDF5 filter 32024, hdf5plugin 7.1.0), absolute error bound = 1.0
  (code units). There is no shuffle, no predictor and no stacked filter.
- **Time stride:** 1 (every SW4 frame, 0.1 s). `frame_index` attribute = identity.
- **Spatial:** full resolution for the surface and the volume. No slab, no decimation.
- **Chunks:**
  - volume `(1, 128, 128, nk)` for nk ≤ 128; otherwise `(1, 128, 128, 64)`. Edges are a multiple of
    4. That is ≤ 1.6 M values per chunk and about 256 chunks per field per frame at 2000².
  - surface `(1, 512, 512)`.
  - (Test stores used `split:2,2,1`, i.e. (1, 84, 84, 71) [real] and (1, 204, 228, 77) [rch].
    Chunk size effects on the SZ3 ratio were not swept.)
- **Chunk tables:** one `/index/<dataset>` per chunked dataset, uncompressed `(nt, n_chunks_per_frame,
  2)` u64 (byte offset, byte size), written after the data from `H5Dchunk_iter`. The reader mmaps the
  file, reads one table row per frame (about 1 ms at production) and decodes chunks in parallel.
  Never use `H5Dget_chunk_info_by_coord` per chunk (§8.1).
- **Pyramid:** one playback level `vol_L1`:
  - the block mean of the *physical* field, factors (4, 4, 2), then the same companding and codec;
  - about 3 % of the store [extrapolated].
  - It exists for replay bandwidth, not storage (§0.2 "Replay"). Its visual quality as an LOD was
    not evaluated.
  - The surface has no pyramid; it is small.
- **Static:** Vs (and z coordinates on curvilinear grids) once, f32, uncompressed or zstd.

### 0.2 The three presets

| | **nicer** `hu8_D4_dk` | **default** `hsz3s_1` | **smaller** `hsz3s_2` |
|---|---|---|---|
| fields | hmag, z (volume and surface) | same | same |
| quantisation | u8 codes, lossless | u8 code grid; codes stored as f32, SZ3 absolute error ≤ 1 code; reader rounds to nearest code | same, SZ3 error ≤ 2 codes |
| companding | log / asinh, D = 4, 8 bits | same | same |
| spatial | full resolution | full resolution | full resolution |
| temporal | every frame (0.1 s) | every frame | every frame |
| predictor | exact integer difference along k inside each chunk (wrapping mod 256) | none (SZ3 predicts internally) | none |
| codec | zstd level 3 (filter 32015) | SZ3 (filter 32024), abs = 1.0 code | SZ3, abs = 2.0 codes |
| test store [real] | 291 MB (18.9× vs f32 xyz) | **106 MB (52×)** | 72 MB (77×) |
| production [extrapolated from real] | 376 GB | **136 GB** | 92 GB |
| [rch] store / ratio | 7.63 GB / 19.7× | **2.38 GB / 63×** | not run |
| production [extrapolated from rch] | 363 GB | **113 GB** | – |
| colour-level error p99 / p99.9 / max [real, vol hmag, range/1] | 1.08 / 1.09 / 1.1 | 2.75 / 3.1 / 3.3 | 4.5 / 5.2 / 5.5 |
| same at range/100 | 1.08 / 1.09 | 2.6 / 3.05 | 4.2 / 5.05 |
| vol up p99.9 range/1 / range/100 | 1.0 / 1.01 | 2.73 / 2.86 | 4.49 / 4.76 |
| surface hmag p99.9 range/1 / range/100 | 1.09 / 1.09 | 3.1 / 3.0 | 5.2 / 5.1 |
| flicker excess p99.9 (hmag / up) | 2.0 / 1.8 | 4.3 / 3.5 | 7.5 / 5.6 |
| spurious quiet-region structure, range/100 (fraction of quiet nodes ≥ 3 levels) | 0 / 0 | 0 / 1e-4 | 0 / 0.077 |
| series error, median / max over 66 nodes (fraction of local peak) | 2.0 % / 3.7 % | 3.9 % / 9.4 % | 5.7 % / 12 % |
| conversion, MB raw f32 per CPU-second [real] (incl. reading f32 / excl.) | 208 / 220 | 130 / 135 | 116 / 123 |
| conversion peak RSS (one worker) | 127 MB [real], 2.5 GB [rch] | 132 MB [real], 2.6 GB [rch] | 132 MB |
| conversion [rch], MB raw per CPU-s incl. SW4 ZFP read | 176 | 121 | – |
| [rch] error p99.9 vol hmag r1 / r100 | 1.25 / 1.25 | 3.39 / 3.56 | – |
| replay [rch], 2 × 13.9 M values | 91 ms 1t / 27 ms 8t | 208 ms 1t (libhdf5) | – |
| replay, one volume frame (2 fields × 1.84 M) [real] | 32 ms 1 thread, 14 ms 8 threads (direct chunk + zstd + inverse predictor) | 38 ms 1 thread (libhdf5 pipeline; no Python direct SZ3 decoder) | 35 ms 1 thread |
| visible in figures | indistinguishable | no structure in the ±8 level diff maps; faint contouring of the weakest coda at range/100 only next to the reference | visible contour banding in `up` at range/100 (`uc1_basin_late_lowered_range.png`, column 4) |
| Rust | `zstd` 0.14.5 + 10 lines of inverse predictor | `sz3` crate 0.4.3 (SZ3 3.3.2); H5Z-SZ3 framing and SZ3 stream-version compatibility with hdf5plugin 7.1.0 **not verified** (§9) | same |

**Knee.**
- The default sits at the knee: everything smaller damages something visibly. Decimation leaves
  seams and smears wavefronts (§3), temporal stride smears the surface (§2.4), and SZ3 at 2 codes
  bands.
- Everything larger buys less than 2 levels.
- From the frontier (§1):
  - Going from the nicer preset (376 GB) to the default (136 GB) costs about 2 levels everywhere. It
    is the same at every range factor, with no tails.
  - Going below about 100 GB with full resolution costs about 1 level per 25 % of size (SZ3 bound 2).
  - Anything below about 60 GB needs decimation or stride. Errors then jump to 10–80 levels in the
    tails: 2×2×2 deep decimation, shallow slab, stride 2, and their combinations.

**Production budget.**
- The stated target (a few GB to low tens of GB for 7.2 TB raw, i.e. 250–700×) is **not reachable
  without visible damage** at the content density of either test case.
- The best defensible full-resolution store is about **50× (default)**.
- To get to ~20 GB, give up one of:
  - **(a) resolution:** decimate the whole volume 2×2×2 on top of the default (≈ 20 GB, but
    wavefronts at 4–5 points per wavelength smear: tails of 30–85 levels on [real], catastrophic on
    [synthetic hf]);
  - **(b) temporal fidelity:** stride 2 (≈ 70 GB on its own);
  - **(c) duration or domain:** crop to what is looked at. This is the only lossless-looking lever:
    cost is linear in nodes × frames.

  What gives first should be (c), then a deep-only decimation of oversampled rock (§3, which only pays
  where points per wavelength are high, as in [rch]).

**Replay on the floor laptop.**
- A full-resolution production frame is 2 × 400 M values. Decoding it takes about 3 s on 8 threads
  with zstd-u8 or about 8 s on 1 thread with SZ3 [extrapolated linearly from 1.84 M and 28 M values].
  Its R8 texture is 800 MB.
- 10 fps whole-volume playback at full resolution is therefore impossible on any laptop, whatever
  the codec. Playback needs a **coarse level**: a block mean 4 × 4 × 2 → 500 × 500 × 50 × 2 fields =
  25 M values, about 3 % extra storage.
  - Its decode time is about 0.1 s on 8 threads [extrapolated from 1.84 M values at 14 ms (zstd) and
    28 M values (§6)].
  - It uploads as about 25 MB of R8.
- Full resolution is for paused or slow frames, planes and points.
- Planes, points and cold seeks were measured in the float phase (§7). With chunk-offset tables they
  cost about 1 chunk row read plus decoding the chunks touched.

### 0.3 Figures (reference beside each preset)

All under `benchmarks/compression/figures/`. Each `X.png` has `X_diff.png`: candidate − reference
in colour levels, ±8 full scale, with p99 and max of |d| in each title.
- Local case [real]. Rows: reference, nicer, default, smaller, the default on a shallow slab
  (`k<12` full, deep 2×2×2), and u8 D = 2 (dynamic-range failure).
  - `uc1_basin_late_lowered_range.png`: late basin frames at range /1, /30, /100, surface and 1 km.
  - `uc1_basin_edge_section.png`: vertical section j = 80 through the basin edge, peak and coda.
  - `uc1_vs_section.png`: Vs on the same section, and the basin thickness map.
  - `uc3_depth_slices.png`: depth slices at 4, 8 and 12 km (wave-guide proxy; this model has no wave
    guide).
  - `uc4_source_early.png`: rupture-time frames.
  - `uc2_surface_peak_late.png`: surface at peak, quiet early and late (flat model).
  - `series_points.png`: picked-point series at the deep-basin and shallow points and at 4 km depth.
- RCH case [rch], §6: `rch_a_surface_basin_peak.png`, `rch_b_basin_section_coda.png`,
  `rch_c_source_early.png`, `rch_series_receivers.png`.

---

## 1. Frontier [real]

All 39 pipelines, sorted by size. Columns are colour-level errors (0..255) at range factor r. Pipeline names: `u`/`hu` = bits with x,y,z / hmag,z fields; `D` = decades; `d3`/`dk` = predictor; `dIJK` = decimation; `sl12_IJK` = k<12 full, deeper decimated; `t2` = stride 2; `sz3s_B`/`hsz3s_B` = SZ3 on codes, bound B codes; `zs_*` = ZFP on codes. Presets in bold below.

| pipeline | fields | store MB | prod GB [extrap.] | vol hmag r1 p99 / env p99.9 | vol hmag r100 env p99.9 | vol up r1 / r100 env p99.9 | surf hmag r1 / r100 p99.9 | flicker hmag p99.9 | series med | conv MB/s/core | replay vol ms 1t / 8t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u8_D4_d442 | xyz | 40 | 46 | 57.6 / 110.5 | 155.0 | 67.4 / 125.8 | 2.3 / 2.5 | 41.5 | 17.4 % | 258 | 0 / 0 |
| sz3s_1_sl12_222_t2 | xyz | 45 | 57 | 16.4 / 48.1 | 135.1 | 38.0 / 92.5 | 66.7 / 249.8 | 28.2 | 10.1 % | 156 | 43 / libhdf5 |
| hu8_D4_d3_sl12_222_t2 | hu | 49 | 63 | 9.7 / 21.7 | 41.1 | 38.0 / 92.2 | 53.6 / 73.4 | 11.1 | 7.9 % | 434 | 9 / 7 |
| hsz3s_1_sl12_222 | hu | 50 | 63 | 4.1 / 10.2 | 18.8 | 23.0 / 43.5 | 3.1 / 3.0 | 4.2 | 4.1 % | 113 | 27 / libhdf5 |
| **hsz3s_2** | hu | 72 | 92 | 4.5 / 5.2 | 5.0 | 4.5 / 4.7 | 5.2 / 5.1 | 7.5 | 5.7 % | 116 | 35 / libhdf5 |
| u8_D4_d3_sl12_222_t2 | xyz | 80 | 102 | 16.1 / 48.1 | 135.0 | 38.0 / 92.2 | 66.8 / 249.6 | 28.2 | 9.7 % | 346 | 13 / 7 |
| u8_D4_d3_d222 | xyz | 83 | 102 | 30.7 / 84.9 | 86.4 | 50.9 / 54.2 | 2.3 / 2.5 | 30.2 | 7.6 % | 190 | 5 / 4 |
| sz3s_1_sl12_222 | xyz | 89 | 114 | 6.6 / 25.9 | 52.2 | 23.0 / 43.5 | 5.9 / 5.8 | 9.2 | 6.7 % | 69 | 18 / libhdf5 |
| hu8_D4_d3_sl12_222 | hu | 99 | 126 | 3.8 / 10.1 | 18.7 | 23.0 / 43.4 | 1.1 / 1.1 | 2.4 | 2.6 % | 257 | 8 / 5 |
| **hsz3s_1** | hu | 106 | 136 | 2.8 / 3.1 | 3.0 | 2.7 / 2.9 | 3.1 / 3.0 | 4.3 | 3.9 % | 130 | 38 / libhdf5 |
| u8_D4_d3_sl12_442 | xyz | 119 | 152 | 16.9 / 56.3 | 113.3 | 41.4 / 96.7 | 2.3 / 2.5 | 19.5 | 3.9 % | 183 | 9 / 5 |
| hu8_D4_dk_sl12_222 | hu | 128 | 163 | 3.8 / 10.1 | 18.7 | 23.0 / 43.4 | 1.1 / 1.1 | 2.4 | 2.6 % | 239 | 9 / 5 |
| sz3s_2 | xyz | 130 | 167 | 8.2 / 10.1 | 9.9 | 4.5 / 4.7 | 10.1 / 9.8 | 12.7 | 8.6 % | 72 | 44 / libhdf5 |
| u8_D4_d3_d221 | xyz | 136 | 172 | 13.7 / 57.0 | 57.7 | 48.7 / 48.5 | 2.3 / 2.5 | 20.5 | 6.5 % | 209 | 13 / 8 |
| hu8_D4_d3_t2 | hu | 141 | 183 | 8.5 / 21.6 | 44.5 | 32.7 / 101.7 | 53.6 / 73.4 | 12.2 | 7.0 % | 313 | 37 / 18 |
| u8_D4_d3_sl12_222 | xyz | 159 | 204 | 5.7 / 25.9 | 52.1 | 23.0 / 43.4 | 2.3 / 2.5 | 7.6 | 3.6 % | 177 | 11 / 6 |
| u5_D3 | xyz | 165 | 214 | 14.8 / 15.5 | 66.9 | 6.7 / 42.4 | 15.5 / 59.7 | 28.0 | 22.6 % | 160 | 15 / 8 |
| sz3s_1 | xyz | 184 | 237 | 5.1 / 6.1 | 6.2 | 2.7 / 2.9 | 5.9 / 5.8 | 7.6 | 6.1 % | 72 | 55 / libhdf5 |
| u8_D4_d3_t2 | xyz | 223 | 289 | 10.5 / 27.2 | 161.6 | 32.7 / 101.7 | 66.8 / 249.6 | 21.4 | 7.8 % | 259 | 54 / 26 |
| sz3s_0.5 | xyz | 249 | 322 | 3.6 / 4.1 | 4.2 | 1.8 / 1.9 | 4.0 / 3.9 | 5.2 | 4.5 % | 71 | 86 / libhdf5 |
| hu8_D4_d3 | hu | 282 | 366 | 1.1 / 1.1 | 1.1 | 1.0 / 1.0 | 1.1 / 1.1 | 2.0 | 2.0 % | 155 | 31 / 14 |
| u6_D3_d3 | xyz | 283 | 367 | 7.1 / 7.5 | 35.9 | 3.2 / 26.6 | 7.5 / 33.1 | 13.2 | 10.5 % | 148 | 68 / 48 |
| **hu8_D4_dk** | hu | 291 | 376 | 1.1 / 1.1 | 1.1 | 1.0 / 1.0 | 1.1 / 1.1 | 2.0 | 2.0 % | 208 | 32 / 14 |
| u6_D4_d3 | xyz | 332 | 431 | 9.1 / 9.5 | 11.0 | 4.1 / 4.2 | 9.5 / 10.0 | 17.0 | 13.2 % | 143 | 65 / 39 |
| u8_D2 | xyz | 358 | 462 | 1.6 / 1.8 | 57.4 | 0.6 / 38.7 | 1.7 / 50.2 | 2.7 | 2.0 % | 160 | 21 / 9 |
| u8_D3_d3 | xyz | 387 | 502 | 1.7 / 1.8 | 13.4 | 0.8 / 4.9 | 1.8 / 11.4 | 3.1 | 2.6 % | 134 | 45 / 27 |
| u8_D4_d3_zstd9 | xyz | 425 | 551 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 67 | 48 / 23 |
| u8_D4_dk | xyz | 444 | 575 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 143 | 23 / 12 |
| u8_D4_d3 | xyz | 445 | 578 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 129 | 46 / 24 |
| u8_D4_d3_zstd1 | xyz | 448 | 581 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 147 | 54 / 22 |
| zs_acc2lv | xyz | 509 | 659 | 2.4 / 2.7 | 2.9 | 1.2 / 1.3 | 3.6 / 3.5 | 4.1 | 3.4 % | 85 | 101 / 29 |
| u8_D4_key10 | xyz | 515 | 668 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 120 | 8 / 5 |
| u8_D5 | xyz | 517 | 670 | 2.7 / 2.8 | 2.8 | 1.2 / 1.2 | 2.8 / 2.8 | 4.9 | 4.1 % | 141 | 20 / 11 |
| u8_D4 | xyz | 526 | 682 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 140 | 31 / 17 |
| zs_acc1lv | xyz | 598 | 775 | 2.3 / 2.5 | 2.8 | 1.1 / 1.1 | 2.9 / 2.9 | 4.0 | 3.4 % | 84 | 71 / 38 |
| u10_D4_d3 | xyz | 692 | 898 | 0.6 / 0.6 | 0.7 | 0.2 / 0.2 | 0.6 / 0.6 | 1.0 | 0.8 % | 104 | 79 / 29 |
| u8_D4_d3_lz4 | xyz | 764 | 991 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 130 | 51 / 29 |
| zs_rate4 | xyz | 772 | 1003 | 17.1 / 43.6 | 17.1 | 23.5 / 13.8 | 114.1 / 50.8 | 34.3 | 10.7 % | 71 | 78 / 35 |
| u8_D4_blosc_zstd3_bsh | xyz | 833 | 1082 | 2.2 / 2.3 | 2.7 | 1.0 / 1.0 | 2.3 / 2.5 | 4.0 | 3.4 % | 105 | 12 / 8 |


Full cost and quality tables for every run: `results/tables.md` (from `summarise.py`). The
source CSVs are `results/display_*.csv`.

## 2. Use cases

### 2.1 Basin resonance [real]

(`basin_analysis.py` → `results/basin.json`.)
- The basin is the region where the depth to Vs ≥ 2 km/s is ≥ 1.6 km. It covers 38 % of the surface.
  Basin thickness has median 0.8 km and p95 2.2 km.
- Its late motion (t ≥ 15 s) stays at **0.96 of its own peak**, 0.68 decades below vref (p95 1.04).
  The dominant late frequency is 0.2 Hz.
- Shallow regions decay to 0.06 of peak, 1.95 decades below vref.
- The volume interior's late maximum sits a median **2.46 decades** below vref (p95 2.90).
- Seeing the coda with the colour range lowered 30–100× therefore needs about 2.5–3 decades below
  vref plus the display's own 2 decades. Hence D = 4: D = 3 fails at range/100.
- Vertical resolution:
  - The slab variants keep k < 12 (≈ the top 2.4 km) at full resolution. They do not hurt the surface
    or the basin.
  - Their damage is in the decimated deep part and at the slab seam (`uc1_basin_edge_section_diff.png`,
    row 4).
- No preset decimates, so near-surface vertical resolution is full.
- The basin period (5 s) is far from the 0.2 s Nyquist of a stride-2 store, so the basin itself
  would not alias. Stride fails for other reasons (§2.4).

### 2.2 Topographic path effects

- The local case is flat, so nothing about topography can be concluded from it.
- On [rch] (2.5 km relief, curvilinear grid treated as index space), the surface is stored at full
  resolution with the same companding as the volume. Its errors are reported in §6.
- The surface costs 1.5–4 % of the store, so giving it more bits is cheap: 10-bit surface ≈ +3 %.

### 2.3 Wave guide / tomography

- Neither case shows a wave guide (`uc3_depth_slices.png`; rch README F.3).
- **Vs is stored once at full resolution** (f32 or f16). It costs one frame's worth, i.e. nothing.
- Relative amplitudes across sections are preserved because companding is global, from the
  pre-pass, not per frame or per slice.
- There are no decimation presets, so there is no depth-dependent loss.

### 2.4 Source propagation and temporal stride

- No preset saturates at the top: vclip = 1.05 × the run maximum, so the top code is never clipped.
- Stride 2 with linear interpolation [real]:
  - surface hmag p99.9 54–67 levels at range/1, up to 250 at range/100;
  - volume up p99.9 (env) 33;
  - series error 7–10 % of peak.
- The damage is at wavefronts: a front moves several nodes in 0.2 s, and lerp between two positions
  is a double image, not a moving front (`uc4_source_early.png` would show it; stride is not in the
  preset figure set).
- f99 of the real signal is 0.56 Hz, so 0.2 s sampling is not aliased in the Nyquist sense. The
  failure is perceptual (ghosting), not spectral. Keep 0.1 s.
- [rch], at 0.5 Hz and 18× temporal oversampling, is reported in §6.

## 3. What decimation does (and does not) buy [real] [synthetic]

- Deep-only 2 × 2 × 2 (block mean, cell-centred trilinear reconstruction, as a GPU sampler would do)
  costs about 1 level at p99 away from the source. But near the source and at wavefronts in the
  deep part the maximum error reaches 0.6 of local peak: 172–200 levels max, p99.9 28 levels for `up`.
- Full-volume 2 × 2 × 2: 30–85 levels.
- 4 × 4 × 2: 110+ levels.
- On [synthetic hf] every decimated variant is catastrophic (25–134 levels).
- The test case has about 4.5 points per wavelength in the basin at its upper frequency. Decimation
  is only safe where the grid oversamples the wavefield, which in a uniform-grid output means deep,
  fast rock. [rch] has a 5× Vs contrast between basin and rock and a 0.5 Hz prefilter. It is the case
  where deep decimation could pay (§6).

## 4. Quantisation, coders and predictors [real]

- **u8 lossless codes:** zstd-3 with an exact per-chunk predictor.
  - Predictors: `d3` (mixed difference in i, j, k) and `dk` (along k) give the same size, 445 vs
    526 MB without a predictor (−15 %).
  - `dk` decodes twice as fast: 23 vs 46 ms per 3-component frame on 1 thread.
  - Other coders, relative to the d3 store:
    - zstd-1 +1 %;
    - zstd-9 −4 % at half the encode speed;
    - lz4 +72 %;
    - blosc+bitshuffle+zstd +87 % (bitshuffle hurts u8 codes);
    - key-frame temporal deltas (key10) −2 %, with 10× slower cold seeks.
- **Bits:**
  - 10 bits: 0.6 levels, +55 % size.
  - 6 bits: 9.5 levels at 25 % smaller.
  - 5 bits D = 3: 15–67 levels.
  - Fewer bits do not beat SZ3 on codes at equal size.
- **SZ3 on the companded field** (error bound in code units, then rounded to the code grid) is the
  best lossy coder by far:
  - 3-component: bound 0.5 → 249 MB (p99 3.6); bound 1 → 184 MB (p99 5.1); bound 2 → 130 MB
    (p99 8.2).
  - With hmag + z: 106 MB (p99 2.75) and 72 MB (p99 4.5).
  - Errors are bounded (max 3.3 levels for bound 1). There is no blocking and no quiet-region
    structure.
  - Encode is slower: 24 s CPU per 3.7 GB raw, about 150 MB/s on the encode stage alone.
- **ZFP on the companded field:**
  - accuracy 1–2 codes: 598/509 MB, larger than u8 + zstd;
  - fixed rate 4: 17–114 levels, blocky.
  - Ruled out.
- **Float stores (f32 physical field; first phase, §7):** the DESIGN baseline (ZFP accuracy 1e-3) is
  18× and visually exact at the 2-decade display. But it is 3× larger than the default and cannot be
  displayed with a lowered range without its own ε below the floor.

## 5. Stress cases [synthetic]

| case | `u8_D4_d3` prod GB | SZ3 bound 1 (xyz) prod GB | SZ3 bound 1 p99 | notes |
|---|---|---|---|---|
| real | 578 | 237 | 5.1 | |
| hf (2× space, 3× time freq. per sample) | 740 | 467 | 5.5 | SZ3's advantage drops from 2.4× to 1.6× |
| hfn (hf + 10 % noise) | 1390 | 1153 | 5.8 | incompressible noise doubles everything |

- The lossless-code presets keep their error bound on every case: 1.0–2.3 levels, by construction.
- The SZ3 presets keep theirs: bound 1 gives p99 5.5–5.8 levels (xyz) on hf and hfn, as on real.
- **Size is what moves:** production size scales with content per node. A noisy or
  high-frequency-per-sample run can be 2.5× the extrapolations in §0.
- Decimation and stride are catastrophic on hf and hfn (40–255 levels).
- `big500` and `big1000` were built for grid-scale I/O. The chunk-index measurements in §8 use the
  production chunk counts directly.

## 6. RCH Fiordland / Wanaka case [rch]

Second, realistic case: `sw4_case/rch/output/vel.ssi`.
- Input: 900 frames × 401 × 451 × 77 = 150 GB raw f32, stored by SW4 as 3.6 GB of ZFP at
  accuracy 2e-5 m/s.
- The curvilinear grid is treated as index space. Topography handling is out of scope.
- Run: streamed in SW4's 10-frame blocks, 2 workers, every 30th frame pair evaluated, series at 66
  nodes using every frame.
- Companding pre-pass: one streaming read, 478 CPU-s, 10.7 min wall, 3.1 GB peak RSS.
  - vref_hmag = 0.01238 m/s, hmag max 0.116 m/s (near the source at depth).
  - vref_z = 0.00985 m/s.
  - visible fraction 0.955.

| pipeline | store | ratio vs f32 xyz | prod GB [extrap. from rch] | conv MB/s/core incl. ZFP read / excl. | conv peak RSS | replay vol frame (2 × 13.9 M) | vol hmag p99.9 r1 / r100 (env) | vol up env p99.9 r1 / r100 | surf hmag p99.9 r1 / r100 | flicker p99.9 hmag / up | series med / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **nicer** hu8_D4_dk | 7.63 GB | 19.7 | 363 | 176 / 275 | 2.53 GB | 91 ms 1t, 27 ms 8t | 1.25 / 1.25 | 1.12 / 1.14 | 1.25 / 1.25 | 2.1 / 1.7 | 3.5 % / 4.7 % |
| **default** hsz3s_1 | **2.38 GB** | **63.2** | **113** | 121 / 164 | 2.61 GB | 208 ms 1t (libhdf5) | 3.39 / 3.56 | 2.89 / 3.24 | 3.56 / 3.58 | 3.2 / 2.5 | 5.5 % / 10 % |
| default + slab (k<12 full, deep 2×2×2) | 1.12 GB | 134 | 54 | 112 / 142 | 2.54 GB | 67 ms 1t (libhdf5) | 11.5 / 21.4 (max 255) | 21 / 34 | 3.56 / 3.58 | 3.6 / 6.6 | 6.2 % / 14 % |
| default + stride 0.2 s | 1.19 GB | 127 | 56 | 219 / 353 | 2.61 GB | 214 ms | 38 / 57 | 37 / 96 | 43 / 93 | 9.1 / 15 | 11 % / 22 % |
| default + slab + stride | 0.56 GB | 269 | 27 | 202 / 304 | 2.54 GB | 64 ms | 36 / 54 | 40 / 87 | 43 / 93 | 8.6 / 18 | 12 % / 25 % |

**Verdict: the default holds on this case.**
- Its error is the same as on [real]: p99.9 about 3.4–3.6 levels, max 3.8 at every range factor.
- Its ratio is better: 63× vs 52×, because 0.5 Hz content on a 200 m grid is smoother per node.
- Production extrapolated from rch is 113 GB (vs 136 GB from [real]).
- The nicer preset is also unchanged in quality (1.1–1.25 levels) and size (363 GB).

**What changes: nothing in the recommendation.** The two levers that might have paid on an
oversampled 0.5 Hz case still fail:
- **Deep decimation** (the slab variant) halves the size, but leaves 21–34-level p99.9 tails and
  255-level maxima in the volume at range/100. The surface stays perfect.
- **Stride 0.2 s** fails on the surface (p99.9 43–93 levels) and in flicker, even with 18× temporal
  oversampling of the 0.5 Hz band.
  - Possible causes:
    - content above the nominal band near the source (zero-phase prefilter pre-roll, rch README F.4);
    - the input's ZFP noise, which is uncorrelated frame to frame and is amplified by lerp at the
      D = 4 floor.
  - The cause was not isolated.
  - In the section figure (`rch_b_basin_section_coda.png`) the stride store looks right in the coda.
    The damage is in the early, near-source frames (`rch_c_source_early_diff.png`).
- These two are the options if a ~25–55 GB production store is required. Their artefacts are in
  `rch_c_source_early*.png` and in the deep half of the sections.

**Wanaka basin coda, dynamic range.**
- BDEEP's 60–90 s RMS of 2.3e-4 m/s sits **1.73 decades below vref**.
- Rock-site coda (1–2e-5 m/s) sits 2.8–3.1 decades below vref, at the input's own ZFP floor
  (2e-5 = 2.8 decades).
- D = 4 puts the code floor at 1.24e-6 m/s, 4 decades below vref, so all of it is encoded. In the
  displays:
  - range/30 shows the basin coda mid-scale;
  - range/100 shows the rock coda and the ZFP noise floor.
- The default's error at range/100 equals its range/1 error (3.56 vs 3.39 levels p99.9). No
  quiet-region structure appears: the spurious fraction is 0 for hmag and 0.8 % of quiet nodes for up
  at range/100, i.e. ≥ 3 levels at nodes the reference shows as invisible, mostly ZFP-floor noise
  reshaped.
- Usable range lowering is 100× for both presets. Beyond that the display floor goes below the input
  ZFP floor (§8.3), not the store's.

**Conversion on a real ZFP input.**
- Reading SW4's ZFP is 25–40 % of the CPU: 330 s of 1245 s for the default, i.e. 455 MB/s/core of
  raw output. Companding is 28 %; the SZ3 encode is 45 %.
- End to end, the default converts **121 MB raw/s/core**. 7.2 TB is then about 17 core-hours, about
  **10–11 min on a 96-core node** [extrapolated].
- Peak RSS is 2.5–2.6 GB per worker. It is dominated by the reader's 10-frame decode block
  (3 × 557 MB), which is forced by SW4's (10, 128, 96, 77) ZFP chunks.
- At production frame size this block is about 3 × 16 GB, which does not fit. **The converter must
  read SW4's ZFP chunk by chunk (128 × 96 columns × 10 frames), not frame by frame.** The memory is
  then bounded by one chunk column.

**Replay.**
- One volume frame of 2 × 13.9 M values decodes in 27 ms (nicer, 8 threads, direct chunk read). That
  fits the 10 fps budget at this size.
- The default takes 208 ms through libhdf5 on 1 thread. It needs the parallel direct SZ3 decode
  (§9) to reach 10 fps at this size; at about 8 threads it would be about 30 ms if it scales like
  zstd [not measured].

**Figures:**
- `rch_a_surface_basin_peak.png`: surface at 35 and 37.8 s, plus Wanaka crop hmag, up, and range/10.
- `rch_b_basin_section_coda.png`: sections i = 298 and j = 415 through BDEEP at 60–80 s, range /30
  and /100.
- `rch_c_source_early.png`: surface at 2–4 s and section i = 144 through the hypocentre at 1–3 s.
- Each has a `_diff` image.
- `rch_series_receivers.png`: surface hmag from each store at BDEEP, BEDGE, RIDGE and SRC, against
  SW4's own receiver files.
- Rows: reference, nicer, default, default + slab, default + stride.

## 7. Float-store phase (physical field, first part of the study) [real]

Physical-field codecs on f32 x, y, z, (1, 32, 32, 32) chunks, whole run. Ratios are vs f32; the
error is colour levels at p99.9 on DESIGN's 2-decade hmag display.

| codec | ratio | hmag p99.9 | codec | ratio | hmag p99.9 |
|---|---|---|---|---|---|
| ZFP acc 1e-2 | 42.1 | 2.61 | SZ3 abs 1e-2 | 179 | 33.3 |
| ZFP acc 3e-3 | 27.3 | 0.79 | SZ3 abs 3e-3 | 114 | 12.6 |
| **ZFP acc 1e-3 (DESIGN)** | **18.3** | 0.23 | SZ3 abs 1e-3 | 72 | 4.7 |
| ZFP acc 3e-4 | 15.2 | 0.12 | SZ3 abs 3e-4 | 45 | 1.5 |
| ZFP acc 1e-4 | 10.9 | 0.03 | gzip-4 / zstd-3 f32 | 1.09 | 0 |
| ZFP prec 12 / 16 / 20 | 17.0 / 8.5 / 4.9 | 1.27 / 0.10 / 0 | lz4 f32 | 0.98 | 0 |
| ZFP rate 4 / 8 / 12 / 16 | 4.2 / 2.1 / 1.4 / 1.04 | 1.79 / 0.11 / 0 / 0 | blosc zstd-5 bitshuffle | 1.22 | 0 |
| ZFP reversible | 1.64 | 0 | blosc zstd-1 byte-shuffle | 1.26 | 0 |

- Lossless float coding is useless (1.1–1.3×).
- Fixed-rate ZFP is dominated.
- Dead band 0.5 × tolerance before ZFP 1e-3: +2 %.
- The DESIGN tolerance rule (10⁻³ × vmax/100) gives 2.2e-4 m/s here, not the 5e-5–1e-4 DESIGN
  assumed, because visible_fraction is 1.0 (every node exceeds the floor at some time).
- Access patterns on the DESIGN-style ZFP store (hf, 84 frames, `smoke_custom_timing.csv`), each
  as min of ≥ 3 runs:
  - A, whole frame of 3 components: h5py 59 ms; direct chunk read + zfpy 55 ms (1 thread) and
    19 ms (8 threads).
  - B, plane i or j: 11 ms h5py, 3.4 ms direct (8 threads). Plane k0 or k: 23–24 ms h5py, 6–7 ms
    direct.
  - C, point series over 84 frames: 67 ms h5py, 14 ms direct.
  - D, cold (page cache dropped with `POSIX_FADV_DONTNEED`): open + frame 49 ms; open + offset table
    56 ms; frame after table 26 ms.
  - Direct chunk decode is 3–4× faster than the libhdf5 pipeline in parallel. It is the same on one
    thread; the gap is parallelism, not overhead.
- T > 1 chunks on hf:
  - Time-major chunks (84, 8, 8, 8) for ZFP were *worse* than per-frame chunks: ratio 8.97 vs 12.06.
  - Key-frame ZFP (T = 10) gained 4 % and made cold seeks 10× slower.
  - **T > 1 chunks are not worth it** for a viewer that seeks.
- **ZFP word size:** irrelevant to the recommended presets, which do not use ZFP. If ZFP is used on
  the transient (§8.3), SW4's build uses 8-bit words (`bsws=8`). The 64-bit-word zfpy decoded those
  streams correctly on little-endian, so the Rust `zfp-sys` 0.4.3 default is fine for reading.

## 8. HDF5 mechanics, transient, conversion cost

### 8.1 Chunk index at production scale (one dataset, `bench_index.py`, `results/index.csv`)

| chunks | n chunks | chunks/frame | chunk_iter (build table) | offset-table row read | libhdf5 cold first frame | index bytes/chunk |
|---|---|---|---|---|---|---|
| 64³ | 3.07 M | 2048 | 5.9 s | 1.7 ms | 2.3 s | 17.7 |
| 128 × 128 × 16 | 2.69 M | 1792 | 3.4 s | 1.1 ms | 1.9 s | 17.7 |
| 32³ | 23.8 M | 15876 | 39.6 s | 10 ms | 1.9 s | 17.4 |
| 64 × 64 × 8 | 20.0 M | 13312 | 29.6 s | 8.1 ms | 1.9 s | 17.4 |
| 32³, libver earliest (v1 B-tree) | 23.8 M | 15876 | 69.5 s | 4.6 ms | 2.5 s | 67 |

- Open is under 4 ms in all cases.
- `H5Dget_chunk_info_by_coord` is O(n chunks) per call: 1.2 ms per lookup at 10 k chunks, 15 ms at
  100 k. Never use it per chunk.
- Write a **chunk-offset table** per dataset at prepare time: `(nt, n_chunks_per_frame)` × (offset u64,
  size u64), uncompressed (same layout as §0.1a). For the recommended (1, 128, 128, 100) chunks at production this is
  0.77 M rows. A frame's row reads in about 1 ms.
- Building it from `chunk_iter` costs about 2–3 µs per chunk.
- The chunk cache plays no part in these conclusions:
  - All timings used `rdcc_nbytes` ≤ 64 MB, or 0 for stores being written.
  - Direct chunk reads bypass the cache.
  - `rdcc_w0 = 1` was never used.
  - One trap: reading through the h5py handle that wrote a dataset returns cached chunks. All error
    passes reopen the file.

### 8.2 Conversion cost

- Per stage, CPU seconds for 3.7 GB raw [real], default preset: read (contiguous f32) 1.4,
  companding 17, SZ3 encode 24. For the nicer preset: transform 19, zstd 6.
- Throughput in MB of raw f32 per CPU-second: default 130–135, nicer 210–220, u8 zstd variants
  130–280.
- Reading SW4's ZFP `.ssi` through libhdf5 runs at 252 MB/s/core (ZFP 1e-4) or 391 MB/s/core
  (ZFP 1e-3); raw f32 runs at 2086 MB/s.
- **For a ZFP input, reading costs about as much as converting.** Companding (log10/asinh on f32)
  is the largest non-codec cost. It is plain numpy and would be 3–5× faster vectorised in Rust or
  numba; not measured.
- Measured end to end on [rch] (SW4 ZFP read + default preset): **121 MB raw/s/core**. 7.2 TB raw
  is then about 17 core-hours, i.e. **10–11 min on a 96-core node**, embarrassingly parallel over
  frames or chunk columns [extrapolated].
- Memory per worker is about 130 MB on [real] plus the input reader's 10-frame decode block. That
  block is 3 × 557 MB on [rch], whose 10-frame ZFP chunks force decoding 10 frames at once.

### 8.3 SW4-side transient file

How loose can SW4's own ZFP be when the store is 8-bit? Measured: recompress with SW4's chunking,
then build the u8 store from the lossy input and score it against the f32 reference.

| SW4 ZFP accuracy | relative to vref | .ssi size [real] | store error vol hmag range/100 env p99.9 | vol up range/100 env p99.9 | surf hmag range/100 p99.9 |
|---|---|---|---|---|---|
| f32 reference | – | 5521 MB | 2.73 | 1.01 | 2.47 |
| 1e-5 | 4.5e-5 | 663 MB | 2.75 | 1.06 | 2.50 |
| 3e-5 | 1.4e-4 | 562 MB | 2.80 | 1.12 | 2.59 |
| 1e-4 (sw4_case) | 4.5e-4 | 390 MB | 3.34 | 1.60 | 3.42 |
| 3e-4 | 1.4e-3 | 256 MB | 5.72 | 3.42 | 7.02 |
| 1e-3 (sw4_case) | 4.5e-3 | 157 MB | 14.0 | 9.88 | 18.5 |

- At range/1 every row is identical to the reference (2.2–2.3 levels).
- **Rule:** SW4 ZFP accuracy ≤ about **1e-4 × vref** (vref = p99.9 of peak hmag) keeps the store's
  error unchanged down to range/100. 4.5e-4 × vref adds about 0.6 levels; 1e-3 × vref does not.
- [rch] used 2e-5 m/s = 1.6e-3 × its vref (0.0124 m/s). That is looser than this rule. Its
  rock-site coda after 60 s sits at the ZFP floor (rch README J), so the lowered-range basin views in
  §6 are limited by the input, not the store.

## 9. Rust readability

- Crates checked:
  - zstd 0.14.5 (32015 framing: raw zstd frame per chunk);
  - lz4_flex 0.14.2 (32004 framing: 12-byte header plus blocks, reimplemented in Python and
    verified);
  - zfp-sys 0.4.3 (32013: header in cd_values[1:], stream in chunk);
  - blosc 0.3.1, blosc2 0.2.4;
  - hdf5-metno 0.15.3;
  - sz3 0.4.3 (bundles SZ3 3.3.2).
- There is no bitshuffle crate (hdf5-bitshuffle 1.0.0 is libhdf5-bound). Nothing recommended needs
  it.
- **SZ3 risk (default and smaller presets).**
  - The H5Z-SZ3 chunk in hdf5plugin 7.1.0 is an 8-byte little-endian length followed by SZ3's own
    stream, whose lossless stage is zstd (`4494010000000000 28b52ffd…`).
  - Dimensions and error mode are in cd_values: `(3, 0, 71, 84, 84, 0, 1072693248, 0, …)`.
  - Whether the `sz3` crate's SZ3 3.3.2 decodes hdf5plugin's bundled SZ3 stream is **not verified**.
    SZ3 does not promise cross-version stream compatibility.
  - **The Rust spike must test this first.**
- **If it fails:**
  - Write the store with the same SZ3 that Rust links: the converter calls SZ3 directly and writes
    with `write_direct_chunk`.
  - Or fall back to the nicer preset (pure zstd), which is 2.8× larger.
- Direct parallel SZ3 decode was not timed. Python has no SZ3 binding outside the filter, so replay
  numbers for SZ3 are libhdf5 on one thread.
- GPU: all presets decode to u8 codes and upload as R8Unorm, which is universal including WebGPU.
  The shader applies the inverse companding from the stored attributes: one asinh⁻¹ or 10^x per
  sample, or a 256-entry LUT.

## 10. Ruled out, with the evidence

- **Video codecs** (`bench_video.py`, ffmpeg 9.0.2 from nixpkgs, `results/video.csv`). At comparable
  size, error is unbounded at block edges.
  - Surface hmag: x265 crf12 is 39× vs f32 with code error max 43 and level p99 4.6. SVT-AV1 crf20 is
    140× with code error max 125.
  - The volume needs a k-slice mosaic, which breaks 3D locality. x265 crf12 is 70× with code error
    max 56.
  - There is no random access inside a GOP.
  - FFV1 (lossless) is only 1.3–1.5× better than u8 + zstd.
  - Against the default (SZ3, max 3.3 levels everywhere, 52× including the volume) video loses on
    every axis except the most aggressive ratios, which are visibly blocky.
- **Temporal stride 2 with lerp:** wavefront ghosting (§2.4).
- **Isotropic or anisotropic decimation of the whole volume:** 30–110 levels [real], worse on hf.
- **Shallow full-resolution slab with deep decimation:** the surface is fine, but deep tails reach
  28–84 levels and the seam is visible (§3). Revisit per case (§6).
- **Key-frame temporal deltas:** −2 %, 10× slower cold seek.
- **ZFP on codes; ZFP fixed rate; lossless float; lz4; blosc/bitshuffle on u8:** §4 and §7.
- **D = 2 or 3; fewer than 8 bits:** fail the lowered-range basin views (§2.1, §4).
- **Three components in the volume:** larger and worse for hmag (§0.1).

## 11. Reproduce

All scripts are uv scripts with inline metadata. Run them from `benchmarks/compression/`. Scratch
goes to `.scratch/compression/`.

```sh
./prep_inputs.py stats ../../sw4_case/output/vol_ref.ssi           # companding pre-pass
./prep_inputs.py derive-hf ../../sw4_case/output/vol_ref.ssi ../../.scratch/compression/hf.h5 [--noise 0.1]
./basin_analysis.py                                                # §2.1
./bench_store.py ...                                               # float-store phase, §7
./bench_index.py                                                   # §8.1
./bench_display.py --set frontier --tag real --workers 3           # §1, §4
./bench_display.py --input ../../.scratch/compression/hf.h5 --set stress --tag hf
./bench_transient.py make 3e-5 ; ./bench_display.py --input <lossy.ssi> --ref ../../sw4_case/output/vol_ref.ssi --names u8_D4_d3 --tag tr_x
./bench_video.py                                                   # §10
./prep_inputs.py stats ../../sw4_case/rch/output/vel.ssi
./bench_display.py --input ../../sw4_case/rch/output/vel.ssi --names hsz3s_1,hu8_D4_dk,... --tag rch --workers 2 --eval-step 30 --keep
./render_figures.py --stores a.h5,b.h5 --labels A,B ; ./render_rch.py --stores ... --labels ...
./summarise.py                                                     # results/tables.md
```

Error metrics:
- Colour-level error is measured on DESIGN §7's displays at range factors 1, 30 and 100: hmag log 2
  decades, up asinh with v0 = vmax/100, levels 0..255.
- It is computed over visible nodes: reference or candidate ≥ the display floor.
- "env" drops nodes within 20 % of a local zero crossing (|v| < 0.2 × the 5³ local maximum). There,
  a phase error of a fraction of a sample is a large level error that the eye does not see.
- Flicker is the per-node frame-to-frame level change in excess of the reference's.
- Spurious structure is the fraction of reference-invisible nodes shown at ≥ 3 levels.
- Series error is the maximum |Δ| over time divided by the local peak, at 66 nodes.
- Evaluation used every 10th frame pair [real] or 30th [rch]. Series use every frame.

Not measured:
- Parallel direct SZ3 decode, and Rust decoding of hdf5plugin's SZ3 stream (§9).
- The pyramid playback level's look.
- The (1, 128, 128, nk) production chunk shape's effect on the SZ3 ratio.
- Chunk-column streaming of SW4 ZFP input at production frame size.
- GPU upload of R8 volumes. The coordinator's R16F/R32F numbers were not re-measured.
- Replay on an actual 8–16 GB laptop or an integrated GPU. This desktop with an RTX 2060 stands in.
- Topography-specific artefacts. The curvilinear rch grid was treated as index space.
- The `smaller` preset (SZ3 bound 2) on rch.
- The cause of stride-2 failure on rch.

Limitations:
- The [real] and [rch] grids are 160–450 nodes wide. All production sizes and replay times are
  extrapolated linearly in node and frame count.
- Timings were taken on a shared machine. Loads are recorded next to each timing in the CSVs.
- Cold numbers drop the page cache per file with `POSIX_FADV_DONTNEED`. They do not drop the drive's
  own cache.
- SZ3 replay was measured only through libhdf5 on one thread.
