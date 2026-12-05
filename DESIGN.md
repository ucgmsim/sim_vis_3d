# sim-vis-3d: design

A 3D viewer for SW4 earthquake simulations. You scrub the timeline, move slice planes through the volume, show Vs on the same planes, watch the rupture's slip, and pick points to see their time series. A human drives it from a native window; an AI agent drives **the same session** over a documented HTTP API and gets screenshots and data back. Status: design for implementation by parallel agents. Revision 3, 2026-12-05.

**What changed in revision 3:**
- Rerun is dropped. The viewer is a pure Rust application (`svs`, Part II): wgpu + egui, a session core shared by the GUI and an embedded HTTP server, a headless mode, a CLI and an MCP server.
- §4 is now a store **specification**. Its physical layout (codec, dtype, chunking, pyramid) is **PENDING** the compression ablation (`benchmarks/compression/RESULTS.md`); this document states what that layout must achieve and what is fixed regardless. The `.ssi`-linking option (`--l0-vds`) is gone.
- A machine-readable schema (`schema/svs-format.json`), generated from `store/format.py`, keeps `prepare` and the Rust reader in sync (§4.4).
- New Python commands `info` and `verify` (§8).
- Absorbed from implementers: the format names of `format.py` as written; geometry conventions (§3); SW4 prefilters an SRF pulse at the **pulse** dt (§5.3); rupture facts measured on the real file (§6); the moment-rate axis starts before t = 0.

Layout of the document:
- **Part I, core** (§1–§9): world frame, scene store, time, rupture, colour, `prepare`, SW4 readers. Python writes the store; the viewer reads only the store.
- **Part II, the Rust viewer** (§10–§17).
- **Part III, testing, milestones, risks** (§18–§22).

**PROVISIONAL** marks a statement that depends on unfinished work; each names the check that settles it, and §20 collects them.

Sources: `sw4_case/README.md` (its claim that the `.ssi` holds displacement is wrong, §5.1); SW4 sources under `/home/jake/src/sw4/src`; `.scratch/rust-research/REPORT.md` and its spike (wgpu 30, egui 0.38; measurements quoted here are from it unless stated); `rupture_generator/formats/fields.py`, `view.py`; `shake_movie/sw4_images.py`.

---

# Part I: core

## 1. Decisions in one screen

| Topic | Decision | Rejected (why) |
|---|---|---|
| Data access | `sim-vis-3d prepare` (Python) converts SW4 output into one compressed HDF5 **scene store** (`*.svs.h5`, §4). The viewer never reads SW4 files. | Reading the `.ssi` live: SW4's chunks are `(bufferInterval, cx, cy, nk)` = `(10, 80, 52, 71)` here and depend on the MPI layout, so one plane over all frames decodes everything. Linking the `.ssi` into the store (VDS): ruled out by the user. |
| Store format | Logical contents fixed (§4.2); physical layout chosen by the ablation (§4.3). A schema JSON generated from `format.py` is the single source for both languages (§4.4). | Two hand-maintained copies of names and dtypes. |
| Quantity | The `.ssi` holds **ground velocity** (m/s), because SW4 is driven by a slip-rate time function (§5.1). Stored as is; displacement optional by trapezoidal integration. | Differentiating, which would give acceleration. |
| World frame | Grid-aligned, right-handed, Z up, km, origin at SW4 (0, 0, 0): X = y/1000, Y = x/1000, Z = −z/1000 (§3). | True ENU: a rotated grid makes slice poses oblique and drags move a plane within itself. Here az = −0.234°. |
| Names users see | **depth slice**, **east–west section** (constant SW4 x ≈ constant grid north), **north–south section** (constant SW4 y), **oblique slice**. SW4 axis names are internal. | SW4 x/y/z in the UI (x ≈ north here). |
| Time | One timeline in SW4 seconds; rupture onset = SW4 time (§5.2). | — |
| Viewer | One Rust binary `svs`: native egui/wgpu window, session core in process, embedded HTTP API, headless mode for agents and CI (Part II). | Rerun (no in-view drag, experimental polling API, baked colours, growing viewer memory); a web page (WebGPU limits, 4 GiB wasm cap; kept as a later door); Bevy/three-d/rend3 (REPORT §2). |
| Colour | Fixed per case from store statistics; display kinds computed in the fragment shader from the three components, so kind and range changes need no reload (§7, §15). | Per-frame autoscale; baked RGB. |
| Rupture | Per-cell flat colours on unshared quads, slip so far at the current time from the stored history (§6, §15.5). | Shared vertices with averaged slip (smooths, lowers the peak). |

## 2. Repository layout and ownership

```
pyproject.toml                       Python package (uv); frozen except dependency additions
src/sim_vis_3d/
  __init__.py                        main() -> cli.app()
  geometry.py                        DONE: frames, planes, indices (§3)
  colour.py                          DONE: display kinds, normalisers, LUTs (§7)
  rupture.py                         DONE: fields file -> rupture products (§6)
  sw4/{case,ssi,volimage,receivers,filter}.py   IN PROGRESS (WP3, §9)
  store/api.py                       FROZEN: Python reader interface (§4.6)
  store/format.py                    FROZEN names (additive constants only, WP-S): the store contract
  store/schema.py                    NEW WP-S: format.py -> schema JSON; store validator (§4.4)
  store/ssi_store.py                 exists (WP3): VolumeStore over a raw .ssi
  store/layout.py                    NEW WP4: physical layout (PROVISIONAL now, ablation result later)
  store/prepare.py, store/viewstore.py   NEW WP4 (§8, §4.6)
  store/verify.py                    NEW WP9 (§8)
  golden.py                          NEW WP-G: golden vectors for the Rust port (§18.1)
  cli.py                             NEW WP9: prepare, info, verify, schema (§8)
schema/svs-format.json               generated by store/schema.py, checked in (§4.4)
testdata/golden/*.json               generated by golden.py, checked in (§18.1)
tests/                               Python tests (existing files keep their owners); tests/e2e/ (WP-E2E)
docs/user-guide.md, docs/agent-api.md   WP-DOC (§17.4)
flake.nix, flake.lock, nix/hostgl.sh    WP-R0 (§11)
Cargo.toml, Cargo.lock, .cargo/config.toml   WP-R0: workspace root
crates/svs-schema  svs-core  svs-session  svs-store  svs-render  svs-engine  svs-gui  svs-server  svs   (§10)
scripts/ci.sh, scripts/check-wasm-safe.sh   WP-R0
```

The Cargo workspace sits at the repo root next to `pyproject.toml`. `uv_build` packages only `src/sim_vis_3d`, `target/` is already in `.gitignore`, and ruff/deptry/ty only see Python, so the two toolchains do not interact.

Python tooling (unchanged): ruff with the existing `extend-select`, npdlint, deptry, ty, frozen dataclasses, numpydoc, pytest with coverage ≥ 90% in CI, lefthook via `ucgmsim/meta-ci-action` v2. Dependencies are those in `pyproject.toml`; no Rerun, matplotlib or rupture-generator. Every Python command runs through uv (`uv run …`).

## 3. World frame and transforms (`geometry.py`, done)

`geometry.py`'s module docstring is normative, including "Conventions a port to another language must reproduce exactly"; the Rust port (`svs-core::geometry`) is tested against it (§18.1). Summary:

**Frames.**
- **SW4:** x along azimuth `az` (≈ north here), y along az + 90°, z down, metres from the domain corner; right-handed.
- **Map:** easting/northing in SW4's own projection (the `grid proj=` PROJ string; tmerc here). `e = e0 + x sin az + y cos az`, `n = n0 + x cos az − y sin az`, vendored from `shake_movie` (MIT). "East/north" everywhere in this design means **map-grid** east/north. On the test case, map-grid north is about 0.4° from true north; the compass says "map north".
- **World:** X = y/1000, Y = x/1000, Z = −z/1000, km (`SW4_TO_WORLD_AXES`, det +1). X is grid east, Y grid north.
- **Components to ENU:** `v_e = v_x sin az + v_y cos az`, `v_n = v_x cos az − v_y sin az`, `v_u = −v_z`. The matrix is symmetric and its own inverse (`to_enu`, `from_enu`).
- **Depth.** Z and "depth" are relative to the **z = 0 datum**, also under topography; "depth below the free surface" is only equal to it for a flat top.
- **`Sw4Georef.crs_to_sw4(east_m, north_m, crs_wkt)`** takes **metres** in always_xy (east, north) order; callers convert km.

**Pyramid levels.** h_L = h·2^L; n_L = ceil(n/2^L); level-L origin = level-0 origin + (2^L − 1)·h/2 on all three axes (node = centre of its 2×2×2 block; positions nominal at odd extents). `NodeGrid.level` composes.

**Node position.** Node (i, j, k) at world ((y0 + j h), (x0 + i h), −(z0 + k h))/1000 km, evaluated in f64.

**Index from position.** u = (c − c0_L)/h_L along the plane normal (c in SW4 m), index = **floor(u + 0.5)** in f64 (round half up, not banker's), clamped to [0, n_L − 1]; non-finite input is an error.

**Plane images** (`image[row, col]`; row 0 is local y = 0; sections flip k so local y points up):

| user name | `Axis` | index | node at image[row, col] | local x | local y | normal (local z = x × y) | quaternion xyzw |
|---|---|---|---|---|---|---|---|
| depth slice | Z | k | (i = row, j = col, k) | +X | +Y | +Z | (0, 0, 0, 1) |
| east–west section | X | i | (i, j = col, k = nk−1−row) | +X | +Z | **−Y** | (√½, 0, 0, √½) |
| north–south section | Y | j | (i = col, j, k = nk−1−row) | +Y | +Z | +X | (½, ½, ½, ½) |

The east–west section's `normal_km` points **against** increasing i (world −Y). Drags and the API use signed positions along world axes, never the normal's sign. Each pixel is a cell of side h_L centred on its node; the quad spans `corner_km` (origin − cell/2 (lx + ly)) to origin + (width − ½)·cell·lx + (height − ½)·cell·ly.

**User-facing positions** (`user_position_km`, `index_from_user`): depth slice → depth (z0 + k h)/1000 km, positive down; E–W section → world Y ("grid-north offset"); N–S section → world X ("grid-east offset").

**Oblique slices** (viewer only; no Python counterpart): strike φ clockwise from world +Y, dip δ, through a point. Strike vector s = (sin φ, cos φ, 0); down-dip d = (cos δ cos φ, −cos δ sin φ, −sin δ); normal n = d × s = (sin δ cos φ, −sin δ sin φ, cos δ); local x = s, local y = −d (up-dip). With δ = 90°, φ = 0 this reproduces the N–S section's axes, and with φ = 90° the E–W section's (normal −Y), so axis slices are special cases.

**Rupture to world.** Fields-file (east, north, depth-down) km in its own CRS → ×1000 → `crs_to_sw4` → z = depth·1000 → world (`rupture.file_to_world_km`). **PROVISIONAL P8 (topography only):** the datum SW4 uses for SRF depths.

**Topography.** `ssioutput` writes only the top grid, so there is one spacing h. If the top grid is curvilinear, `prepare` resamples each column linearly onto z0 + k h, writes a mask of nodes above the free surface and the true surface separately. The material comes from the top volimage patch (patch.h must equal h). Synthetic-tested only.

Signatures are those in `geometry.py` (`Sw4Georef` with `sw4_to_map`, `map_to_sw4`, `crs_to_sw4`, `sw4_to_crs`, `to_enu`, `from_enu`; `Axis`, `SliceKind`, `NodeGrid.level`, `node_world_km`, `plane_shape`, `pixel_to_node`, `node_to_pixel`, `PlanePose` with `rotation`, `corner_km`, `pixel_world_km`; `plane_pose`, `plane_index`, `user_position_km`, `index_from_user`).

## 4. The scene store (`*.svs.h5`)

### 4.1 Fixed conventions

- One HDF5 file, written atomically by `prepare` (`.tmp`, fsync, rename), `libver = ("v110", "latest")`, little-endian, a `units` attribute on every dataset.
- Wavefield axis order SW4's own **`[t, i, j, k]`**, k fastest. This maps without transpose to a 3D texture of width nk, height nj, depth ni (§15.2). It changes only if the ablation shows a decisive gain for another order (then the reader transposes per chunk, and §15.2's mapping is updated in the same edit).
- Units: m/s for velocity and wave speeds, m for displacement and slip, km for world positions, s for times, N m/s for moment rate, kg/m³ for density.
- Components are SW4's (x, y, z down). Rotation to ENU happens in the reader (shader, API).
- Named children (segments, isochrones, receivers) are created with `track_order=True`: fields-file segment order and the order receivers were given.
- **Format-version rule.** `format_version` (root attribute) is an integer. Any change a reader must know about (a dataset, attribute, dtype, unit, codec or chunk-geometry rule) bumps it; adding an optional attribute readers may ignore does not. Readers refuse versions they do not list. Stores written before the ablation's layout is adopted are **version 1** (the provisional layout, §4.3.3); the adopted layout will be **version 2**. The Rust reader supports both until M4 closes, then only 2.

### 4.2 Logical contents (fixed; names, dtypes and units per `format.py`)

```
/                                 root attrs ROOT_ATTRS: format_version, created_by, created_utc, source_ssi,
                                  source_input, source_fields, ssi_header_sha256, h_m, origin_m[3], shape[3],
                                  levels, azimuth_deg, lon_lat_origin[2], projection, dump_interval, solver_dt_s,
                                  frame_dt_s, curvilinear, f_max_hz, f_max_source, quantity_check (JSON), world_frame
                                  optional (readers must not depend on them): prepare_options (JSON),
                                  compression_ratio, displacement_amplitude_error
/time/frame_s                     (nt,) f8, t_n = (time_start − dt) + (n+1)·dump_interval·dt (§5.2); no t = 0 frame
/{quantity}/L{L}/{x,y,z}          (nt, ni_L, nj_L, nk_L): wavefield, SW4 components. L>=1 = 2x2x2 block mean of
                                  L-1 (edge-replicated). Level L+1 exists iff max(ni_L, nj_L) >= 32
/{quantity}/surface/{x,y,z}       (nt, ni, nj): the free surface (k = 0, or the curvilinear surface)
/{quantity}/peak/{hmag,mag}       (ni, nj, nk) f4: per-node max over time
/{quantity}/peak/surface_{hmag,mag}  (ni, nj) f4 gzip
/{quantity}/stats                 attrs {measure}_{statistic} and surface_{measure}_{statistic}; measure in
                                  hmag, mag, x, y, z (x/y/z = |component|); statistic in p50, p99, p99.9, max
/{quantity}/stats/frame_max       (nt, 5) f4, columns x, y, z, hmag, mag
/material/{vs,vp,rho}             (ni, nj, nk) f4 gzip; attrs p1, p99, min, max
/material/L{L}/vs                 (ni_L, nj_L, nk_L) f4 gzip, L>=1: block mean of log10 Vs, stored as Vs
/topography/surface_z_m           (ni, nj) f8, only if curvilinear
/topography/above_surface         (ni, nj, nk) u1, only if curvilinear
/display                          attrs {kind}_vmax and surface_{kind}_vmax for each of DISPLAY_KINDS
/display/lut/{diverging,magnitude,vs,slip}   (256, 3) u1 sRGB
/rupture                          attrs RUPTURE_ATTRS (crs_wkt, hypocentre_world_km, hypocentre_segment,
                                  m0_generator_nm, m0_sw4_nm, pulse_dt_s, slip_max_m, source_format_version)
/rupture/segments/{seg}/quad_vertices_km (4Nc,3) f4 | triangles (2Nc,3) u4 | cell_ij (Nc,2) u4 (dip, strike)
                       slip_m (nr,Nc) f4 | final_slip_m (Nc,) f4 | onset_s (Nc,) f4
/rupture/slip_time_s              (nr,) f8: 0, frame_dt, ... to the last pulse end rounded up to a frame
/rupture/moment_rate/time_s       (nm,) f8, step pulse_dt; may start BEFORE 0 (prefilter precursor, §6)
/rupture/moment_rate/{sw4_mu_prefiltered, sw4_mu, generator}   (nm,) f8, N m/s; first is the default
/rupture/isochrones/{seg}/level_s (nlines,) f8 | polylines (P,3) f4 world km | offsets (nlines+1,) u4
/receivers/{name}                 (n, 4) f8 columns t, e, n, u (s, m/s) after §5.1 relabelling;
                                  attrs x_m, y_m, z_m, variables
```

Velocity is always present; displacement only with `--with-displacement`. The pyramid rule gives the test case (161 × 161 × 71) levels 0–3 at 161, 81, 41, 21 across. Statistics and `/display` are exact (computed in the full pass, §8).

### 4.3 Physical layout: PENDING the compression ablation

`benchmarks/compression/RESULTS.md` (running; absent at the time of writing) decides codec, dtype (f32, f16, quantised u8/u16 with stored scale/offset), chunk shapes per level, pyramid depth and whether surface/peak/material share the wavefield codec. Its adoption is WP4b + WP-R2b (§19) and bumps `format_version` to 2. This section replaces revision 2's chunk-edge and whole-frame rules, which contradicted each other and revision 2's whole-frame decode table; `format.py`'s `WHOLE_FRAME_MAX_VALUES`, `CHUNK_EDGE_*` and the VDS remark in the `WAVEFIELD` docstring describe the provisional version-1 layout only and are replaced in WP4b.

#### 4.3.1 Access patterns the layout must serve (targets, 8 threads, warm page cache unless stated)

| id | access | test case (161²×71, 250 frames) | production (2000²×100, 1500 frames) |
|---|---|---|---|
| A1 | whole frame, 3 components, of the **play level** (§16), for a 3D texture at 10 Hz | L0 ≤ 70 ms (measured 34 ms in the provisional layout) | the finest level within 70 ms; expected L3 (2.4 M values), L2 if fast enough |
| A2 | one full-resolution plane, 3 components, one frame | ≤ 50 ms | E–W/N–S section ≤ 0.2 s; depth plane ≤ 1.5 s |
| A3 | point series, 3 components, all frames | ≤ 50 ms | ≤ 0.3 s |
| A4 | cold seek (page cache dropped): first frame of the play level | ≤ 0.3 s | ≤ 0.5 s |
| A5 | size and error | max abs error ≤ 1e-3·`hmag_p99.9` (a tenth of a colour step on the 2-decade log scale), unless the ablation justifies another bound; smallest file meeting A1–A4 | same |

#### 4.3.2 Hard constraints from the Rust reader (REPORT §5)

1. Every chunk decodes independently; codec parameters live in filter `cd_values` or dataset attributes.
2. **One** codec filter per dataset, with framing reimplemented in Rust (ZFP via H5Z-ZFP 32013 is done: header from `cd_values`, 8-bit-word streams decode with zfp-sys's 64-bit words after padding to 8 bytes, bit-identical to libhdf5). No stacked filters (shuffle + codec + fletcher32), no scale-offset or n-bit filters.
3. Little-endian; chunks shaped `(1, a, b, c)`; every chunk edge a multiple of 4 (zfp's 4³ blocks), except where clipped by the extent; `libver` v110+.
4. **Chunk-offset table.** Eager `H5Dchunk_iter` costs 2.5 s per 823 k chunks, so about 3.5 min at 7 × 10⁷. Every chunked wavefield dataset gets a sibling `{dataset}__chunks`: `(nt, nchunks_per_frame, 2)` `<u8` (uint64: file offset, byte size), chunk order C order over the chunk grid. Written by `prepare` after the data (from `get_chunk_info`); the reader verifies a random sample against libhdf5 at open. (Writing it always keeps one reader path; it is about 0.2% of the file.)
5. Levels decoded at playback have **≥ 8 chunks per frame per component**: a whole-frame chunk decodes on one thread at about 30 Mvalues/s (L0 of the test case would take 60 ms per component instead of 11).
6. Dtypes and their texture paths are in §15.2. f16 and u8 (with per-**dataset** scale/offset) upload without conversion; f32 and u16 are converted to f16 on the decode thread (25 ms per 27 M values on 8 threads). R32Float filtering and R16Unorm are native-only features, so the renderer never requires them.
7. Keep every level ≤ 2048 per axis that a remote/WebGPU client would load as a 3D texture (WebGPU's default `maxTextureDimension3D`); L0 of production is exempt (never a whole 3D texture, §16).

#### 4.3.3 Provisional layout (format version 1, used until WP4b lands)

The spike's layout, which `format.py` currently encodes: wavefield, surface and peak datasets f4 with ZFP accuracy mode (H5Z-ZFP 32013, `zfp_accuracy` attribute = 1e-3·`hmag_p99.9` from the pre-pass); L0 chunks `(1, 16, 16, 16)` clipped to the extent; L ≥ 1 one chunk per frame when the frame has ≤ 2²² values, else `(1, 16, 16, 16)`; surface chunks `(1, ni, nj)`; everything else gzip 4. No chunk-offset table (the reader falls back to `H5Dchunk_iter`, fine at test-case scale: 605 chunks per L0 frame). Measured on real frames: 10.5× smaller than raw, L0 3-component frame 34 ms, L1 9.8 ms, series 35 ms per 40 frames, all bit-identical to libhdf5.

### 4.4 Schema: one source for Python and Rust

`format.py` stays the single human-edited source. `store/schema.py` turns it into **`schema/svs-format.json`**, checked in; Rust compiles that JSON into constants. Neither side hand-copies a name.

```
uv run sim-vis-3d schema --write schema/svs-format.json    # regenerate
uv run sim-vis-3d schema --check schema/svs-format.json    # CI: exit 1 if stale
```

Contents (`schema_version` 1; keys sorted, 2-space indent, trailing newline, so diffs are clean):

```json
{
  "schema_version": 1,
  "format_version": 1,
  "readers_accept": [1],
  "generated_from": "sim_vis_3d.store.format",
  "file": {"suffix": ".svs.h5", "libver": ["v110", "latest"], "byte_order": "little", "world_frame": "X=y/1000,Y=x/1000,Z=-z/1000 km"},
  "enums": {"quantities": ["velocity", "displacement"], "components": ["x", "y", "z"], "display_kinds": ["hmag", "..."],
            "lut_names": ["..."], "moment_rate_curves": ["..."], "frame_max_columns": ["..."], "stats_measures": ["..."],
            "stats_statistics": ["..."], "peak_measures": ["..."], "material_names": ["..."], "f_max_sources": ["..."], "receiver_columns": ["..."]},
  "keys": {"stats": "{measure}_{statistic}", "surface_stats": "surface_{measure}_{statistic}",
           "display": "{kind}_vmax", "surface_display": "surface_{kind}_vmax"},
  "root_attrs": [{"name": "format_version", "type": "int", "required": true}, {"name": "origin_m", "type": "float[3]", "required": true}],
  "group_attrs": {"/rupture": [{"name": "hypocentre_world_km", "type": "float[3]", "required": true}]},
  "datasets": [{"template": "/{quantity}/L{level}/{component}", "dtype": "<f4", "units": "{quantity}", "class": "wavefield",
                "attrs": ["units", "zfp_accuracy"], "shape": ["nt", "ni_L", "nj_L", "nk_L"]}],
  "layout": {"status": "provisional", "wavefield": {"filter_id": 32013, "chunks": {"L0": [1, 16, 16, 16], "L>=1": "whole_frame_if<=4194304"}},
             "chunk_table_suffix": null}
}
```

(Arrays abridged here; the generator emits every entry of `ROOT_ATTRS`, `RUPTURE_ATTRS`, `DATASET_DTYPES`, `DATASET_UNITS`, `ZFP_DATASETS` and the tuples above.)

- **What `format.py` gains (WP-S, additive only):** `ATTR_TYPES: Final[Mapping[str, str]]` for every root and group attribute ("int", "float", "float[3]", "str", "bool", "json"), `DATASET_SHAPES` (symbolic shapes as above) and `LAYOUT` (the §4.3 parameters, provisional now; WP4b replaces its values). No existing name changes.
- **Python side.** `schema.build() -> dict` (pure, from `format.py`); `schema.validate_store(path) -> list[str]` (every required attribute and dataset present with the right dtype, units and shape relations); `tests/test_schema.py` asserts the checked-in file equals `build()` and that `prepare`'s output validates.
- **Rust side.** `crates/svs-schema/build.rs` reads `../../schema/svs-format.json` and generates `schema_gen.rs`: `FORMAT_VERSIONS: &[u32]`, path templates as `PathTemplate` constants with typed `fill(...)` methods, enums (`Quantity`, `Component`, `DisplayKind`, `LutName`, `MomentCurve`) with `FromStr`/`Display`, attribute and dtype tables. `svs-store` uses only these constants; a test greps `crates/svs-store/src` for string literals beginning with `"/"` and fails on any. `svs check-store FILE` validates a store against the same tables.
- A stale JSON fails Python CI (`--check`); a JSON change that breaks the Rust reader fails Rust CI at compile or test time.

### 4.5 Sizes and production presets (PROVISIONAL until the ablation)

Measured with ZFP per-frame chunks: 10.9× at 1e-4 m/s, 22.8× at 1e-3 m/s on mid-rupture frames (a lower bound; quiet frames compress better). Test case: 5.5 GB raw → about 0.6 GB with pyramid, surface and peaks.

Production example 2000 × 2000 × 100 nodes, 1500 frames: 7.2 TB raw velocity.

| preset (`prepare --preset`) | contents | size at 11–18× |
|---|---|---|
| `full` | L0 + pyramid + surface + peaks | ≈ 450–750 GB |
| `coarse` | L1 and coarser + full-resolution surface + peaks | ≈ 60–110 GB |
| `box` | `full` restricted to `--box xmin,xmax,ymin,ymax,depth` (km) | e.g. a 400×400×100 box ≈ 20–30 GB |

SW4-side levers: `depth=` in `ssioutput` cuts nk linearly; a coarser `dumpInterval` cuts nt (§5.4 trade-off). Always give `dumpInterval` (SW4 misbehaves without it); SW4 silently raises `bufferInterval=1` to 100 when compressing, so per-frame SW4 chunks are not available anyway. The store must sit on the machine running the viewer (no reverse tunnels from Mahuika); `prepare` on Mahuika runs as a Slurm job, never on a login node.

### 4.6 Python API (`store/api.py`, frozen)

As written in `store/api.py`: `Quantity`, `Component`, `StoreMeta` (grid, georef, frame_times_s, quantities, levels, curvilinear, f_max_hz, stats, display), `SegmentQuads`, `RuptureProducts` (segments, slip_time_s, slip_max_m, hypocentre_km, moment_time_s, moment_rate, m0_nm keyed "generator"/"sw4", isochrones), and `VolumeStore` with `plane`, `surface`, `series`, `volume`, `peak_plane`, `material_plane`, `rupture`, `close`. `ViewStore(path, *, chunk_cache_mb=256)` implements it over a store and is the **Python reference reader** for `verify`, golden vectors and the end-to-end tests. No h5py object is held across `fork`.

## 5. Physical quantity and time

### 5.1 The `.ssi` field is velocity (settled from source and data)

- SW4's `rupturehdf5` reader (`readhdf5.C:1112–1183`) builds each subfault's time function from the SR1 **slip-rate** samples, normalised to unit area (s⁻¹); the moment amplitude is area·slip·μ. `Source.C:2825` splines the samples with no integration.
- SW4 solves ρü = ∇·σ + M g(t)∇δ. A unit step g gives displacement, so a unit-area slip-rate pulse g gives its time derivative: **ground velocity** (m/s). The SW4 user guide (`SW4-UsersGuide.tex:3174`) and `shake_movie` agree.
- **Relabelling.** `.ssi` `vel_*` and receivers with `variables=displacement` are velocity; receivers with `variables=velocity` and the `velmag`/`magdudt` images are acceleration.
- **Auto-detection in `prepare`.** Velocity when the input uses `rupture`/`rupturehdf5`. For a point `source`, step-like time functions (`GaussianInt`, `Erf`, `RickerInt`, `Brune`, …; table in `sw4/case.py`) mean displacement, pulse-like ones velocity; anything else needs `--ssi-quantity`.
- **Data check V1** (in `prepare` and as a test). Over surface nodes with peak > 30% of the global peak: median r_end = |u(t_end)|/max|u| < 0.1 **and** median r_int = |∫u(t_end)|/max|∫u| > 0.2 means velocity; median r_end > 0.3 means displacement. `prepare` records both numbers in `quantity_check` and fails on a contradiction (override `--ssi-quantity … --force`). Needs ≥ 10 s of record after the rupture ends, else skipped with a warning.
- **Result on the test case** (`vol_zfp_acc1e-4.ssi`, 250 frames, 2026-12-05): 16 048 near-fault nodes; median r_end = 0.028, median r_int = 0.39; peak |u| falls from 0.168 to 0.004 m/s by 25 s; integrated static offset up to 0.13 m. Velocity, confirmed.

### 5.2 Time

- **Frames** at t_n = (time_start − dt) + (n+1)·dumpInterval·dt, with `time_start` from the `.ssi` header (`sw4.ssi.frame_times`): here 0.1(n+1) s, nt = 250, no t = 0 frame. (`format.TIME_FRAME_S`'s docstring states the time_start = dt special case; WP4b generalises it.) `prepare` takes dumpInterval from the `.in`'s matching `ssioutput` line and fails unless round(T/dt) is a multiple of it.
- **Rupture time = SW4 time = onset time**: `rupturehdf5` takes TINIT as each pulse start, and rupture_generator writes TINIT = `onset_s`.
- **Slip frames** on the same 0.1 s grid from 0; t_n is slip frame n+1.
- **Moment rate** has its own grid (pulse dt, 5 ms here) starting before 0 (§6). Plots and the API never assume it matches frame times.

Checks (`tests/test_case_alignment.py`, skipped without `sw4_case/output`):
- **T1, frame timing:** store series at `GRIDC_disp`'s node (80, 80, 0) and `GRIDC4km_disp`'s (80, 80, 20) against the receiver sampled at t_n: best lag 0, max difference ≤ tolerance + 1e-6 m/s.
- **T2, onset:** |TINIT − onset_s| < 1e-6 s for every occupied cell.
- **T3, moment:** `m0_sw4_nm` within 2% of the log's `8.43399e+17`. **Passes:** 8.586e17 N m, **+1.8%**. The excess is unexplained (trilinear vs nearest-node μ makes no difference; attenuation-adjusted moduli are the suspect). Open item O1, not a blocker.

### 5.3 SW4's prefilter, replicated (`sw4/filter.py`)

Verified from `Filter.C` and `Source.C`:
- Butterworth, `order` = number of poles, second-order sections (`computeSOS`), bilinear transform with pre-warping ω_c = tan(π·dt·fc).
- **dt is the pulse's own sample interval** for an SRF/`rupturehdf5` source: `Source::prepareTimeFunc` calls `computeSOS(1/mFreq)`, so 5 ms here, not the solver step. (Revision 2 said solver step; wrong.) `sw4/filter.py` exposes `sos_sections(spec, dt_s)`, `precursor_s(spec, dt_s)`, `sw4_filter`, `sw4_prefilter` and `prefilter_moment_rate` (default: the pulse dt; the solver-step variant via `filter_dt_s`). The duplicate in `rupture.py` is being consolidated onto it.
- `passes=2`: forward cascade, then over the time-reversed signal, zero initial state; the signal is extended backwards by the precursor 12/min Re(pole) (`estimatePrecursor`) with zeros. Equivalent to `scipy.signal.butter(order, fc, fs=1/dt, output="sos")`, `sosfilt` → reverse → `sosfilt` → reverse on a zero-padded signal; **not** `sosfiltfilt`'s default padding.
- Filtering is linear and the same for every subfault, so filtering the summed moment rate equals summing filtered sources.

### 5.4 Frequency content against the frame interval

f·Δt ≤ 0.2 is represented faithfully (≥ 5 frames per period), 0.5 is Nyquist. Trapezoidal displacement has amplitude error ≈ (2πfΔt)²/12: 1.0% at fΔt = 0.056 (here), 3.3% at 0.1, 13.9% at 0.2.

`prepare` estimates f_max (the prefilter fc2 = 0.558 Hz here, so f_max·Δt = 0.056; otherwise the 99%-energy frequency of the averaged spectrum of ≤ 1000 sampled nodes), warns above f_max·Δt = 0.2, refuses `--with-displacement` above 0.1 without `--force`, and records `f_max_hz`, `f_max_source` and `displacement_amplitude_error`.

## 6. Rupture (`rupture.py`, done; used only by `prepare`)

`rupture.py`'s docstrings are normative. Public functions: `read_rupture`, `file_to_world_km`, `segment_nodes_world_km`, `segment_quads`, `pulse_end_s`, `slip_times`, `slip_so_far`, `rigidity_generator`, `cell_centres_km`, `rigidity_sw4`, `seismic_moment`, `moment_magnitude`, `moment_rate` (prefiltering via `sw4/filter.py`, §5.3), `hypocentre_on_chart_km`, `first_cell`, `hypocentre_segment`, `hypocentre_world_km(method="auto"|"chart"|"onset")`, `contour_levels`, `isochrones`, and `rupture_products(rupture, georef, *, frame_dt_s, sw4_rigidity, prefilter, prefilter_dt_s) -> RuptureProducts`.

- **Quads.** Each occupied cell (a, b) has its own 4 vertices at the true nodes (a,b), (a,b+1), (a+1,b+1), (a+1,b) and 2 triangles; one flat colour per cell.
- **Slip.** `slip_m` (nr, Nc) is the prefix-sum integral of each pulse at the slip-frame times. `final_slip_m` comes from the fields file's `slip_m`. They agree to 6e-8 m on the real file, but a cell too small to carry a pulse keeps a non-zero `final_slip_m` with an all-zero history. Hence: the **colour range** is [0, `slip_max_m`] (max of `final_slip_m`), and the **animation's last frame** is defined by the history.
- **Moment rate.** Pulse samples are binned linearly onto t_q = t_min + q·dt (moment-conserving; equals the exact rate convolved with a dt-wide triangle). All three curves share one grid. Because the prefilter is zero-phase, the grid starts at the precursor: on the real file **−8.94 to 16.175 s at 5 ms, 5024 samples**; the prefiltered curve exceeds 0.1% of its peak from −3.6 s.
- **Rigidities.** The generator's ρVs² and SW4's model ρVs² at the nearest node to each cell centre (SW4 rescales sources by its own μ); `sw4_mu_prefiltered` is the default curve.
- **Hypocentre.** The fields file has **no `node_strike`/`node_dip` coordinates**, so the hypocentre is placed from the recorded along-strike and down-dip distances (`hypocentre_strike_km`, `hypocentre_dip_km`) on the segment's chart; `method="onset"` (centre of the earliest cell) is the fallback and a cross-check within one cell.
- **Isochrones.** Marching squares on cell-centred onsets with rupture_generator's round levels; stored as (level per polyline, concatenated polylines, offsets). They lie **exactly on the cell-centre surface**, so the renderer must bias depth (§15.5).

Measured on the real rupture (`sw4_case/inputs/rupture/rupture.h5`): one segment of 77 × 100 cells, all occupied (Nc = 7700); Mw 5.900 with the generator's rigidity; M0 with SW4 rigidity 8.586e17 N m (T3, +1.8%); hypocentre at world (21.568, 17.450, −5.900) km; 74 slip frames, 0–7.3 s; isochrones at 1–6 s in 27 polylines.

## 7. What waves look like (`colour.py`, done)

`colour.py`'s module docstring is normative. Each formula is evaluated in f64 and cast to f32 on the Python side.

| kind | scalar from SW4 comps | signed | default scale | vmax (`/display`) | LUT |
|---|---|---|---|---|---|
| `hmag` (default) | √(x² + y²) | no | log, 2 decades | `hmag_vmax` | `magnitude` |
| `mag` | √(x² + y² + z²) | no | log, 2 decades | `mag_vmax` | `magnitude` |
| `up` | −z | yes | asinh | `up_vmax` | `diverging` |
| `east` | x sin az + y cos az | yes | asinh | `east_vmax` | `diverging` |
| `north` | x cos az − y sin az | yes | asinh | `north_vmax` | `diverging` |
| `peak_hmag` | `/velocity/peak/hmag` (static) | no | log, 2 decades | `peak_hmag_vmax` | `magnitude` |

With vmin = v0 = vmax·10^−decades:
- linear: s = v/vmax (signed: 0.5 + 0.5 v/vmax);
- log (unsigned only): s = 1 + log10(v/vmax)/decades, s = 0 for v ≤ 0;
- asinh: a = asinh(v/v0)/asinh(vmax/v0); s = a (signed: 0.5 + 0.5a);
- clamp to [0, 1]; NaN stays NaN; **LUT index floor(s·255 + 0.5)**; masked or non-finite → `MASKED_RGB` (90, 90, 90).
- The free surface uses `surface_{kind}_vmax` by default (legend says so). Vs: `vs_normaliser(p1, p99)` = log scale with vmax = p99, decades = log10(p99/p1), `vs` LUT. Slip: `slip_normaliser(slip_max_m)` = linear [0, slip_max_m], `slip` LUT (hot).
- LUTs (stored in `/display/lut`, read by the viewer, never rebuilt): `diverging` RdBu_r, `magnitude` magma, `vs` viridis, `slip` hot.
- The viewer computes all of this in the fragment shader (§15.3); the Rust CPU port (`svs-core::colour`, f64) must match Python exactly, the shader (f32 on f16 data) within ±1 LUT index (§18).

## 8. `prepare`, `info`, `verify` (Python CLI, `cli.py`)

```
sim-vis-3d prepare SW4_INPUT SSI OUT.svs.h5 [--material DIR] [--rupture FIELDS.h5] [--receivers GLOB]
                   [--preset full|coarse|box] [--box xmin,xmax,ymin,ymax,depth] [--with-displacement]
                   [--ssi-quantity velocity|displacement] [--tolerance-relative 1e-3] [--workers 8]
                   [--memory-gb 8] [--force] [--overwrite]
sim-vis-3d info STORE [--json]
sim-vis-3d verify STORE --input SW4_INPUT --ssi SSI [--frames 16] [--seed 0] [--rupture FIELDS.h5]
                   [--receivers GLOB] [--sw4-log LOG] [--json]
sim-vis-3d schema (--write | --check) [PATH]
```

Exit codes: 0 ok; 2 bad input or data (including V1 or verification failures); 3 stale schema.

```python
class Preset(StrEnum): FULL = "full"; COARSE = "coarse"; BOX = "box"

@dataclass(frozen=True)
class PrepareOptions:
    preset: Preset = Preset.FULL; box_km: tuple[float, float, float, float, float] | None = None
    with_displacement: bool = False; ssi_quantity: Quantity | None = None   # None = auto (§5.1)
    tolerance_relative: float = 1e-3; workers: int = 8; memory_gb: float = 8.0
    force: bool = False; overwrite: bool = False

@dataclass(frozen=True)
class PrepareReport:
    output: Path; seconds: float; bytes_written: int; compression_ratio: float; f_max_hz: float
    quantity_check: Mapping[str, float]; m0_generator_nm: float | None; m0_sw4_nm: float | None
    warnings: tuple[str, ...]

def prepare(sw4_input: Path, ssi: Path, out: Path, *, material: Path | None = None,
            rupture_fields: Path | None = None, receivers: Sequence[Path] = (),
            options: PrepareOptions = PrepareOptions()) -> PrepareReport: ...
```

**Algorithm (one full decode pass).**
Measured by WP3 on the real `.ssi` (chunks `(10, 80, 52, 71)`): any read touching a chunk decodes all of it, so a depth plane over all frames costs as much as the whole component (5.3 s per component), and a full sweep of all 900 chunks takes 31 s. `prepare` therefore reads **whole-volume time blocks of 10 frames** (one SW4 time chunk, all i, j, k) with a small chunk cache (≤ 64 MiB, §19 rules) and builds everything from each block; it never reads planes or the surface layer separately.
0. **Pre-pass** (≈ 25% of a sweep, ≈ 8 s here): every 4th time block gives an estimate of `hmag_p99.9` (biased low, so the tolerance is conservative) and the spectral f_max if there is no prefilter.
1. **Main pass:** time blocks (all components) on a `ProcessPoolExecutor`. V1 (§5.1) accumulates from each block's surface layer and is decided before the atomic rename. Each worker accumulates exact per-node peaks and per-frame maxima, builds pyramid blocks, integrates displacement if asked (running sum carried in order), and **encodes chunks with `store/layout.py`'s codec** in memory, returning raw chunk bytes. The main process is the single writer (`write_direct_chunk`). Memory per worker is bufferInterval × 3 × ni·nj·nk × 4 B (220 MB here); above `memory_gb/workers`, i-slabs aligned to the chunk edge.
2. **Afterwards:** exact statistics and `/display`, surface, peaks, material (+ Vs pyramid), rupture products (`rupture.rupture_products` with SW4 rigidity and the prefilter at the pulse dt), receivers (relabelled), chunk-offset tables (layout v2), LUTs from `colour.LUTS`.
3. **Atomic write**, then `schema.validate_store`.

`store/layout.py` is the only module that knows codec, dtype and chunk shapes (`Layout` with `wavefield_chunks(level, shape)`, `encode(array) -> bytes`, `dataset_kwargs(...)`). WP4a implements the provisional layout; WP4b swaps in the ablation's (§19). Test case: about 1–2 min on 8 cores.

**`info`** prints shapes per level, frames and times, codec and chunking per dataset, stored vs raw bytes, compression ratio, statistics, `/display`, rupture summary (segments, Nc, M0, Mw, hypocentre, slip frames, moment-rate span) and receivers; `--json` gives the same as one object.

**`verify`** re-reads the store with `ViewStore` and checks it against the source within tolerance:
- schema conformance (`schema.validate_store`);
- for `--frames` random frames (seeded), every L0 node: |store − .ssi| ≤ `zfp_accuracy` (or the layout's stated bound) + 1e-7 m/s;
- each pyramid level equals the block mean of the stored finer level within the bound × 2;
- `/surface` equals L0 k = 0 (flat case) to the bound; peaks ≥ every sampled |value| and attained at some frame within the bound;
- statistics recomputed from `peak` exactly;
- receivers: the store's ENU columns equal the relabelled SW4 file; T1 at receiver nodes;
- rupture (with `--rupture`): slip history last frame vs `final_slip_m` ≤ 1e-6 m for cells with pulses; moment conservation (Σ rate·dt vs M0) ≤ 1e-9 relative; with `--sw4-log`, T3.
A JSON report lists each check with its measured worst case.

## 9. SW4 readers (`sw4/`, done)

Done (WP3; Python suite 472 tests, 99.77% coverage); the code is authoritative. What `prepare` relies on: `read_case(path) -> Sw4Case` (georef, h, extent, t_end, `ssi` specs with dumpInterval, bufferInterval, window and compression, `prefilter` (fc1, fc2, order, passes, kind), `source_kind`, rupture file, topography flag, receivers; `ssi_spec_for(path)`, `ssi_quantity()`); `SsiFile` (context manager; `header`: h, origin, azimuth, lon/lat, solver dt, start time, shape, chunks, filters, z-coordinate flag; `read(component, frames, i, j, k)`; checks that filter 32013 decodes and hints at `hdf5plugin`); `frame_times(header, dump_interval)`; `read_volimage`; `read_usgs` (columns t, x north, y east, z down; receivers written with `nsew=1` cannot be mapped back and are refused); `sw4/filter.py` (§5.3). Test-case facts WP3 asserts: dumpInterval 4, az 359.7657, prefilter (fc2 0.558235, order 4, passes 2), `source_kind == RUPTURE`, `ssi_quantity() == VELOCITY`.

---

# Part II: the Rust viewer (`svs`)

## 10. Architecture

### 10.1 One process, three faces

```
svs view STORE [--listen ADDR:PORT] [--state VIEW.json]   native window + embedded HTTP API (the product)
svs serve STORE [--listen ...] [--state VIEW.json]        the same session with no window (agents, CI, a GPU node)
svs ctl ...                             CLI client of the HTTP API
svs mcp [--url URL | --spawn STORE]     MCP stdio server over the HTTP API
svs check-store STORE [--deep]          reader self-check: schema, chunk table, Rust decode == libhdf5
svs api-schema                          JSON Schema of every API type (for docs/agent-api.md, MCP)
```

Inside `view`/`serve`, one session core owns the authoritative `ViewState`; the GUI and the HTTP server are two clients of it, in the same process, with the same command path (§12). Volume data goes store → mmap → parallel decode → `queue.write_texture`, never through a socket. Screenshots are rendered offscreen on the same wgpu device by the same scene code.

**Rejected:** a separate server process with the GUI as a client (doubles the data path for the human, who is the primary user, and needs a data protocol now rather than later); Python serving data (Python only writes the store).

### 10.2 Threads

| thread | owns | does |
|---|---|---|
| GUI (main; eframe) | egui context, the 3D-view target | each frame: read the latest `Snapshot` and `Status`, render the scene, paint panels, turn input into `Command`s and `submit` them |
| HTTP (tokio, 2 workers) | axum router | parse, authenticate, `submit`, wait on watch channels, return data |
| residency (1) | resident sets, caches, playback clock | plan targets from the snapshot (§16), queue decode jobs, upload finished buffers through the shared `Queue`, publish `Status`, advance playback |
| decode pool (rayon, cores − 1 = 7) | — | chunk decode, f32→f16, plane/series assembly |
| screenshot worker (1) | its own colour/depth targets and an egui context for overlays | wait for readiness, render offscreen, read back, PNG-encode |

`wgpu::Device` and `Queue` are `Send + Sync` (wgpu 30), so the residency and screenshot threads share them with the GUI. Screenshots therefore never depend on the window being drawn: on Wayland a minimised or occluded window gets no frame callbacks, and the spike's "render on the UI thread" pattern would stall an agent. The GUI creates the device itself and hands it to eframe with `egui_wgpu::WgpuSetup::Existing` (**PROVISIONAL R1**: check in WP-R6 that eframe 0.38 accepts it with Vulkan on the 2060; fallback: take eframe's device from `Frame::wgpu_render_state()` after start-up and build the engine then).

The backend is forced to **Vulkan** on Linux (`Backends::VULKAN`; override `WGPU_BACKEND`): in the spike, auto-selection picked NVIDIA's GL/EGL backend, which failed with "Parent device is lost".

### 10.3 Crates

| crate | wasm-safe | depends on | contents |
|---|---|---|---|
| `svs-schema` | yes | serde_json (build) | constants generated from `schema/svs-format.json` (§4.4) |
| `svs-core` | yes | svs-schema, glam (f64) | geometry port (§3), oblique planes, colour port (§7), camera maths (view/projection, rays), `SceneInfo` (grid, levels, frame times, display defaults) |
| `svs-session` | yes | svs-core, serde, schemars | `ViewState`, `Command`, reducer, `Event`, `Status`, API request/response types, `SessionHandle` trait |
| `svs-store` | trait + `SyntheticStore` yes; `hdf5` feature (default) native | svs-core, svs-schema; hdf5-metno, zfp-sys, memmap2, rayon behind `hdf5` | `SceneStore` trait, `SyntheticStore` (the analytic field of `tests/analytic.py`), `Hdf5Store`, chunk codecs, chunk tables |
| `svs-render` | yes | svs-core, svs-session, wgpu | pipelines, WGSL, texture types, upload helpers, offscreen target + readback, CPU picking |
| `svs-engine` | no | all above, rayon | `Engine` (session host, residency, playback, screenshot worker, headless device) |
| `svs-gui` | yes in principle (no threads, no I/O) | svs-session, svs-render, egui, egui_plot | panels, 3D-view interaction, plots, colour bar, compass; talks to the engine only through `SessionHandle` |
| `svs-server` | no | svs-session, svs-engine, axum, tokio | routes, auth, SSE |
| `svs` (bin) | no | all, eframe, clap, ureq, rmcp | subcommands of §10.1; `ctl` and `mcp` modules |

**Departures from the investigation's layout:** `ViewState`/`Command` get their own crate (separate owner from geometry); residency moves out of the wasm-safe renderer into `svs-engine`, because it needs threads and the store; `svs-gui` sees the engine only through a trait, which keeps the wasm door without a remote protocol today. `scripts/check-wasm-safe.sh` keeps the door honest cheaply: `cargo tree -e normal` for the wasm-safe crates must contain none of hdf5*, zfp*, tokio, rayon, memmap2, ureq. A real `wasm32` build check waits until a web client is wanted (it needs a wasm std from rust-overlay or fenix).

### 10.4 Frozen Rust interfaces (change = DESIGN.md edit by the owning WP)

```rust
// svs-store
pub trait SceneStore: Send + Sync {
    fn meta(&self) -> &StoreMeta;                              // grid, georef, frames, levels, stats, display, luts, quantities
    fn level_shape(&self, level: u8) -> [usize; 3];            // (ni_L, nj_L, nk_L)
    /// Whole frame of one level, requested components, [i][j][k] order, in the store's texture dtype (TexBuf).
    fn read_frame(&self, q: Quantity, level: u8, frame: usize, comps: CompMask) -> Result<TexFrame>;
    /// One L0 plane (slab of thickness 1), store order: depth (i,j); E-W (j,k); N-S (i,k).
    fn read_plane(&self, q: Quantity, axis: Axis, index: usize, frame: usize) -> Result<TexFrame>;
    /// Exact stored values (f32) of all three components at one L0 node.
    fn read_series(&self, q: Quantity, node: [usize; 3], frames: Range<usize>) -> Result<Series3>;
    fn read_surface(&self, q: Quantity, frame: usize) -> Result<TexFrame>;
    fn read_static(&self, what: StaticField, level: u8) -> Result<TexFrame>;  // PeakHmag, PeakMag, Vs, Mask
    fn rupture(&self) -> Option<&RuptureData>;                 // loaded eagerly: quads, slip, onsets, isochrones, moment rate
    fn receivers(&self) -> &[Receiver];
    fn decode_cost(&self, level: u8) -> CostEstimate;          // values/frame, chunks/frame; calibrated at open
}
/// GPU-ready data, tagged by dtype so the reader never converts needlessly (§15.2).
pub enum TexBuf {
    F16(Vec<half::f16>),                                       // store f16; or f32/u16 converted on the decode thread
    U8 { data: Vec<u8>, scale: f32, offset: f32 },             // value = offset + scale·q (per dataset, i.e. per component)
}
pub struct TexFrame { pub dims: [usize; 3], pub comps: Vec<TexBuf> /* in CompMask order */ }
// Plane image in geometry.py's (row, col) layout, f32 exact values; used by the API (§13.6).
pub fn plane_image(store: &dyn SceneStore, q: Quantity, slice: &PlaneSpec, frame: usize, level: u8) -> Result<Image3>;

// svs-session
pub trait SessionHandle: Send + Sync {
    fn submit(&self, origin: Origin, batch: CommandBatch) -> Result<Applied, CommandError>;
    fn snapshot(&self) -> Arc<Snapshot>;                       // ViewState + revision
    fn status(&self) -> Arc<Status>;
    fn scene(&self) -> &SceneInfo;
    fn series(&self, req: SeriesRequest) -> BoxFuture<'static, Result<SeriesData, ApiError>>;   // GUI plots use the same path
    fn moment_rate(&self, curve: MomentCurve) -> Option<Arc<MomentRate>>;
}

// svs-render
pub struct Renderer { /* pipelines, LUT texture, rupture buffers */ }
impl Renderer {
    pub fn new(gpu: &GpuContext, scene: &SceneInfo, statics: &StaticScene) -> Self;
    pub fn draw(&self, gpu: &GpuContext, target: &RenderTarget, view: &ViewInputs, resident: &ResidentView);
}
pub struct ViewInputs<'a> { pub state: &'a ViewState, pub camera: &'a Camera, pub size: [u32; 2] }
pub fn pick(scene: &SceneInfo, statics: &StaticScene, state: &ViewState, ray: &Ray) -> Option<PickHit>;
```

## 11. Toolchain

### 11.1 Versions and upgrade policy

Edition 2024; `rustc` 1.99.1 from nixpkgs, pinned by `flake.lock` (no rustup). Workspace dependencies (versions looked up 2026-12-05):

| crate | pin | note |
|---|---|---|
| wgpu | `=30.0.2` | same version egui-wgpu 0.38 uses |
| egui, eframe, egui-wgpu | `=0.38.0` | eframe features `wgpu`, `wayland`, `x11`, `default_fonts` |
| egui_plot | `=0.39.0` | |
| glam | `0.34.3` | f64 types for camera and picking |
| hdf5-metno / -sys | `=0.15.3` / `=0.12.7` | feature `zfp` (libhdf5 path for bit-identity tests); HDF5 1.14.6 from nixpkgs via pkg-config (do not set `HDF5_DIR`) |
| zfp-sys | `=0.4.3` | feature `static` (vendored zfp 1.0) |
| axum, tokio, tower-http | `0.8.9`, `1.54`, `0.7.1` | |
| serde, serde_json, schemars | `1`, `1.0.154`, the version rmcp 3.12.1 requires | |
| rmcp | `=3.12.1` | official MCP Rust SDK, stdio transport |
| clap, ureq | `4.6`, `3.5.2` | |
| rayon, memmap2, half, bytemuck, image | `1.12`, `0.9`, `2` (`bytemuck`), `1`, `0.25` (png only) | |
| zstd, lz4_flex | `0.14.5`, `0.14.2` | only if the ablation chooses them |

Policy: `Cargo.lock` and `flake.lock` are committed. The egui family, wgpu and rmcp are exact-pinned and upgraded **together, deliberately**, in one change that reruns the golden screenshots and the H-smoke (§18.7); budget 0.5–1 day per upgrade (REPORT §2: egui 0.38 and wgpu 30 broke several APIs). Other crates are caret-pinned; `cargo update` monthly. No upgrade during a milestone.

### 11.2 Nix flake (repo root)

`flake.nix` (nixpkgs-unstable, x86_64-linux) provides three dev shells and no package for now:

- **`default`** (workstation): rustc, cargo, clippy, rustfmt, rust-analyzer, pkg-config, cmake, clang + `LIBCLANG_PATH` (bindgen for zfp-sys), hdf5, vulkan-loader, vulkan-tools, wayland, libxkbcommon, libX11/Xcursor/Xi/Xrandr/Xext/xcb, libglvnd, mesa (lavapipe), uv, hyperfine. `CARGO_TARGET_DIR=$PWD/target`; `PATH` gains `target/release`.
- **`lavapipe`**: as `default`, but `VK_DRIVER_FILES=${mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json` and no host driver, plus `Xvfb` and `xdotool` for the GUI smoke test (§18.7): CI, golden screenshots, machines without a GPU.
- **`ci`**: `lavapipe` without the GUI-only tools.

**NVIDIA on this non-NixOS host** (found in the spike): the Nix vulkan-loader cannot see Arch's ICD. `nix/hostgl.sh`, run by the `default` shell hook, does what the spike did by hand, but generated for the running driver:
1. read the version from `/sys/module/nvidia/version` (620.73.04 now);
2. create `${XDG_CACHE_HOME:-~/.cache}/sim-vis-3d/hostgl-<version>/` with symlinks to **only** `/usr/lib/libGLX_nvidia.so.0`, `libEGL_nvidia.so.0`, `libnvidia-*.so.<version>` and `libnvidia-api.so.1` (never host libc);
3. write `nvidia_icd.json` there (`"library_path": "/usr/lib/libGLX_nvidia.so.0"`, API version from the host's `/usr/share/vulkan/icd.d/nvidia_icd.json`);
4. export `VK_DRIVER_FILES` to it and `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` (without it NVIDIA's ICD returns no `vkCreateInstance`);
5. with no NVIDIA module loaded, fall back to the lavapipe ICD and say so.

The runtime library path (vulkan-loader, wayland, xkbcommon, X libs, libglvnd, hdf5, the hostgl dir) is **not** exported as `LD_LIBRARY_PATH` for the whole shell, because uv's Python in the same shell must not pick up Nix-glibc libraries. It goes into `SVS_RUNTIME_LD_PATH`, and `.cargo/config.toml` sets `runner = "nix/with-runtime"` (a 3-line script that prefixes `LD_LIBRARY_PATH` for the Rust process only); `target/release/svs` is invoked through the same wrapper by a shell function `svs`. **PROVISIONAL R2:** host NVIDIA libraries load into a Nix-glibc process only while nixpkgs' glibc is at least Arch's (true now); the check is the G1 run, and the fallback is nixGL's `nixGLNvidia` pinned to the driver version.

Usage: `nix develop --command svs view /tmp/case.svs.h5`; CI: `nix develop '.#ci' --command scripts/ci.sh` (fmt --check, clippy -D warnings, tests, `check-wasm-safe.sh`, schema check, golden regeneration diff).

## 12. The session model

### 12.1 `ViewState` (svs-session; serde, schemars; all quantities in API units)

```rust
pub struct ViewState {
    pub time: TimeState,
    pub slices: Vec<Slice>,              // list order = GUI order; ids stable for the session
    pub layers: Layers,
    pub display: DisplayState,
    pub camera: Camera,
    pub picks: Vec<Pick>,                // at most 8; oldest dropped
    pub plot: PlotState,
    pub lod: LodPolicy,
    pub next_slice_id: u32, pub next_pick_id: u32,
}
pub struct Snapshot { pub revision: u64, pub state: ViewState, pub last_origin: Origin }

pub struct TimeState { pub frame: u32, pub playing: bool, pub speed: f64 /* sim s per wall s, 0.05..=8 */,
                       pub looping: bool, pub direction: i8 /* +1 | -1 */ }
// time_s is derived: frame_times[frame]; serialised alongside as a read-only field.

pub struct Slice { pub id: u32, pub orientation: Orientation, pub visible: bool, pub layer: SliceLayer,
                   pub label: Option<String> }
pub enum Orientation {                       // axis slices store the exact L0 node index
    Depth { k: u32 }, EastWest { i: u32 }, NorthSouth { j: u32 },
    Oblique { point_km: [f64; 3], strike_deg: f64, dip_deg: f64 },   // §3
}
pub enum SliceLayer { Wave, Vs, WaveOverVs { wave_opacity: f32 } }   // blend inside one shader: no coplanar quads

pub struct Layers { pub surface: bool, pub rupture: bool, pub hypocentre: bool, pub isochrones: bool,
                    pub receivers: bool, pub pick_markers: bool, pub domain_box: bool, pub compass: bool,
                    pub colour_bar: bool, pub labels: bool }
// defaults: surface, rupture, hypocentre, pick_markers, domain_box, compass, colour_bar, labels on; isochrones, receivers off

pub struct DisplayState {
    pub quantity: Quantity, pub kind: DisplayKind,
    pub scale: Option<Scale>,          // None = kind default (§7)
    pub vmax: Option<f64>,             // None = /display {kind}_vmax; in the quantity's unit
    pub decades: Option<f64>,          // None = 2
    pub surface_own_range: bool,       // default true
    pub vs_range_m_s: Option<[f64; 2]>,// None = /material/vs [p1, p99]
    pub slip_max_m: Option<f64>,       // None = /rupture slip_max_m
}

pub struct Camera { pub target_km: [f64; 3], pub yaw_deg: f64 /* eye azimuth from target, clockwise from +Y */,
                    pub pitch_deg: f64 /* eye elevation, -89..=89 */, pub distance_km: f64,
                    pub projection: Projection /* Perspective { fov_y_deg } | Orthographic { height_km } */,
                    pub vertical_exaggeration: f64 /* default 1; view-only, never changes API positions */ }

pub struct Pick { pub id: u32, pub target: PickTarget, pub node: [u32; 3] /* L0 */, pub node_km: [f64; 3],
                  pub hit_km: [f64; 3], pub colour: [u8; 3], pub label: String }
pub enum PickTarget { Slice { id: u32 }, Surface, Rupture { segment: String, cell: [u32; 2] }, Receiver { name: String }, World }

pub struct PlotState { pub mode: PlotMode /* Auto | Picks | MomentRate */, pub components: SeriesFrame /* Enu | Sw4 */,
                       pub moment_curve: MomentCurve, pub show_moment_strip: bool }
pub struct LodPolicy { pub play_level: LevelChoice /* Auto | Level(u8) */, pub pause_full_resolution: bool }
```

Initial state: depth slice at 2 km (k from `index_from_user`), E–W and N–S sections through the hypocentre (or the domain centre), frame 0, paused, speed 1, camera framing the domain from the south-west at pitch 35°.

### 12.2 Commands and the reducer

```rust
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Command {
    SetTime { time_s: f64 },                  // snaps to the nearest frame (floor(u + 0.5) on frame index)
    SetFrame { frame: u32 }, StepFrames { delta: i32 },
    Play, Pause, TogglePlay, SetSpeed { speed: f64 }, SetLooping { looping: bool },
    AddSlice { spec: SliceSpec, label: Option<String> },        // -> Applied.created = [SliceId]
    MoveSlice { id: u32, to: SlicePosition },                  // PositionKm(f64) | DeltaKm(f64) | Index(u32) | DeltaNodes(i32)
    SetOblique { id: u32, point_km: Option<[f64; 3]>, strike_deg: Option<f64>, dip_deg: Option<f64> },
    RemoveSlice { id: u32 }, SetSliceVisible { id: u32, visible: bool }, SetSliceLayer { id: u32, layer: SliceLayer },
    SetLayers { layers: LayersPatch },        // only the given fields change
    SetDisplay { display: DisplayPatch },     // kind, scale, vmax, decades, quantity, surface_own_range, ranges
    ResetDisplay,
    SetCamera { camera: CameraPatch }, ResetCamera, FrameAll,
    AddPick { hit: PickHit },                 // already resolved (§12.3)
    RemovePick { id: u32 }, ClearPicks,
    SetPlot { plot: PlotPatch }, SetLod { lod: LodPolicy },
    LoadView { view: SavedView, strict: bool },   // replace the whole ViewState (§12.5)
    Advance,                                  // playback driver only: next frame in `direction`
}
pub enum SliceSpec { Depth { depth_km: f64 }, EastWest { north_km: f64 }, NorthSouth { east_km: f64 },
                     Oblique { point_km: [f64; 3], strike_deg: f64, dip_deg: f64 } }
pub struct CommandBatch { pub commands: Vec<Command>, pub if_revision: Option<u64> }
pub enum Origin { Gui, Api { client: String }, Playback }

pub fn reduce(scene: &SceneInfo, state: &ViewState, batch: &CommandBatch)
    -> Result<(ViewState, Vec<Effect>), CommandError>;      // pure; all-or-nothing per batch
```

- **Purity.** No clock, I/O or GPU in `reduce`. Positions convert with `svs-core` (the §3 rule; `PositionKm` for a depth slice is depth in km, for E–W world Y, for N–S world X). Out-of-range positions **clamp** and report the clamp in `Applied.notes`; unknown ids and invalid values (vmax ≤ 0, log scale on a signed kind, dip outside [0, 90]) are errors.
- **Revisions.** Each accepted batch increments `revision` by 1 (a batch is atomic). `if_revision` gives optimistic concurrency: a mismatch is `409 conflict`, so an agent can avoid overwriting a human's concurrent change.
- **Host.** `Engine` holds `Mutex<Snapshot>`; `submit` runs `reduce` under the lock, publishes the new `Arc<Snapshot>` on a `tokio::sync::watch` channel, and broadcasts `Event`s. Both the GUI (input → commands) and HTTP handlers call `submit`; there is no other way to change state. A slice drag submits one `MoveSlice` per pointer move (cheap: index arithmetic).
- **Playback.** The residency thread submits `Advance` (origin `Playback`) when playing, the next frame is resident at the play level, and 1/(speed·frame rate) has elapsed since the last advance. Playback therefore slows rather than skips when data lags, and `Status.playback.data_limited` says so (the spike's behaviour, now tied to frame times).

### 12.3 Data loading in state: "what I asked for is on screen"

Residency is **observed state**, kept out of `ViewState` so the reducer stays pure, and published as `Status`:

```rust
pub struct Status {
    pub planned_revision: u64,      // revision the residency manager last planned for
    pub ready_revision: u64,        // latest revision whose whole target set is resident on the GPU
    pub ready: bool,                // ready_revision == current revision (and not playing)
    pub shown_frame: u32,           // frame of the data actually drawn (may lag while loading)
    pub volume: LevelStatus,        // { shown: Option<u8>, target: u8 }
    pub slices: Vec<SliceStatus>,   // { id, shown_level, target_level, source: Volume | Plane, frame }
    pub pending: Pending,           // { decode_jobs, picks_without_series: Vec<u32> }
    pub playback: PlaybackStatus,   // { effective_speed, data_limited }
    pub memory: MemoryStatus,       // { ram_bytes, ram_budget, vram_bytes, vram_budget }
    pub preload: PreloadStatus,     // { level, frames_done, frames_total }
    pub gpu: GpuInfo,               // { adapter, backend, driver }
    pub gui_view_rect: Option<[f32; 4]>,   // 3D view in window physical px (x, y, w, h); None headless
}
```

The **target set** of a revision (§16) is: the volume at the target level for `frame`, an L0 plane for each visible axis slice when paused and `pause_full_resolution`, the static textures any layer needs, the series of every pick, the surface frame if the surface is on. `ready_revision = R` once all of R's targets are uploaded; a revision that changes nothing the data depends on (camera, layers) is ready at once. "Ready" is defined on residency, not on a presented window frame, so it is deterministic headless and with a hidden window. Waiting is `GET /api/v1/wait?revision=R&until=ready` or `"wait": "ready"` on a command batch. While playing, `ready` is false by definition and waits return `409 playing` unless `allow_playing=true`.

### 12.4 Events

`GET /api/v1/events` (Server-Sent Events; also consumed in-process by the GUI's activity indicator):

```
event: state   data: {"revision": 42, "origin": {"api": {"client": "claude"}}, "ops": ["move_slice"], "changed": ["slices"]}
event: ready   data: {"revision": 42, "shown_frame": 51}
event: status  data: {...Status, throttled to 4 Hz while loading}
event: error   data: {"code": "decode_failed", "message": "...", "detail": {...}}
```

`Advance` events are coalesced to at most 10 per second. A ring of the last 1024 events supports `?since=REVISION`. The GUI shows API-originated changes as a short toast ("claude: moved E–W section 2 to 18.0 km"), so the human sees what the agent does; agents see GUI changes as `origin: gui` events.

### 12.5 Session files

A saved view is how an agent hands a view to the human, and how a human keeps one:

```rust
pub struct SavedView { pub svs_view_version: u32 /* 1 */, pub store: StoreFingerprint, pub state: ViewState,
                       pub positions: SavedPositions /* per slice position_km, per pick node_km, time_s */ }
pub struct StoreFingerprint { pub path: String, pub format_version: u32, pub ssi_header_sha256: String,
                              pub shape: [u32; 3], pub h_m: f64, pub nt: u32 }
```

- **Where views come from and go.** `GET /state` returns a `SavedView` plus `revision` and `status`; `POST /state` accepts that body verbatim (the top-level `revision` and `status` are ignored), as does `svs view|serve STORE --state VIEW.json`, `svs ctl load`, and the GUI's File → Open view. Every route maps to one `LoadView` command, so loading has the same revision, event and `wait=ready` semantics as any batch.
- **Versioning.** `svs_view_version` versions the serialised `ViewState`. It is bumped on any incompatible change to the §12 types. Older versions are migrated by explicit functions in `svs-session`, or refused with `422 invalid`. Unknown fields inside `state` are refused; missing optional fields take defaults.
- **Another store.** Fingerprints match on (`ssi_header_sha256`, `shape`, `h_m`, `nt`); `path` and `format_version` are informational, so a re-`prepare` of the same run with another layout matches. On a mismatch (another case, or a `box`/`coarse` store of it) the load still succeeds unless `strict=true` (`409 conflict`): axis slices are re-derived from the saved `position_km` rather than the index, the frame snaps to the nearest frame of the saved `time_s`, picks re-snap from `node_km` and reload their series, an absent quantity falls back to velocity and an absent rupture turns its layers off, while explicit `vmax`, ranges and the camera are kept. Every adjustment is listed in `Applied.notes`, exactly like command clamping. On a match, indices load as saved.

## 13. The agent API (HTTP/JSON, `svs-server`)

Base URL `http://127.0.0.1:7878/api/v1` (port configurable; `0` picks a free one). Request and response bodies are JSON unless stated; arrays of numbers are plain JSON arrays or NumPy `.npy` (v1.0, little-endian, C order) with `format=npy`.

### 13.1 Conventions

| quantity | unit / convention |
|---|---|
| positions | world km [X, Y, Z] of §3: X grid east, Y grid north, Z up (negative below the datum) |
| slice positions | depth slice `depth_km` (positive down from z = 0), E–W `north_km` (world Y), N–S `east_km` (world X); oblique `point_km`, `strike_deg` (clockwise from grid north), `dip_deg` |
| nodes | L0 indices [i, j, k] (SW4 order) |
| time | `time_s` SW4 seconds; `frame` index into `/time/frame_s` |
| velocity | m/s; components `e, n, u` (map-grid ENU, §3) or `x, y, z` (SW4, z down) with `components=sw4` |
| angles | degrees |
| colour range | `vmax` in the quantity's unit, `decades` dimensionless |

### 13.2 Routes

| route | request | response |
|---|---|---|
| `GET /health` | — | `{"ok": true, "version": "0.1.0", "store": "/tmp/case.svs.h5", "gpu": {...}}` |
| `GET /info` | — | store summary: grid (h_m, origin_m, shape), levels with shapes, `frames` {n, t0_s, dt_s}, quantities, display defaults per kind, Vs range, rupture summary (segments, n_cells, hypocentre_km, slip_max_m, m0_nm, moment-rate span), receivers (name, node, position), units, `world_frame`, `format_version`, layout |
| `GET /state` | — | `{"svs_view_version": 1, "store": StoreFingerprint, "revision", "state": ViewState, "status": Status}`: a `SavedView` plus extras |
| `POST /state` | a `GET /state` body (or a saved file) verbatim, `?strict=false` | as `POST /commands` (it is one `load_view` command, §12.5) |
| `GET /project` | `?world_km=X,Y,Z&view=gui` | `{"screen_px": [x, y], "visible": true}`: window pixels of a world point (GUI smoke test, agents) |
| `POST /commands` | `{"commands": [Command...], "if_revision": 41, "wait": "none"\|"ready", "timeout_ms": 30000}` | `{"revision": 42, "created": {"slices": [3], "picks": []}, "notes": [...], "state": ViewState, "status": Status}` |
| `GET /wait` | `?revision=42&until=ready&timeout_ms=30000[&allow_playing=true]` | `{"revision", "status"}` or `504 timeout` |
| `GET /events` | `?since=40` | SSE (§12.4) |
| `POST /pick` | `{"world_km": [X,Y,Z]}` or `{"screen_px": [x, y], "view": "gui" \| {"camera": Camera, "size": [w, h]}}`; `"add": true` | `{"hit": PickHit \| null, "pick_id": 4 \| null, "revision": 43}` |
| `GET /series` | `?pick=4` or `?node=80,80,0` or `?world_km=16,16,0`; `&components=enu\|sw4&quantity=velocity&frames=0:250&format=json\|csv\|npy` | `{"time_s": [...], "e": [...], "n": [...], "u": [...], "units": "m/s", "node": [80,80,0], "node_km": [...], "source": "store L0, exact"}` |
| `GET /moment-rate` | `?curve=sw4_mu_prefiltered&t0=-4&t1=12&format=json\|npy` | `{"curve", "time_s", "rate_nm_s", "m0_nm", "units": "N m/s"}` (time may be negative) |
| `GET /rupture` | — | segments (name, n_cells, cell grid shape), hypocentre_km, slip_max_m, m0_nm {generator, sw4}, slip_time_s |
| `GET /rupture/slip` | `?time_s=5.0&segment=…&format=json\|npy` | `{"time_s", "cell_ij", "slip_m" (so far, from the history), "final_slip_m", "onset_s"}` |
| `GET /receivers`, `GET /receivers/{name}` | `&components=enu` | list; or the stored receiver series plus its node and the store's series at that node |
| `GET /slices/{id}/image` | `?what=components\|display\|vs\|rgb&frame=&level=0\|shown&components=enu\|sw4&format=npy\|json` | §13.6 |
| `POST /screenshot` | §13.5 | `image/png` |
| `GET /screenshot.png` | `?width=&height=&overlays=colour_bar,compass,time,labels` | `image/png` (session camera) |

`Command` JSON examples:

```json
{"op": "set_time", "time_s": 5.3}
{"op": "add_slice", "spec": {"depth": {"depth_km": 4.0}}, "label": "4 km"}
{"op": "move_slice", "id": 2, "to": {"position_km": 18.0}}
{"op": "add_slice", "spec": {"oblique": {"point_km": [21.568, 17.45, -5.9], "strike_deg": 59, "dip_deg": 60}}}
{"op": "set_layers", "layers": {"isochrones": true, "surface": false}}
{"op": "set_display", "display": {"kind": "up", "vmax": 0.05, "scale": "asinh"}}
{"op": "set_camera", "camera": {"yaw_deg": 200, "pitch_deg": 30}}
```

`PickHit` (also embedded in `Pick`):

```json
{"target": {"rupture": {"segment": "seg0", "cell": [40, 61]}}, "hit_km": [21.55, 17.46, -5.91],
 "node": [87, 78, 30], "node_km": [21.6, 17.4, -6.0],
 "value": {"time_s": 5.3, "kind": "hmag", "display": 0.0412, "e": 0.031, "n": -0.027, "u": 0.008},
 "rupture": {"onset_s": 2.11, "slip_so_far_m": 0.42, "final_slip_m": 0.57}}
```

`value` is read from the store's L0 series (exact), not from the GPU texture.

### 13.3 Errors

`{"error": {"code": "...", "message": "...", "detail": {...}}}` with:

| HTTP | code | when |
|---|---|---|
| 400 | `bad_request` | malformed JSON, unknown op or field |
| 401/403 | `unauthorised` / `forbidden` | missing or wrong token; bad `Host` or foreign `Origin` |
| 404 | `not_found` | unknown slice, pick, receiver, segment, curve |
| 409 | `conflict` / `playing` | `if_revision` mismatch; waiting for `ready` while playing |
| 422 | `invalid` | value out of domain (vmax ≤ 0, dip > 90, frame ≥ nt, quantity absent) |
| 503 | `unavailable` | store or GPU failure; headless without an adapter |
| 504 | `timeout` | `wait` or screenshot readiness exceeded `timeout_ms`; body includes `status` |

### 13.4 Picking

- **By world position:** snap to the nearest L0 node per §3 (each axis independently, clamped); the target is the visible slice whose plane lies within h/2 of the position, else `world`.
- **By screen position:** a ray through the pixel centre of the given view (`"gui"` = the window's current camera and viewport, from `Status.gui_view_rect`, 1600×1000 when headless; or an explicit camera and size), intersected on the CPU in f64 (§15.7). Vertical exaggeration is undone before snapping.
- `"add": false` returns the hit without changing state.

### 13.5 Screenshots

```json
POST /api/v1/screenshot
{"width": 1600, "height": 1000,
 "camera": null,                       // or a full/partial Camera merged onto the session camera
 "time_s": null,                       // or a time: rendered from private textures, session unchanged
 "overlays": {"colour_bar": true, "compass": true, "time": true, "labels": true, "picks": true},
 "resolution": "target",               // "target" = what the session would show when ready; "full" = L0 planes for axis slices
 "wait": "ready", "timeout_ms": 30000, "msaa": 1, "background": "dark" | "light"}
```

- Rendered by the screenshot worker with the session's slices, layers and display; `camera` and `time_s` overrides **never** touch the session (the human's view is undisturbed). For other differences an agent changes the shared session, deliberately visible to the human.
- Response headers: `X-Svs-Revision`, `X-Svs-Frame`, `X-Svs-Levels` (JSON of the level drawn per slice), `X-Svs-Adapter`.
- **Deterministic:** no hover or selection highlights, no animation clock, fixed egui fonts, MSAA off by default, slip interpolated from the frame time. Same store, state, request and adapter → identical PNG bytes (golden tests under lavapipe, §18.5).
- Size up to the adapter's `max_texture_dimension_2d`; overlays scale with height (colour bar 4% of the height).

### 13.6 Plane image under a slice

`GET /slices/{id}/image?what=components&frame=51&level=0&format=npy`:
- axis slices: the §3 image layout (`image[row, col]`), shape `(3, rows, cols)` f32 for `components` (`e, n, u` by default), `(rows, cols)` for `display` (the display scalar, before normalisation) and `vs`, `(rows, cols, 3)` u8 for `rgb` (CPU colour path, identical to Python `to_rgb`);
- oblique slices: resampled on a grid of spacing h_L in local (x, y) over the bounding rectangle of the plane ∩ domain box; trilinear on the stored level; outside the box NaN (or `MASKED_RGB`);
- headers (or a JSON envelope with `format=json`): `origin_km`, `axis_x_km`, `axis_y_km`, `cell_km`, `level`, `frame`, `time_s`, and for axis slices `node_of_pixel` (the §3 formula as a string plus the fixed index).
Values come from `plane_image` (exact f32 from the store, not GPU f16).

### 13.7 Security

- Binds `127.0.0.1:7878` by default. `--listen ADDR:PORT` binds elsewhere (e.g. the Tailscale address); `0.0.0.0` needs `--listen-all`.
- **A bearer token is always required** (`Authorization: Bearer …`): any local process, including browser JavaScript via DNS rebinding, can reach loopback, and the token costs nothing because clients read it from the discovery file. A fresh 128-bit token per run (or `--token-file`); `--no-token` is accepted only on loopback and prints a warning.
- Discovery file `$XDG_RUNTIME_DIR/sim-vis-3d/session-<pid>.json` (mode 0600; that directory is per-user tmpfs): `{"url", "token", "pid", "store", "started_utc"}`; `svs ctl` and `svs mcp` use the newest live one unless given `--url`/`--token`.
- Requests whose `Host` is not the bound address or `localhost`, or that carry an `Origin` other than the server's own, are refused (403). No CORS. Plain HTTP: over Tailscale the transport is WireGuard-encrypted; TLS is not provided.
- No outward connections; nothing is exposed beyond the bound address.

## 14. Thin clients: CLI and MCP

### 14.1 `svs ctl` (clap + ureq; one HTTP call per verb)

```
svs ctl state [--json] [--save VIEW.json]  svs ctl load VIEW.json [--strict]   svs ctl wait [--revision R]
svs ctl time 5.3 | --frame 52 | --step 1    svs ctl play [--speed 0.5] | pause
svs ctl slice add depth 4 | ew 18 | ns 16 | oblique X,Y,Z --strike 59 --dip 60
svs ctl slice move ID 18.0 | --by 0.2 | --nodes 1     svs ctl slice rm ID | show ID | hide ID | layer ID vs
svs ctl layers --on isochrones --off surface          svs ctl display --kind up --vmax 0.05 [--scale asinh]
svs ctl camera --yaw 200 --pitch 30 --distance 40     svs ctl pick --world X,Y,Z | --screen x,y [--no-add]
svs ctl series --pick 4 [--csv out.csv]               svs ctl moment-rate [--curve sw4_mu] [--csv out.csv]
svs ctl image ID --what components --npy out.npy      svs ctl screenshot out.png [--size 1600x1000] [--yaw ...]
svs ctl events                                        svs ctl apply commands.json
```

Exit codes: 0 ok; 1 API error (message printed); 2 no running session found.

### 14.2 `svs mcp` (rmcp 3.12.1, stdio)

Connects to a running session (discovery file or `--url`), or with `--spawn STORE` starts `svs serve STORE` headless and owns it. Tools (input schemas generated from the svs-session types with schemars, so the MCP and HTTP shapes cannot diverge):

| tool | does | returns |
|---|---|---|
| `viewer_info` | `GET /info` | JSON text |
| `viewer_state` | `GET /state` | JSON text |
| `apply_commands` | `POST /commands` (any `Command` list, `wait`) | JSON text (revision, created ids, notes) |
| `set_time` | time_s, frame or step | JSON text |
| `add_slice` / `move_slice` / `remove_slice` | as the commands | JSON text |
| `set_display`, `set_layers`, `set_camera` | patches | JSON text |
| `pick` | world or screen position | PickHit JSON |
| `get_series` | pick id, node or world position; components | JSON (time_s and three arrays; at most 4000 samples, else decimated with a note) |
| `get_moment_rate` | curve, time window | JSON |
| `get_slice_image` | slice id, what, frame, level; `save_npy` path | summary (shape, min, max, percentiles, NaN count) and, if ≤ 64×64, the array; with `save_npy`, the path written |
| `screenshot` | the §13.5 request | **MCP image content** (base64 PNG, `image/png`) plus a text block with revision, frame and levels |
| `wait_ready` | timeout | status JSON |

Configured in Claude Code as `{"command": "nix", "args": ["develop", "/home/jake/src/sim_vis_3d", "--command", "svs", "mcp"]}`. **PROVISIONAL R6:** rmcp 3.12.1's image content renders in Claude Code (check in M3; in M1 agents use `svs ctl` and read PNG files).

## 15. Rendering (`svs-render`)

### 15.1 Scene, passes and order

All geometry is **opaque** with a depth test, drawn into an `Rgba8Unorm` colour target holding sRGB-encoded bytes plus `Depth32Float`:

1. clear;
2. slices: one draw per visible slice (axis slices and the surface sample the volume or their L0 plane texture; oblique slices sample the volume, clipped to the box in the fragment shader);
3. free surface (flat quad at the k = 0 plane now; a heightfield mesh from `/topography/surface_z_m` later). A depth slice at k = 0 hides the surface layer (same data, no z-fighting);
4. rupture mesh, **depth-biased away from the camera** (`DepthBiasState { constant: 2, slope_scale: 1.0 }`);
5. isochrones as line lists, unbiased, so they win against the coplanar mesh (§6);
6. domain box and slice outlines (lines);
7. markers with the depth test off: hypocentre star (14 px), pick markers (pick colour, 10 px), receivers (triangles): reference points stay visible through slices;
8. overlays in screen space through egui's painter (GUI and screenshot share the code): colour bar, compass, time, slice labels.

Opaque because: intersecting slices and a fault inside the volume are correct with a depth buffer and no sorting, results are independent of draw order (deterministic goldens), and colour fidelity is exact. Translucency was rejected: correct order-independent transparency costs a sorting or OIT pass for little analytical gain; "wave over Vs" is a blend inside one shader instead.

Colours: LUTs are an `Rgba8Unorm` 256 × 4 texture (rows: diverging, magnitude, vs, slip) read with `textureLoad` at index floor(s·255 + 0.5), so LUT bytes reach the target unchanged (no sRGB round trip). **PROVISIONAL R3:** egui 0.38 displays a registered `Rgba8Unorm` native texture without re-encoding (the spike used `Rgba8UnormSrgb`); check in WP-R6, fallback: an sRGB target with the LUT as `Rgba8UnormSrgb`, accepting ±1 colour steps.

### 15.2 Textures and the world-to-texture mapping

Per wavefield level in use, **three 3D textures** (x, y, z SW4 components), width nk_L, height nj_L, depth ni_L, so `[t, i, j, k]` uploads with no transpose. Static 3D textures (single component): peak hmag, Vs, mask (topography). Per visible axis slice, an optional **L0 plane** (three 2D textures) in store order: depth slice (u = j, v = i), E–W (u = k, v = j), N–S (u = k, v = i).

Mapping for level L, precomputed on the CPU in f64 as a 3×4 affine matrix, uploaded as f32 (error ≤ 3e-5 km at 400 km, ≪ h):

```
x0_L = x0 + (2^L − 1) h/2,  likewise y0_L, z0_L;   h_L = 2^L h
u = ((−1000 Z − z0_L)/h_L + 0.5) / nk_L        (texture x  ↔ k)
v = (( 1000 X − y0_L)/h_L + 0.5) / nj_L        (texture y  ↔ j)
w = (( 1000 Y − x0_L)/h_L + 0.5) / ni_L        (texture z  ↔ i)
```

Node centres sit at texel centres, matching §3's cells; nearest sampling reproduces floor(u + 0.5) except exactly on a half-way boundary. Sampling is **linear** with clamp-to-edge (components are interpolated before the nonlinear display scalar, which is the physically meaningful order). Axis slices sit exactly on nodes, so the plane texture needs no interpolation across the normal.

Texture formats by store dtype (§4.3, constraint 6); the conversion column is done inside `svs-store` and the result is a `TexBuf` (§10.4), so every ablation outcome fits the frozen trait:

| store dtype | CPU step | texture | shader |
|---|---|---|---|
| f16 | none | `R16Float` | direct |
| f32 | f32→f16 on the decode thread | `R16Float` | direct |
| u16 + per-dataset scale, offset | → f16 (v = offset + scale·q) | `R16Float` | direct; `R16Unorm` rejected (native-only feature, closes the WebGPU door) |
| u8 + per-dataset scale, offset | none (`TexBuf::U8`) | `R8Unorm` | v = offset_c + scale_c·(255·t) from a uniform per component |
| u8/u16 with per-chunk or per-frame scale | → f16 | `R16Float` | direct |

f16 keeps a relative precision of 4.9e-4 (absolute 6e-8 m/s in the subnormal range), far below the store's error bound and a colour step; **PROVISIONAL R4**, checked by `verify`'s f16 round-trip statistic. Masked nodes (topography) are NaN in f16 and drawn `MASKED_RGB`.

### 15.3 Fragment shader inputs

```wgsl
struct Frame {                 // group 0, binding 0: per view
  view_proj: mat4x4<f32>, eye_km: vec4<f32>, viewport: vec4<f32>,
  vert_exag: f32, time_s: f32, slip_frame: f32, _pad: f32,
};
struct Display {               // group 0, binding 1
  kind: u32, scale: u32, signed_: u32, lut_row: u32,     // §7
  vmax: f32, decades: f32, sin_az: f32, cos_az: f32,
  surface_vmax: f32, vs_log_lo: f32, vs_log_hi: f32, wave_opacity: f32,
  q_scale: vec4<f32>, q_offset: vec4<f32>,               // u8 path only; identity otherwise
};
struct Level { tex_from_world: mat3x4<f32>, };          // group 1, binding 0: §15.2 affine for the bound level
// group 1: textures vx, vy, vz (3D), peak (3D), vs (3D), lut (2D 256x4), sampler (linear, clamp)
struct SliceUniform {          // group 2: one per slice draw
  origin_km: vec4<f32>, axis_x_km: vec4<f32>, axis_y_km: vec4<f32>,  // quad corner and edge vectors
  plane_from_world: mat3x4<f32>, use_plane: u32, layer: u32, is_surface: u32, highlight: u32,
};
// group 2: plane textures px, py, pz (2D), or 1x1 dummies when use_plane == 0
```

Per fragment: world position → (plane or volume) texture coordinate → the three components c → display scalar (`hmag` √(cx²+cy²), `mag`, `up` −cz, `east` cx·sin az + cy·cos az, `north` cx·cos az − cy·sin az, `peak_hmag` from the peak texture) → normaliser (§7 formulas in f32; WGSL has `asinh` and `log2`) → LUT index → colour; Vs layer: log10(Vs) normalised between `vs_log_lo/hi`; `WaveOverVs` mixes the wave colour over Vs with weight `wave_opacity·s` (signed kinds: |2s − 1|). The surface uses `surface_vmax` when `surface_own_range`. Changing kind, scale, range or LUT is a uniform write: no data reload.

### 15.4 Vs, surface and topography

Vs: `/material/L{L}/vs` at the pause level (L0 `/material/vs` for the test case), uploaded once. The surface: `/{quantity}/surface` frames (full resolution) when the surface frame's decode fits the play budget, else the k = 0 layer of the play-level volume. Topography (M5): heightfield mesh of `surface_z_m` at the surface resolution, coloured from the surface texture; masked nodes grey.

### 15.5 Rupture

Per segment: vertex buffer of `quad_vertices_km` with a per-vertex cell index, the `triangles` index buffer, and one storage buffer of `slip_m` (nr × Nc f32; 2.3 MB here; production up to ~10⁵ cells × 300 frames = 120 MB, within the 2060's limits; the device is requested with the adapter's limits). Vertex shader: f = clamp((t − slip_t0)/frame_dt, 0, nr − 1); slip = mix(slip[⌊f⌋], slip[⌈f⌉], fract f); after the history ends, its last frame (§6). Colour: `slip` LUT over [0, `slip_max_m`] (linear). Cells with onset > t are drawn a fixed dark grey (60, 60, 60), "not yet ruptured", distinct from the LUT's zero. Hypocentre: star marker at `hypocentre_world_km`. Isochrones: line list from `polylines`/`offsets`, labelled with `level_s` when `labels` is on.

### 15.6 Colour bar, compass, labels

Colour bar: the active LUT painted as 256 rects, ticks from the normaliser (log: each decade; asinh: 0, ±v0, ±vmax and decades between; linear: 5 ticks), title = the kind's label and unit, "(surface: own range)" when it applies. Compass: arrows for map north (world (−sin az, cos az)) and map east ((cos az, sin az)), plus a small grid-axes triad; labelled "map N/E". Slice labels at the slice's top-left corner: user name and position ("E–W section 2, grid north 18.0 km"). Time: "t = 5.30 s (frame 52/250)", amber when `shown_frame` ≠ `frame`.

### 15.7 Picking (CPU, f64, `svs_render::pick`)

The ray comes from `svs-core` camera maths (same matrices as the shader, f64). Candidates: each visible slice's rectangle (oblique: plane ∩ box), the surface rectangle, rupture triangles (Möller–Trumbore over all triangles: 15 400 here; a uniform grid above 2 × 10⁵), receivers and markers (5 px screen-space radius). Nearest positive t wins; within 1e-6 km, rupture > slice > surface. Returns `PickHit` (§13.2): target, hit position, snapped L0 node, value at the current time (filled asynchronously from the series), and for the rupture the cell, onset, slip so far and final slip.

## 16. Residency and level of detail (`svs-engine`)

### 16.1 Budgets

| budget | default | flag |
|---|---|---|
| RAM for decoded frames, planes, series | min(12 GB, 40% of RAM) = 12 GB here | `--ram-budget` |
| VRAM for our textures | 3 GB (a 6 GB card with ≈ 1.3 GB used by the desktop is the floor; wgpu cannot query free memory) | `--vram-budget` |
| decode threads | cores − 1 | `--threads` |

### 16.2 Levels

From `decode_cost` (values and chunks per frame, calibrated on the first frames decoded):
- **Play level Q:** the finest level whose 3-component decode + upload fits 0.7 × the playback period (70 ms at speed 1 and 0.1 s frames).
- **Pause level P:** the finest level whose 3-component f16 frame ≤ 1 GB of VRAM and decodes in ≤ 2 s; axis slices additionally get **L0 planes** when P > 0.
- **Preload level R:** the finest level whose all-frame 3-component f16 size ≤ 25% of the RAM budget; decoded in the background at low priority after the first frame is on screen.

| | test case (161²×71, 250 frames) | production (2000²×100, 1500 frames) |
|---|---|---|
| f16 3-comp frame, L0 / L1 / L2 / L3 / L4 | 11 MB / 1.4 MB / 0.18 MB / 24 kB / — | 2.4 GB / 300 MB / 37.5 MB / 4.9 MB / 0.66 MB |
| decode at 160 Mvalues/s (contended, measured) | L0 34 ms (measured) | L1 0.94 s, L2 117 ms, L3 15 ms |
| play level Q | **L0** | **L3** (L2 at speed ≤ 0.5) |
| pause level P | L0 (no planes needed) | L1 (300 MB) + L0 planes: E–W/N–S ≈ 70 ms, depth ≈ 1.2 s with 16³ chunks |
| preload level R | **L0, all 250 frames, 2.76 GB, ≈ 8.5 s** | L4 (1 GB); L3 would be 7.3 GB |
| VRAM in use | ≈ 50 MB | ≈ 0.7 GB (P volume 300 MB, Vs and peak at L1 200 MB, Q double buffer 10 MB, planes ≤ 100 MB, rupture) |

**Departure from the investigation:** it proposed keeping all 250 test-case frames resident in VRAM (2.76 GB). Here they are resident in **RAM** as decoded f16 and only the current frame (plus one ahead) is on the GPU: an 11 MB upload takes ≈ 3 ms, while 2.76 GB on a 6 GB card shared with KDE leaves no margin and does not scale. The user-visible result is the same: full-resolution scrubbing with no I/O after the preload.

### 16.3 Behaviour

- **Caches:** decoded frames LRU keyed (quantity, level, frame); L0 planes keyed (axis, index, frame); series keyed node (≤ 64 entries); static volumes. All `Arc`, evicted by the RAM budget; preloaded frames are evicted last.
- **Priorities** (one queue, re-planned on every snapshot; stale jobs are dropped when dequeued, "latest wins" as in the spike): (1) the current frame at the target level; (2) the current frame at the coarsest level not yet resident, so something correct-in-time can be shown; (3) pick series; (4) read-ahead of 8 frames in the play direction at Q; (5) L0 planes (paused); (6) preload.
- **Playing:** volume at Q, no planes, surface from `/surface` if it fits the budget. Playback advances only when the next frame is resident (§12.2).
- **Paused:** volume at P, then L0 planes for visible axis slices. While a slice is dragged, it samples the volume (instant); its plane is requested 150 ms after the drag stops.
- **What the user sees while data arrives:** never data from another time presented as current. The view draws the finest resident level **of the requested frame**; if no level of it is resident (cold seek before preload), the previous frame stays and the time label turns amber with "loading". Each slice shows a small badge ("L2 → L0") while below its target. The time bar has a buffer strip showing preloaded and cached frames. The status bar shows RAM/VRAM against budgets.
- **Uploads** happen on the residency thread through the shared queue; nothing blocks the GUI thread on `device.poll` (the spike's stall).

## 17. GUI (`svs-gui`)

### 17.1 Layout

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ top bar: store name │ quantity │ kind ▾ │ scale ▾ │ vmax [▬▬▬] decades │ ● agent │ RAM/VRAM │
├──────────────┬───────────────────────────────────────────────────────────────┤
│ Slices       │                                                               │
│  ☑ Depth 1   │                    3D view                                    │
│    2.00 km ▸ │      (time top-left, compass top-right,                       │
│    Wave ▾  ✕ │       colour bar bottom-right, slice labels)                  │
│  ☑ E–W 2 ... │                                                               │
│ + Depth +E–W │                                                               │
│ + N–S +Obl.  ├───────────────────────────────────────────────────────────────┤
│ Layers ☑ ... │ plot: E / N / U stacked (picks), or moment rate; time cursor  │
│ Display ...  │                                                               │
│ Picks ■ 1 ✕  ├───────────────────────────────────────────────────────────────┤
│              │ ◀◀ ◀ ▶/❚❚ ▶ ▶▶  ×1.0 ▾ ⟲  |====buffer=====|●------| t = 5.30 s (52/250) │
└──────────────┴───────────────────────────────────────────────────────────────┘
```

- **File menu:** Open view…, Save view… (Ctrl+Shift+S; `SavedView` JSON, §12.5), Save screenshot…; recent views.
- **Slice list:** per slice an eye toggle, kind icon, editable position in km with its meaning ("depth", "grid north", "grid east"; oblique: point, strike, dip), layer selector (Wave / Vs / Wave over Vs), level badge, remove. Buttons add a depth slice at the view target's depth, sections through the view target, an oblique slice through the hypocentre with the fault's strike and dip.
- **Layers:** checkboxes of `Layers`.
- **Display:** kind, scale, vmax (log slider and numeric field), decades, "surface uses own range", Vs range, reset to store defaults. Edits are live (uniform writes).
- **Plot panel:** with picks: three stacked subplots (E, N, U, m/s, shared time axis, optional SW4 components); each pick one colour (a fixed 8-colour qualitative palette, also used for its 3D marker), legend "1: depth 2.0 km, node (80, 80, 10)". Comparing picks = overlaying them on the same axes; per-pick visibility toggles; a "moment rate" strip can be pinned below. With nothing picked: the moment rate (default `sw4_mu_prefiltered`, others selectable), time axis from its own start (negative allowed). A vertical cursor shows the current time; clicking or dragging in a plot sets the time. Rupture picks add the cell's slip-so-far curve.
- **Time bar:** play/pause, step ±1, first/last, speed (×0.1–×8), loop, direction, a slider over frame times with the buffer strip and a tick at the rupture end; "data-limited" shown when playback slows.

### 17.2 Interaction

| input | action |
|---|---|
| left-drag on background | orbit (yaw, pitch about the target) |
| middle-drag, or Shift + left-drag | pan (target moves in the view plane) |
| wheel | zoom towards the cursor |
| hover over a slice | outline highlight |
| left-drag on a slice | move it along its normal (closest point of the pointer ray to the normal line through the grab point; the spike's ~40 lines); snaps to nodes for axis slices |
| Alt + left-drag on an oblique slice | rotate strike; Alt + Shift + drag: dip |
| Ctrl + click (or right-click → "Pick here") | add a pick |
| right-click on a slice | menu: pick here, layer, hide, remove, look along normal |
| double-click on a slice | select it in the list |

Keyboard: Space play/pause; ←/→ ±1 frame; Shift+←/→ ±10; Home/End; `[`/`]` speed; ↑/↓ selected slice ±1 node, PgUp/PgDn ±10; Delete removes the selected slice or pick; `1` map view (top, orthographic), `2` from the south, `3` from the east, `F` frame all, `R` reset camera; `K` next display kind; `V` cycle the selected slice's layer; `P` toggle the plot panel; Ctrl+S screenshot to a file; Esc clear selection.

All input becomes `Command`s; the GUI keeps only ephemeral UI state (hover, drag in progress, panel sizes, selection), never a second copy of `ViewState`.

### 17.3 HiDPI and Wayland

egui scales by the compositor's factor; the 3D target is sized in physical pixels. The window title shows the store; `--listen` and the token are printed on start and in Help → Agent access.

### 17.4 Docs (WP-DOC, written alongside the code)

`docs/user-guide.md`: (1) quick start: `prepare`, `verify`, `svs view`; (2) the window; (3) slices: kinds, positions and their meanings, oblique slices, dragging; (4) time and playback, levels of detail and what the badges mean; (5) display kinds and colour scales with the §7 formulas; Vs and "wave over Vs"; (6) picking and the plot panel, comparing picks, moment rate (why it starts before 0); (7) the rupture: slip colours, unruptured grey, hypocentre, isochrones; (8) agent access: token and discovery file, curl examples, `svs ctl`, MCP set-up for Claude Code, shared-session etiquette; (9) headless screenshots; (10) troubleshooting: NVIDIA under Nix (`nix/hostgl.sh`), lavapipe, Wayland vs X11 (`WINIT_UNIX_BACKEND=x11`), memory budgets; (11) keyboard reference. `docs/agent-api.md`: §13 expanded, with the JSON Schema from `svs api-schema`.

---

# Part III: testing, milestones, risks

## 18. Testing

### 18.1 Golden vectors from the Python reference (WP-G)

`uv run python -m sim_vis_3d.golden --out testdata/golden` writes, deterministically (seeded), and CI checks that the checked-in files equal a fresh run:

| file | contents | consumer |
|---|---|---|
| `geometry.json` | 3 grids (test case, analytic fixture, a production-like grid with odd extents) × levels 0–3: `NodeGrid.level`, `node_world_km` at 50 nodes, `plane_pose` for every axis at 3 indices, `pixel_to_node`/`node_to_pixel` at 20 pixels, `plane_index` at 200 positions including exact half-way points and out-of-range values, `user_position_km`/`index_from_user`, `to_enu`/`from_enu`, `crs_to_sw4` at 10 points | `svs-core` (exact integers; floats ≤ 1e-12 relative) |
| `colour.json` | for every kind × scale × signed: 500 values (including 0, ±vmax, ±v0, NaN, sub-floor, huge) → s (f32) → LUT index → RGB; `display_scalar` from 100 component triples at az = −0.234° and 30°; Vs and slip normalisers | `svs-core` (exact), shader probe tests (±1 index) |
| `luts.json` | the four LUTs | `svs-core`, store reader |
| `analytic_store/` (in `target/testdata`, not checked in) | `analytic.svs.h5` written by `prepare` from `tests/fake_sw4.py` (ni 40, nj 36, nk 20, nt 60, az 30°), plus `.npy` from `ViewStore`: 4 frames × levels of `volume`, plane images for every axis at 3 indices and levels, 5 series, surface, peaks, Vs planes, rupture products | `svs-store`, `svs-engine`, API tests |

`scripts/ci.sh` generates `target/testdata` first; Rust tests needing it fail (not skip) when `SVS_REQUIRE_TESTDATA=1`, as in CI.

### 18.2 Store reader

- Bit-identity: every chunk of `analytic.svs.h5` decoded by the raw path equals h5py's read (via the `.npy` files) and hdf5-metno's libhdf5 read, bit for bit; frames, planes, series and surface equal `ViewStore`'s.
- Chunk table vs `H5Dchunk_iter` on all chunks of the small store; on a random 1% of a large synthetic one.
- `svs check-store` passes on `analytic.svs.h5` and `case.svs.h5`; a corrupted copy (flipped byte in a chunk; missing attribute; wrong `format_version`) fails with a precise message.
- `SyntheticStore` equals `analytic.py`'s field at node positions to 1e-6 relative.

### 18.3 Reducer and session

Table-driven tests in `svs-session`: each command's effect, clamping notes, error cases, batch atomicity, `if_revision` conflicts, revision increments, id stability after removals, the 8-pick cap, `SetTime` snapping at half-way times, serde round trips of every type, and the JSON Schema snapshot (`svs api-schema` output checked in under `docs/`). A property test: random command sequences never panic and keep invariants (ids unique, frame < nt, positions in range).

### 18.4 API tests (headless server on `SyntheticStore` and `analytic.svs.h5`, lavapipe)

`crates/svs-server/tests/api.rs` starts `serve` in-process on port 0. Tests named `minimal_*` cover WP-R7a's routes (§19) and must pass in M1; the rest come with R7b: every route's happy path and every error code of §13.3; token, Host and Origin checks; `wait=ready` returns only after `Status.ready_revision ≥ R`; an SSE client sees `state` then `ready` for its own command and `origin: gui` for an injected GUI command; concurrent submits from two clients serialise; screenshot overrides leave `GET /state` unchanged; series and plane images equal the `.npy` goldens exactly; `GET /state` → `POST /state` is the identity on state, and a view saved on `analytic.svs.h5` loaded on a re-prepared copy with a different chunk layout reports no notes, while one loaded on a cropped store clamps with notes; moment-rate time axis starts below zero on the analytic rupture.

### 18.5 Golden screenshots and colour probes (lavapipe only)

- 8 scenes of `analytic.svs.h5` at 800×500 (default view; each display kind; Vs and wave-over-Vs; oblique; rupture with isochrones; map view with picks). Stored as PNG under `crates/svs-engine/tests/golden/`, regenerated with `SVS_BLESS=1` and reviewed by a human once per change. Tolerance: ≤ 0.1% of pixels differ, by ≤ 2/255 per channel (Mesa is pinned by `flake.lock`, so exact equality is expected; the margin absorbs LLVM codegen noise). Determinism check: the same screenshot twice is byte-identical (R5).
- **Colour probes:** orthographic map view of a depth slice with 1 texel = 8 px; at the pixel over each of 50 node centres (linear sampling at a texel centre returns the texel), the RGB equals `to_rgb(normaliser(display_scalar(f16(components))))` from the CPU port within ±1 LUT index, for every kind. This tests the §15.2 mapping and the §15.3 shader end to end.
- NVIDIA runs the same scenes as smoke tests (non-uniform image, probes within ±1 index), not goldens.

### 18.6 End-to-end on the real test case (WP-E2E; `tests/e2e/`, Python stdlib HTTP client, skipped without `sw4_case/output`)

Run against `svs serve /tmp/case.svs.h5` (lavapipe or NVIDIA), driven only through the agent API, asserting physical facts:

1. **Receiver equality.** `series?node=80,80,0` equals `GRIDC_disp` (relabelled velocity, rotated to ENU, sampled at t_n) within `zfp_accuracy` + 1e-6 m/s; same for `GRIDC4km_disp` at (80, 80, 20). From M3: `pick` at world (16.0, 16.0, 0.0) returns node (80, 80, 0).
2. **Wavefront.** For 16 surface nodes on rings of 6 and 12 km around the epicentre, the arrival time t_a (first frame with hmag > 10% of the node's peak, from `series`) satisfies min_c(onset_c + d_c/Vp_max) − 2/fc ≤ t_a ≤ max_c(onset_c + d_c/Vs_p1) + 2/fc, with Vp_max and Vs p1 from `/info`, onsets from `/rupture/slip`, and fc the prefilter corner (the zero-phase filter makes arrivals acausal by up to ~1/fc). The API-derived t_a must also equal `ViewStore`'s exactly. **PROVISIONAL R8:** bounds tuned once against the Python computation.
3. **Rupture on both hypocentre sections.** Add an E–W and a N–S section at the hypocentre's Y and X: each section's index equals `plane_index` of the hypocentre; screen picks at the hypocentre's projection in three camera views return a `rupture` hit within one cell of the hypocentre's cell; `pick` by world at the hypocentre reports both sections' planes within h/2.
4. **Slip ends at final slip.** `/rupture/slip?time_s=t_end` equals `final_slip_m` within 1e-6 m for every cell with a pulse (§6's exception listed and counted); slip so far is non-decreasing in time at 20 cells; Σ final slip·μ·A from the API equals `m0_sw4_nm` to 1e-6 relative.
5. **Moment rate.** Its time axis starts at −8.94 s, step 5 ms, 5024 samples; ∫rate dt equals `m0_sw4_nm` within 1e-6 relative.
6. **Display path.** A map-view screenshot of a depth slice at k = 0 at t = 5.3 s: the pixel at the projection of node (80, 80, 0) matches the Python colour of that node within ±1 LUT index.
7. **Shared session.** Two clients: a change by one appears in the other's `/state` and event stream with the right origin.

### 18.7 The window: automated smoke test, then what only the user can check

**Automated (WP-R6, `scripts/gui-smoke.sh`, run in CI and before G1):** an agent opens the real eframe window on a virtual X display and drives it with real input events. Earlier agent work on this machine has already had a wgpu application rendering under Xvfb.

```
NL scripts/gui-smoke.sh analytic|case     # Xvfb :99 1600x1000x24, lavapipe, WINIT_UNIX_BACKEND=x11
```

The script starts `Xvfb`, runs `svs view STORE --listen 127.0.0.1:0 --window 1600x1000+0+0`, waits for `/health`, and uses `GET /project` (§13.2) to turn world points into window pixels. It then drives the window with `xdotool` and reads each result back through `GET /state`: a background left-drag changes `camera.yaw_deg`; a left-drag on the depth slice's projected centre changes its `k` by the expected node count (±1); a Ctrl+click on a node's projection adds a pick at that node; Space toggles `playing`; `svs ctl screenshot` still succeeds with the window unmapped (`xdotool windowunmap`).

**Only the user's KDE Wayland + NVIDIA session can show:** **G1** (§19), the Wayland backend and NVIDIA presentation; **H1** `svs view` opens natively on Wayland on the NVIDIA adapter (Help → About), sharp at the compositor's scale factor, no tearing, correct resizing; **H2** orbit/pan/zoom and slice drags feel direct; **H3** 10 Hz playback at L0 is smooth and scrubbing after preload instant; **H4** colour-range editing feels immediate and three overlaid picks are readable; **H5** an agent's changes appear live with a toast; **H6** the hypocentre sections meet the star and the compass agrees with the fault strike (59°); **H7** isochrones show on the fault without z-fighting.

Everything else that used to be an H-check is covered by the smoke test, the API tests or the E2E tests.

## 19. Gates, milestones and work packages

### Gate G1: a real window on the user's session (≈ 10 min; can run now; blocks only M2)

In a terminal of the KDE Wayland session:

```
cd /home/jake/src/sim_vis_3d/.scratch/rust-research
nix develop --command ./target/release/viewer --h5 ../rerun-research/h5tmp/wf300.h5 --store stores/store_Zfp_8_0__32_bin
```

Note: (1) whether a native Wayland window opens (if not, retry with `WINIT_UNIX_BACKEND=x11` and record both errors); (2) that the log names the NVIDIA adapter on Vulkan; (3) sharpness at your scale factor; (4) how orbit, plane drag and 10 steps/s playback feel.

Failure of 1 or 2 triggers R1/R2's fallbacks. It never blocks M1, which is headless.

### Frozen interfaces and rules

Frozen before parallel work starts: §4.2 logical store and `schema/svs-format.json` (WP-S), §10.4 traits, §12 types, §13 routes and shapes. All of them exist as **compiling Rust** after WP-R0 (below), not only as prose. A change is a DESIGN.md edit by the owning WP plus the code change in the skeleton. Every Python acceptance also passes `uv run ruff check && uv run ty check`. Every Rust acceptance also passes `cargo fmt --check && cargo clippy --workspace -- -D warnings`. Shorthand: `ND` = `nix develop --command`, `NL` = `nix develop '.#lavapipe' --command`.

**Build and machine rules for implementers.** The machine has 8 cores and 30 GB of RAM, and its swap is currently exhausted.
- All agents share one `CARGO_TARGET_DIR` (`target/`). Concurrent cargo invocations therefore serialise on cargo's build lock; that is expected, so do not work around it with private target dirs (each costs ≈ 4 GB and a 12-minute cold build).
- `.cargo/config.toml` sets `[build] jobs = 3`, and `scripts/ci.sh` exports `RUST_TEST_THREADS=2`. A single agent working alone may override with `CARGO_BUILD_JOBS=8`.
- Benchmarks, `prepare` on the real case, and tests reading `sw4_case` or `/tmp/case.svs.h5` run under `scripts/heavy` (`flock /tmp/sim-vis-3d-heavy.lock`). So at most one such job runs at a time, and never during another agent's benchmark.
- Every HDF5 reader of the real case bounds its chunk cache: Python `rdcc_nbytes ≤ 64 MiB`, `rdcc_w0 = 0.75`, **never `rdcc_w0 = 1`** (under HDF5 2.0 it prevented eviction and held 3.4 GiB per component in the Python reader). The Rust raw path reads data through `mmap` and uses libhdf5 for metadata only, so it opens datasets with a zero-size chunk cache (`H5Pset_chunk_cache(dapl, 0, 0, 0.75)`); its libhdf5 comparison path uses ≤ 64 MiB. Whether hdf5-metno with HDF5 1.14.6 shows the same `w0 = 1` behaviour is unchecked (**PROVISIONAL R9**).

### Work packages

| WP | owns | starts | acceptance |
|---|---|---|---|
| WP-S schema | `store/schema.py`, additive constants in `store/format.py`, `schema/svs-format.json`, `tests/test_schema.py` | now | `uv run pytest tests/test_schema.py && uv run sim-vis-3d schema --check schema/svs-format.json` |
| WP-G golden | `golden.py`, `testdata/golden/`, `tests/test_golden.py` | now (analytic store part after WP4a) | `uv run python -m sim_vis_3d.golden --out testdata/golden && git diff --exit-code testdata/golden && uv run pytest tests/test_golden.py` |
| WP3 SW4 readers | `sw4/*`, `store/ssi_store.py` | **done** (472 Python tests, 99.77% coverage) | `uv run pytest tests/test_sw4_case.py tests/test_ssi.py tests/test_volimage.py tests/test_filter.py tests/test_ssi_store.py` |
| WP4a prepare + ViewStore, provisional layout | `store/prepare.py`, `store/viewstore.py`, `store/layout.py`, `tests/test_prepare.py`, `tests/test_viewstore.py`, `tests/test_case_alignment.py` | now | stage 1 (wavefield, stats, display, LUTs, material): `uv run pytest tests/test_prepare.py tests/test_viewstore.py -m "not rupture"`; stage 2: `scripts/heavy uv run sim-vis-3d prepare sw4_case/sw4_case.in sw4_case/output/vol_zfp_acc1e-4.ssi /tmp/case.svs.h5 --rupture sw4_case/inputs/rupture/rupture.h5 --receivers 'sw4_case/output/GRID*' && scripts/heavy uv run pytest tests/test_case_alignment.py` |
| WP9 CLI, info, verify | `cli.py`, `store/verify.py`, `tests/test_cli.py`, `tests/test_verify.py` | now | `uv run pytest tests/test_cli.py tests/test_verify.py && scripts/heavy uv run sim-vis-3d verify /tmp/case.svs.h5 --input sw4_case/sw4_case.in --ssi sw4_case/output/vol_ref.ssi --rupture sw4_case/inputs/rupture/rupture.h5` exits 0 |
| WP-R0 workspace, flake, **compiled interfaces** | `flake.nix`, `flake.lock`, `nix/`, root `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml`, `scripts/`, and the first version of every crate's `lib.rs` | now, first (≈ 1.5 days) | The skeletons transcribe §10.4's traits and §12–§13's types (`ViewState` and sub-structs with `Default`, `Command`, `CommandBatch`, `Origin`, `Snapshot`, `Status`, `SavedView`, `PickHit`, every request/response struct of §13.2, `ApiError`) with serde/schemars derives and `todo!()` bodies where logic belongs to later WPs. Then each WP edits only its own crate. Acceptance: `ND cargo build --workspace && ND cargo doc --workspace --no-deps && ND cargo test -p svs-session default_state_round_trips` (constructs `ViewState::default()` and round-trips it through serde_json); `ND vulkaninfo --summary` lists the RTX 2060, `NL vulkaninfo --summary` lists llvmpipe; `ND scripts/check-wasm-safe.sh` |
| WP-R1 core | `crates/svs-schema`, `crates/svs-core`, then `SyntheticStore` in `crates/svs-store/src/synthetic.rs` | after R0 | `ND cargo test -p svs-schema -p svs-core` (golden vectors exact); `ND cargo test -p svs-store synthetic` |
| WP-R2 store reader (provisional codec) | `crates/svs-store` except `synthetic.rs` | after R0; reuses the spike's `store.rs` | `ND cargo test -p svs-store` (bit-identity on `analytic.svs.h5`); `scripts/heavy svs check-store /tmp/case.svs.h5 --deep` |
| WP-R3 session | `crates/svs-session` | after R0 | `ND cargo test -p svs-session` |
| WP-R4 render | `crates/svs-render` (WGSL in `src/shaders/`) | after R0 | `NL cargo test -p svs-render` (offscreen draws, picking maths, mapping vs golden) |
| WP-R5 engine | `crates/svs-engine` | after R0 | `NL cargo test -p svs-engine` (residency planner with a fake store and clock; ready semantics; golden screenshots and colour probes) |
| WP-R7a server, minimal slice | `crates/svs-server`: token + loopback bind + discovery file, `health`, `info`, `state` (GET/POST), `commands` with `wait=ready`, `wait`, `screenshot`, `series`, `project` | after R0 | `NL cargo test -p svs-server minimal` |
| WP-R8a `serve` + `ctl` | `crates/svs/src/{main,serve,ctl}.rs` | after R0 | `NL cargo test -p svs`; with `svs serve /tmp/case.svs.h5` running: `ND svs ctl state && ND svs ctl time 5.3 && ND svs ctl screenshot /tmp/s.png && ND svs ctl series --node 80,80,0` |
| WP-R6 GUI | `crates/svs-gui`, `crates/svs/src/view.rs`, `scripts/gui-smoke.sh` | after R0; G1 any time | `NL scripts/gui-smoke.sh case`; H1–H4 |
| WP-R7b server, rest | `crates/svs-server`: SSE `events`, `pick`, slice images, `moment-rate`, rupture and receiver routes, Host/Origin checks | after R7a | `NL cargo test -p svs-server` (all of §18.4) |
| WP-R8b MCP + full `ctl` | `crates/svs/src/mcp.rs`, remaining `ctl` verbs | after R7b | `NL cargo test -p svs mcp`; a Claude Code session lists the tools and receives a screenshot (R6) |
| WP-E2E | `tests/e2e/` | after M1 | `scripts/heavy uv run pytest tests/e2e -m e2e` with `SVS_URL` set |
| WP-DOC | `docs/` | with M1; finished in M5 | `ND svs api-schema \| diff - docs/api-schema.json` |
| WP4b final layout | `store/layout.py`, `format.py` layout constants, `FORMAT_VERSION = 2`, schema JSON | after `RESULTS.md` | WP4a's acceptance + `verify` + A1–A4 measured on the case |
| WP-R2b final codec path | `crates/svs-store/src/codec/*`, chunk tables | after `RESULTS.md` | WP-R2's acceptance on a v2 store; `svs check-store` opens a synthetic 7 × 10⁷-chunk store in < 2 s |

### Milestones

- **M1, headless agent access on the real test case** (target ≈ 1.5 weeks): WP-S, R0–R5, R7a, R8a and the WP4a stage-1 store of `sw4_case`; three axis slices, all display kinds, colour bar and compass overlays, preload, node series, saved views over the API. Acceptance: `svs serve /tmp/case.svs.h5` runs and `svs ctl screenshot` returns the case; §18.4's `minimal_*` tests green; E2E 1 and 6 pass. **Nothing in M1 depends on the window, eframe or G1.** From here the user reviews the viewer through an agent.
- **M2, the window** (≈ 1 week; may run in parallel with M1 from the start): WP-R6. Acceptance: `scripts/gui-smoke.sh case` green under Xvfb, then G1 and H1–H4 by the user.
- **M3, complete viewer and API** (≈ 2 weeks): R7b and R8b (SSE, pick, images, rupture routes, MCP); the rupture mesh, hypocentre, isochrones, Vs layers, oblique slices, surface, receivers, multiple picks and plot modes, L0 planes on pause, budgets, the GUI's File menu, WP4a stage 2, E2E 2–5 and 7, goldens, H5–H7.
- **M4, final store** (after the ablation): WP4b, WP-R2b, `format_version` 2, `verify` on the case, and a synthetic production-size layout benchmark (A1–A4).
- **M5, polish:** topography heightfield, the user guide, a thin HTML page for phone and browser (screenshots plus a few commands over the same API, behind the same token), and packaging (`nix run`).

**Can start now** (before the ablation): WP-S, WP-G vectors, WP4a with the provisional layout, and WP9. On the Rust side, WP-R0 starts first. Once its compiled skeletons land, R1–R5, R7a, R8a and R6 run in parallel, each behind `SceneStore`, using `SyntheticStore` and the provisional version-1 HDF5 path. G1 can be done by the user at any time. **Must wait for `RESULTS.md`:** WP4b (`prepare`'s final writer layout) and WP-R2b (the Rust reader's final codec path).

### Results

| item | result | date |
|---|---|---|
| V1 on `vol_zfp_acc1e-4.ssi` | velocity (§5.1) | 2026-12-05 |
| T3 | passes, +1.8% (open item O1) | 2026-12-05 |
| G1, H1–H7, R1–R9 | pending | |

## 20. PROVISIONAL items

| id | statement | check |
|---|---|---|
| L | physical store layout (§4.3, §4.5 sizes) | `benchmarks/compression/RESULTS.md`, then WP4b |
| P8 | SRF depth datum under topography | SW4 source placement; a topographic synthetic |
| P11 | the real `.ssi` matches README A.1 and hdf5plugin decodes SW4's ZFP | T1 (WP3/WP4a) |
| P12 | multi-patch volimage selection | synthetic two-patch test (WP3) |
| O1 | M0 with SW4 μ is +1.8% from SW4's log | attenuation-adjusted moduli; not blocking |
| R1 | eframe 0.38 accepts an existing wgpu device (shared with the engine) | WP-R6 first day; fallback in §10.2 |
| R2 | host NVIDIA libs work in a Nix-glibc process; generated hostgl | G1 and WP-R0; fallback nixGL |
| R3 | egui shows an `Rgba8Unorm` native texture unchanged | WP-R6 colour probe in the GUI path |
| R4 | f16 textures lose nothing visible | `verify` reports the f16 round-trip error against the colour step |
| R5 | lavapipe renders are byte-deterministic | WP-R5 runs each golden twice |
| R6 | rmcp image content displays in Claude Code | M3 (WP-R8b) |
| R7 | production numbers (decode rates, plane times, chunk-table open) | M4 synthetic benchmark; all current numbers are extrapolated from 300³ and the test case under load 9–20 |
| R8 | wavefront-test bounds | E2E 2 tuned against `ViewStore` |
| R9 | hdf5-metno + HDF5 1.14.6 with `rdcc_w0 = 1` also stops eviction (as HDF5 2.0 did in Python) | WP-R2: read one case component through libhdf5 with w0 = 1 and watch RSS; the rule (never 1) applies regardless |

## 21. Risks (most severe first)

1. **The windowed path on KDE Wayland + NVIDIA under Nix has never run.** It could fail on the ICD/EGL arrangement, winit's Wayland backend or HiDPI. Mitigation: M1 is headless and independent of it; the Xvfb smoke test exercises eframe/winit/egui input automatically; G1 narrows the remaining risk to Wayland, NVIDIA presentation and HiDPI; X11 fallback.
2. **The ablation changes the reader's codec path or overturns axis order.** Mitigation: everything sits behind `SceneStore`; the schema and format-version rule make the change explicit; only WP4b/WP-R2b wait.
3. **Production scale.** TB-scale stores, chunk-table size, 1–2 s depth planes, `prepare` taking hours. Mitigation: presets, A1–A4 as ablation targets, chunk tables, pause/play levels, Slurm `prepare`.
4. **Shared-device threading** (residency and screenshot threads using eframe's device; R1). Mitigation: fallback of taking eframe's device after start-up; worst case, a second device for screenshots with duplicated current-frame textures (≈ 50 MB here).
5. **egui/wgpu churn.** Mitigation: exact pins, deliberate upgrades, goldens.
6. **Rupture/wavefield misalignment** (frame indexing, datum, CRS chain). Mitigation: T1–T3, E2E 1 and 3, H6.
7. **Agent and human fighting over the camera or slices.** Mitigation: screenshot camera overrides, `if_revision`, origin-labelled events and toasts.
8. **Golden screenshots are brittle across Mesa updates.** Mitigation: Mesa pinned by `flake.lock`, tolerance, colour probes that test semantics rather than pixels.
9. **Topography path synthetic-tested only.** `prepare` warns; M5.

## 22. Open questions for the user

1. **Token on loopback.** The design requires a bearer token even on 127.0.0.1 (clients read it automatically; raw `curl` needs a header). Accept, or prefer no token on loopback?
2. **Default display.** Horizontal speed on a 2-decade log scale (`hmag`) or signed vertical velocity (`up`)? And store displacement as well (≈ 2× size)?
3. **Production preset and location.** `full` (≈ 0.5–0.75 TB at 2000² × 100 × 1500), `coarse` (≈ 60–110 GB) or `box`, given the store must sit on the workstation's disk?
4. **Moment-rate default curve.** SW4-μ prefiltered (default) or the generator's μ?
5. **Phone/browser page.** Worth M5's ≈ 2 days, or drop it?

# Part IV: revision 4 decisions (normative; these override Parts I–III where they conflict)

Decided 2026-12-05 by the reviewer from the compression ablation (`benchmarks/compression/RESULTS.md`), the Rust SZ3 spike (`.scratch/sz3-spike/`), the RCH case (`sw4_case/rch/README.md`) and the implementers' reports. Detailed wording changes for individual sections are listed in `.scratch/design-amendments.md` and are to be folded into Parts I–III by WP-DOC.

## 23. Final store layout (format version 2)

The tool is display-only. The store keeps what is needed to draw pictures, in the cheapest form that still looks right.

1. **Fields.** The wavefield is stored as two derived scalars, not three components: `hmag = sqrt(vx² + vy²)` and `up = −vz` (sign flipped from SW4 so positive is up, matching §3). East and north components are not stored. Display kinds are therefore `hmag` and `up` (plus the peak maps). Displacement is not stored.
2. **Quantisation.** 8-bit companded codes, `u1` on disk, D = 4 decades, b = 8, exactly the formulas of RESULTS.md §0.1 (log for `hmag`, signed asinh with zero at code 128 for `up`). `vref` is the p99.9 over nodes of the per-node peak, `vclip` = 1.05 × the run maximum, both from one streaming pre-pass and stored as dataset attributes. `format.py` holds the formulas as the single definition; the golden vectors gain a companding section so the Rust inverse is tested against Python.
3. **Codec.** zstd level 3 on the u8 codes, after a writer-side difference predictor along k (wrapping u8 difference; the reader undoes it with a wrapping cumulative sum along k). One HDF5 filter per dataset. **SZ3 is rejected**: about 3× smaller, but the Rust decode needs a GPL-3.0 crate pinned to SZ3 3.1.8, is about 4× slower (49 ms against 12 ms per RCH frame on 8 threads) and does not build for the web target.
4. **Resolution.** Full in space and time by default. One playback level per volume field: block mean of the physical field with factors (4, 4, 2), then the same companding and codec. No other pyramid levels. Level-origin offsets generalise to ((f − 1)·h/2 per axis for factor f).
5. **Datasets.** `/surface/{hmag,up}` (nt, ni, nj); `/vol0/{hmag,up}` (nt, ni, nj, nk); `/vol1/{hmag,up}` (the playback level); `/peak/{hmag,up}` (per-node peaks, level 0 surface and volume); material, rupture, receivers, LUTs and statistics as in Part I. Chunk tables at `/index/<dataset path>`: uncompressed `<u8` (nt, chunks per frame, 2) holding byte offset and size.
6. **Chunks.** Volume `(1, 128, 128, nk)` for nk ≤ 128, else `(1, 128, 128, 64)`; surface `(1, 512, 512)`; edges clipped to the dataset extent (no multiple-of-4 rule: there is no ZFP in the store).
7. **Presets.** `default` as above. `small`: time stride 2 (0.2 s) and the part of the volume below a slab depth stored only in the playback level; for runs where storage matters more than near-source detail. No SZ3 preset.
8. **Curvilinear input.** A `.ssi` with a `z coordinates` dataset is accepted. The MVP stores and displays the volume in index space with the nominal spacing from the `.ssi` header, and stores the free-surface elevation `−z[..., 0]` as `/grid/surface_elevation_m` (f4) and the per-layer mean depth as `/grid/layer_depth_m` for a later topography milestone. Grid spacing always comes from the `.ssi` header, never from the input file's base `h`.
9. **Converter.** Reads SW4's ZFP chunks block by block with bounded memory; one pre-pass for peaks, one main pass. The `Layout` abstraction of WP4a is cut down to the two presets above.
10. **Limits to state in the user documentation.** SW4's `ssioutput` writes only the top grid, so with the production refinement stack the volume reaches 3 km; `bufferInterval` must be set explicitly when compressing; the SW4 time step may not divide 0.1 s.

## 24. Consequences for the Rust viewer

1. Store trait and synthetic store: fields are `hmag` and `up`; textures are `R8Unorm` codes with a per-dataset companding descriptor. `TexBuf` moves to `svs-core`.
2. Shader: code → physical value by the inverse companding (uniforms), then the existing normaliser and LUT. Code 0 of `hmag` is "below floor" and draws as the floor colour.
3. Session: display kinds reduce to `hmag` and `up`; `set_direction` exists; pitch may reach 90°.
4. Reader: mmap the file, read one chunk-table row per frame, decode chunks in parallel with rayon (zstd + cumulative sum), no libhdf5 filter pipeline on the hot path.
5. Series at a pick are read from the store at code precision (display only).

## 25. MVP definition and order

MVP = convert a run, open it in a window, drag slices, scrub time, toggle Vs and the rupture, pick a point for a series or see the moment rate, and drive the same through the HTTP API. Topography display, MCP, saved-view polish, documentation and the phone page come after.

Order: WP4b (converter and CLI on format 2, fixture stores) → WP-R2 (Rust reader) in parallel with WP-R9 (adapt core/session/render/synthetic to §24) → WP-R5 (engine) → WP-R7a/R8a (minimal API, `svs serve`/`svs ctl`; headless screenshot of the real cases end to end) → WP-R6 (window; gate G1 on the user's KDE Wayland + NVIDIA session).

## 26. Revision 5 (user decision, 2026-12-05): magnitude only, no time series

This overrides §23–§25 where they conflict.

1. **One stored field.** The wavefield is the single scalar `mag = sqrt(vx² + vy² + vz²)` (full vector magnitude, m/s), log-companded to 8 bits exactly as §23.2 describes for `hmag` (code 0 = below floor). There is no `up`, no `hmag`, no signed field and no asinh companding anywhere. Datasets: `/surface/mag`, `/vol0/mag`, `/vol1/mag`, `/peak/mag`.
2. **No time series.** The store holds no receiver data; `prepare` does not read receiver files. The viewer has no series plot, no series endpoint and no pick series. A pick is only a marker with a position label. The plot panel always shows the rupture's moment rate (with the time cursor).
3. **Display.** One wavefield display kind, `mag`, on the log scale with the magnitude LUT; the diverging LUT and signed normalisers are removed from the viewer (the Python colour module may keep them unused). Peak map: `peak_mag`.
4. Everything else in §23–§25 stands (zstd-3 after a k-difference, full resolution, one (4,4,2) playback level, chunk tables, presets, curvilinear input in index space, MVP order).

## 27. Revision 6 (user direction, 2026-12-05): levels of detail, culling, decode-ahead

The viewer draws slices, not the whole volume, so a frame must never cost more than the chunks its visible planes touch at the resolution the screen can show. This overrides §23.4, §23.6 and §24.4–5 where they conflict.

1. **Pyramid.** `/vol{L}/mag` for L = 0..Lmax with per-axis factor 2 between levels (an axis stops halving once it would drop below 16 nodes; each level records its cumulative per-axis factors as an attribute), block mean of the physical field then companding. Lmax is the first level whose whole volume is ≤ 2 M values. The surface gets the same pyramid, `/surface{L}/mag`. Cost ≈ +15 % of level 0.
2. **Chunks are cubes, for culling.** Volume chunks `(1, 64, 64, 32)` clipped to the extent (so an axis-aligned plane touches about N^(2/3) of a frame's chunks instead of all of them, which the earlier full-depth chunks forced for every depth slice); surface chunks `(1, 256, 256)`. Chunk tables as before.
3. **Load-time culling.** For each visible plane (axis or oblique) the engine computes the set of chunks it intersects at the chosen level and decodes only those; planes are uploaded as plane textures assembled from those chunks. Nothing else of level 0 is ever read. The coarsest level is always resident as a whole volume per frame, so any new or moving plane has something to show at once.
4. **Level selection.** Per plane, the coarsest level with at least one texel per screen pixel at the plane's nearest visible point (never finer than the screen can show); one level coarser while playing or dragging if the decode budget is exceeded; refine to the selected level when idle.
5. **Decode off the main thread, ahead of time.** A worker pool (rayon) decodes chunks; the render thread never decodes or blocks on I/O. While playing, workers decode the next frames in the play direction for the current planes and levels into a bounded ring (memory-capped, default 1 GiB); scrubbing cancels stale requests. A frame is presented when its planes are resident (`ready_revision`), otherwise the previous frame stays up.
6. **Render-time culling.** Only plane quads, the rupture and overlays are drawn; planes fully outside the frustum or hidden layers are neither decoded nor drawn.
7. **Budget to verify on the real cases (WP-R5 acceptance):** three orthogonal planes at 1080p play at ≥ 10 frames/s on the RCH case and on a synthetic 2000 × 2000 × 100 store, with the per-frame decode cost reported as values decoded and milliseconds, on 8 threads.

8. **Block view (default presentation).** The volume is shown as a solid block: its outer faces are planes at the first/last index of each axis (the top face is the surface dataset). Only faces whose outward normal points towards the camera are decoded and drawn — at most three of six — and each at the level the screen needs (§27.4). A "cut" moves a face inwards (clip the block at an index along an axis), which exposes the interior on that face and shortens the adjacent faces; interior slices remain available as free planes. Back faces and anything behind an opaque face are never requested from the store. The session's initial state is the uncut block; the engine derives the visible-face set from the camera each frame and feeds it to the same chunk-culling and decode-ahead path as any other plane.

## 28. Revision 7 (user direction, 2026-12-05): full domain, all grids

The viewer shows the whole computational domain. SW4's mesh refinement makes the deeper grids cheap (in the 1 Hz production run the three grids below the top one hold about half the points of the top grid, and their pyramids are smaller still), so every grid is exported and stored. This replaces the "top grid only" limit of §23.10.

1. **Store.** Wavefield, peak and material datasets live under `/grids/{g}/…` (`/grids/{g}/vol{L}/mag`, `/grids/{g}/peak/mag`, `/grids/{g}/vs`, …), g = 0 for the top grid, increasing downwards. Each `/grids/{g}` group carries its spacing, node counts, depth range (z of its first and last layer, m, positive down from the reference level), origin and whether it is curvilinear. The surface datasets belong to grid 0. Each grid has its own 2× pyramid and chunk tables. A single-grid store is the case with one group.
2. **Viewer.** The scene is a stack of grids sharing the horizontal extent. Positions are in km; a depth plane lies in the grid whose depth range contains it; a vertical face or section is drawn as one quad per grid, each sampling its own grid at its own level of detail, meeting at the grid interfaces. Curvilinear grids are drawn in their nominal depth range until the topography milestone. Level selection, chunk culling, decode-ahead and the block view (§27) apply per grid.
3. **SW4 side.** `ssioutput` writes only the top grid, so all-grid output needs either a change to SW4's `ESSI3D` (write every grid, ZFP-compressed, ideally the magnitude directly) or the existing all-grid `volimage` output (mode `mag`, uncompressed, one file per dump). Which route is used is decided by the SW4 investigation (WP-SW4-ALLGRID); `prepare` must accept whichever is chosen and still accept a plain top-grid `.ssi`.
4. **Order.** WP4b writes the `/grids/{g}` structure now with the one grid a `.ssi` provides. Multi-grid in the Rust scene model, session and renderer is a separate package (WP-R10) after WP-R9, before the engine.

**§28 is deferred (user decision, 2026-12-05).** Stock SW4 cannot write all grids affordably: `volimage` does cover every grid but only as uncompressed `ux`/`uy`/`uz` files, one per component per dump (`parseInputFile.C:3927–3929`; no magnitude mode, no compression) — about 17 GB per dump for the 1 Hz production stack — and `ssioutput` is top-grid only. All-grid output would need a change to SW4 itself. Until such a change exists the top-grid restriction of §23.10 stands: the store is single-grid, with no `/grids/{g}` prefix, and the viewer shows the top grid only.

## 29. Revision 8 (user decision, 2026-12-05): finest stored spacing 200 m

`prepare` takes `--finest-spacing-m` (default 200). If the input grid is finer, the store's level 0 is the block mean of the physical field by the smallest power-of-two factor per axis that reaches at least that spacing (the same halving rule as the pyramid, §27.1); the store records the factor and the source spacing. `--finest-spacing-m 0` keeps the input resolution. Peaks, material and the surface follow the same decimation. The codec is recorded per dataset (attribute `codec`), so a later codec can be added without a format break.

## 30. Revision 9 (user decision, 2026-12-05): time resolution and presets

Measured on the RCH case (`.scratch/stride05/`): at 0.5 s frames nothing shows coherent wave motion; plain subsampling strobes, while a per-node window maximum gives a flicker-free envelope that still shows where energy is trapped and how it decays.

1. **Default preset:** every source frame (about 0.1 s). This is what source propagation, topographic path effects and wave guides need.
2. **`small` preset:** one stored frame per 0.5 s holding the per-node **maximum of `mag` over the window** (never plain subsampling), at about one fifth of the default size. It replaces the earlier "stride 2 plus slab" definition (§23.7, §27). The store records `time_stride` and `time_aggregate = "max"`; the viewer labels such a store as an envelope.
3. **Noise-aware floor (to implement and measure):** the companding floor is the larger of `vref·10⁻⁴` and the input's compression tolerance (the `.ssi` ZFP accuracy), so the store does not spend bytes on SW4's own compression noise; the effective number of decades is recorded.
4. `prepare` takes `--material-dir` when the material files are not where the SW4 input file says (as for runs copied from a cluster).

## 31. Revision 10 (WP-S1, 2026-12-05): volume from level 1, Vs as codes

On the RCH store `/vol0` was 77% of the bytes, yet the viewer mostly draws side faces and sections at level 1 or coarser and the free surface (the top face) is where full resolution shows. So the default store keeps the surface at the finest stored spacing and the interior one level coarser.

1. **`prepare --volume-finest-level N` (default 1).** `/vol{L}/mag` is written for N ≤ L < levels only; the surface pyramid `/surface{L}/mag` and `/peak/surface_mag` still start at level 0; the pyramid still ends at the usual coarsest level. `/peak/mag` is stored at level N (the block mean of the level-0 peaks, with level N's `factors`). The root attribute `volume_finest_level` records N; a store without it is N = 0. When the grid has no level N (a single-level store such as the local case), N falls back to the finest existing level, with a warning in the report. `--volume-finest-level 0` writes the previous layout exactly (volume from level 0, float material). `format_version` stays 2: readers that know §31 read both layouts.
2. **Vs as codes.** `/material/vol{L}/vs_code` (u8, zstd, chunked like the volume, N ≤ L < levels) holds the log10-mean Vs pyramid as codes `q = rint(255 (log10 Vs − log10 min) / (log10 max − log10 min))` between the scene's minimum and maximum Vs; `/material/surface_vs_code` holds level-0 Vs on the free surface at full resolution. Both carry `min`, `max` (the code range), `p1`, `p99` and `vp_max`. The float `/material/{vs,vp,rho}` and `/material/vol{L}/vs` are no longer written: Vp was read only for its maximum (kept as `vp_max`) and rho by nothing; the SW4-rigidity moment is computed during `prepare` from the material volimages and is unchanged.
3. **Viewer.** The reader builds the level list from the surface pyramid (fk below N follows the halving rule: fk_L = min(2^L, fk_N)); `read_frame`, `read_plane` and statics below N are `Absent`. The engine clamps every volume plane (faces, cut faces, axis slices) to N; the top face's surface source keeps level 0. Faces stay clipped to the level-0 node box, so a 400 m side face meets the 200 m top face on the same edge, and picks, cuts and API plane indices remain level-0 indices (`plane_image` samples level N for a finer request). Vs codes are decoded to the f16 Vs the renderer already takes, so the Vs colour range is unchanged. `/info` reports `volume_finest_level`, `volume_spacing_m` and `surface_spacing_m`; the GUI status shows "volume 400 m, surface 200 m".
4. **Measured (RCH, 3 workers).** Default store 2525 → 456 MB (`/vol0` 1932 MB gone, `/material` 131 → 0.5 MB, `/index` 3.0 → 0.5 MB, `/peak` 2.9 → 0.6 MB; `/vol1` 367 MB and `/surface0`+`/surface1` 86 MB unchanged), `prepare` 428 → 294 s; `small` 618 → 92 MB; local (single level, volume stays at level 0) 159 → 143 MB from the Vs codes alone. The SW4-rigidity moment is identical. At the default camera the two stores render nearly the same; the difference shows only in side-face close-ups, where the 400 m face is visibly smoother than the 200 m one.

## 32. Revision 11 (WP-MG1, 2026-12-05): all grids, and a level-0 slab

§28 is ON: ucgmsim/sw4 PR 49 adds `ssioutput grids=all|top mode=vel|mag` (top grid at the root as before; every other grid g in group `grid<g>`, g = SW4 index, 0 = coarsest; per-grid `grid spacing`, `index start`, `index count`, `origin`, `curvilinear`, `z first`/`z last`; interface layers written in both grids; windows snapped per grid). `SsiFile.grids` lists them top first; a plain file is the one-grid case; `read_magnitude` returns |u| for either mode. The stored field everywhere is the full vector magnitude `sqrt(vx² + vy² + vz²)` — no component, horizontal or vertical field exists in any store.

1. **Store (format 3).** A file with more than one grid becomes a multi-grid store: root `format_version` 3, `grid_count`, `interface_layer = "upper"`. Grid n = 0 (top) … grid_count − 1 (downwards) lives in `/grids/{n}` with `vol{L}/mag` (u8 coded, as `/vol{L}/mag`), `peak/mag` (at its N), `material/vol{L}/vs_code`, for curvilinear grids `grid/layer_depth_m` and `grid/layer_weight`, and for a curvilinear grid below the top `grid/surface_elevation_m` (its own e). Chunk tables at `/index/grids/{n}/…`. Group attributes: `sw4_grid_index`, `h_m` (stored level-0 spacing), `source_h_m`, `source_factors`, `shape`, `origin_m` (SW4 x, y, nominal z of node [0,0,0]; node (i,j,k) at origin + (i,j,k)·h_m), `curvilinear`, `levels`, `volume_finest_level`, `layout`, `source_index_start` (global 1-based, after the dropped layer), `source_k_dropped`, `depth_top_m`, `depth_bottom_m`, `input_tolerance_m_s`, `mag_{p50,p99,p99.9,max}`; Cartesian: `z_first_m`, `z_last_m`; curvilinear: `surface_elevation` (path of e: `/grid/surface_elevation_m` for grid 0), `layer_fit_max_error_m`, and below the top `top_surface_fit_max_error_m`. The root keeps the surfaces (`/surface{L}/mag`, `/peak/surface_mag`, `/material/surface_vs_code`, `/grid/*`), which belong to grid 0, and its shape/levels/layout/h_m/origin/curvilinear/volume_finest_level describe grid 0; root `/vol{L}`, `/peak/mag` and `/material/vol{L}/vs_code` are absent. A single-grid store (plain `.ssi`, one grid, or `--grids top`) keeps the version-2 layout and `format_version` 2. Readers accept 2 and 3.
2. **One companding.** vref = p99.9 and vclip = 1.05 × max of the level-0 peaks of all grids together; the noise floor uses the largest ZFP tolerance among grids. `/stats` is global, each group has its own statistics. Vs codes share one range over all grids and the surface. V1 and the f_max samples use the top grid; `mode=mag` files skip V1.
3. **Resolution.** `--finest-spacing-m` applies per grid (a coarser grid is stored as is). `--volume-finest-level N` is the top grid's; a grid whose stored spacing is 2^m × the top grid's gets `max(0, N − m)` (`grid_volume_finest_level`), so the volume is about h₀·2^N everywhere (400 m for a 200 m top and N = 1) and a coarse grid keeps its only resolution. **Level-0 slab (user decision):** `--slab-depth-m D` (default 3000; 0 = off). When a grid's N > 0, its volume, Vs codes and a level-0 peak (`peak/mag_level0`, `/peak/mag_level0` for a single grid) are also stored at level 0 for the contiguous layers k < K0 whose depth is ≤ D (SW4 z for Cartesian grids, the per-layer mean z for curvilinear ones); `level0_nk` = K0 and `slab_depth_m` (the deepest kept layer's depth) are recorded on the root (single grid, or grid 0) and the group, and the layout's `level0_nk` equals K0. Levels ≥ N still cover the whole grid. No slab when N = 0 (level 0 is whole anyway) or no layer is shallow enough. Readers use level 0 where it exists and the finest other level elsewhere (`ViewStore.k_pieces`, `depth_pieces`, `plane_pieces`). With the natural SW4 stack a 200 m top grid ending near 3 km is stored whole at 200 m; the single 14 km RCH grid gets 200 m to 3 km and 400 m below.
4. **Interfaces and depth.** The lower grid's copy of each interface layer is dropped (`source_k_dropped` = 1), so stacked grids store each depth once. Grid n owns depth_top_m < z ≤ depth_bottom_m (grid 0 also everything above; depth_top_m of n + 1 = depth_bottom_m of n = the interface z); inside a Cartesian grid k = clamp(round((z − z_first_m)/h_m), 0, nk − 1), inside a curvilinear grid the nearest mean layer depth (`ViewStore.locate_depth`).
5. **Second curvilinear grid: unverified.** No real file with two curvilinear grids exists locally (the Fiordland file was not yet produced), so each curvilinear grid below the top carries its own separable fit z = d(k) − (e − ē)·w(k) with its own e; `top_surface_fit_max_error_m` records how well the top grid's free surface would serve instead, to be read on the real file.
6. **Measured.** `.scratch/stores/allgrids_flat.svs.h5` (50/100/200 m Cartesian, ZFP vel, all stored at 200 m) 0.16 MB; `allgrids_topo.svs.h5` (100 m curvilinear over 100 m and 200 m Cartesian, ZFP mag) 0.14 MB. Fixtures: `testdata/stores/fake_v3_multigrid.svs.h5` and `fake_v2_slab.svs.h5` (fake_v2 and fake_v2_full are unchanged, no slab).
7. **Measured, RCH with the slab default** (3 workers, 8 GB, `.scratch/stores/rch.svs.h5`): 456 → 1212 MB; `/vol0` (slab, 21 of 77 layers, down to 2852 m mean depth) 753 MB, `/vol1` 367 MB and the surfaces 86 MB unchanged, `/peak` 0.6 → 1.5 MB, `/material` 0.5 → 1.5 MB, `/index` 0.5 → 1.3 MB; 294 → 325 s, peak RSS 2.4 GB; SW4-rigidity moment identical. `rch.before_slab.report.json` keeps the previous report; `rch_full.svs.h5` is untouched.

## 33. Revision 12 (WP-MG3, 2026-12-06): real multi-grid stores

1. **Lower curvilinear grids.** On the Fiordland parent stack (`rch_parent.svs.h5`) the 400 m curvilinear grid's own fit has `layer_fit_max_error_m` 0.0005 and `top_surface_fit_max_error_m` 0.0005: SW4's second curvilinear grid is separable with its own e, d, w, and its e is a scaled copy of the topography (e₁ − ē₁ = 0.628 (e₀ − m₀) to 0.25 mm). The viewer re-expresses each lower curvilinear grid against grid 0's elevation (`svs_core::stack::lower_profile`); drawing it with grid 0's e and its own w put its layers up to 569 m off. Drawn positions now match SW4's z to 0.001 m on both sides of the (1306–2986 m) interface. Layer depths d(k) are summed in float64 (a float32 mean was 5 m off near 9 km).
2. **Decimation keeps node positions.** A source finer than `--finest-spacing-m` is decimated by a centred `[1, 2, 1]/4` filter repeated (stored node m = source node m·f, low-passed), not by the block mean (§29), whose values sat (f − 1)h/2 off the stored node positions; workers read f halo rows. A lower grid's interface layer is dropped after decimation, so with a factor its first stored layer is one stored spacing below the interface and stacked grids tile depth exactly (allgrids_flat: 0–600 | 800–1800 | 2000–4000 m, was 700–1700 with a 300 m band). z coordinates are subsampled, not filtered.
3. **Deep thin grids.** A grid below the top starts at the top grid's stored volume level by spacing (`grid_volume_finest_level` of the top's actual level) and its pyramid gets the levels that needs, halving only the axes that can (`Layout.create(force_levels=True)`; the validator's pyramid rule adds `min_levels = volume_finest_level + 1` for grids below the top). `rch_allgrids` grid 1 (200 m Cartesian, 10 layers): 214 → 62 MB at factors (2, 2, 1); the store 1638 → 1484 MB.
4. **Slab bottom.** Both pieces of a vertical slice across a slab's bottom draw `v1 · (v0 / v1(z_L))^w` (v0 the slab's level 0 clamped at its last layer z_L, v1 level 1, w from 1 to 0 over one coarse cell): no step, no blur inside the slab.
5. **One GPU device per process** (`GpuContext::shared_headless`, used by `svs_engine::headless_gpu` and the test helpers): concurrent `vkDestroyDevice` on the NVIDIA driver deadlocked the test binaries.

## 34. Revision 13 (WP-C1, 2026-12-06): codec registry, code step, no pre-pass

1. **Codec registry.** A coded dataset's `codec` attribute is a `+`-separated pipeline of predictor stages from `kdiff`, `idiff`, `jdiff`, `lorenzo2`, ending in `zstd` (`format.parse_codec`, `svs_store::codec::Codec::parse`, same grammar; an unknown stage or a missing `zstd` is a typed error). Each stage is a wrapping u8 difference inside one chunk along k, i or j (value itself at the chunk-local first index); `lorenzo2` is the 2-D Lorenzo predictor in (i, j), the same bytes as `idiff+jdiff`. Stages are applied in the listed order and undone in reverse by cumulative sums; all are causal, so HDF5's zero padding of edge chunks never matters and readers undo only the chunk prefix a box needs. `kdiff` needs a k axis. The `predictor` attribute is `k_difference` for `kdiff+zstd`, `none` for `zstd` (the legacy codecs, still read) and `codec` otherwise. Vs code datasets carry `codec` too (absent: `zstd`).
2. **Defaults (lossless).** Volume, peak and Vs-volume codes `idiff+jdiff+zstd`; surface, surface-peak and surface-Vs codes `lorenzo2+zstd` (measured per chunk against kdiff+zstd / zstd: 0.835 and 0.610). `--volume-codec` / `--surface-codec` override (tests and fixtures write the legacy pair).
3. **Code step.** `prepare --code-step S` (1, 3, 5; default 1) stores bin indices `0 if c == 0 else 1 + (c − 1) // S` of the volume and surface time series, records `code_step = S` and uses `kdiff+idiff+zstd` (volume) / `lorenzo2+zstd` (surface); readers map indices back with the 256-entry `format.code_table` (bin centres, code 0 exact, error ≤ (S − 1)/2 codes) in the same pass that scatters the chunk, so companding, shaders and colour bar are unchanged. Peaks and Vs stay at step 1. The worker applies the predictor when its slab rows are whole chunks at that level, otherwise the main process does after assembling the time block.
4. **Range estimate, no pre-pass.** vref (p99.9 of per-node peaks) and vclip (1.05 × max) come from every 8th time block (`range_block_stride`), all nodes; runs with fewer than 32 blocks, or `--exact-range`, read every block. Per-node peaks, frame maxima, V1 vectors, f_max samples, `/stats` and `/display` now come from the main pass and are exact; values above vclip become code 255 and the report counts them (`range.clipped`, with `vref_exact`, `vclip_exact`). Measured (stride 8): vclip exact on RCH, the parent stack and the all-grid run (their maximum is in a sampled block), 0 clipped; vref −0.8 % (RCH), −1.4 % (all grids), −28 % (parent stack); on the 25-block local case stride 8 would give vref −31 %, vclip −15 % (so it reads every block). vref only sets the floor vref·10^−decades: on the ZFP stores the floor is the input tolerance and the codes are unchanged; elsewhere a 30 % lower floor widens the span by 0.15 decade.
5. **Measured** (3 workers, 8 GB): RCH 1212 → 1008 MB (step 3: 779 MB), 325 → 252 s; parent stack 1472 → 1218 MB (step 3: 933 MB), 142 → 110 s; all grids 1484 → 1226 MB, 286 → 200 s; local 143 → 123 MB, 25 → 26 s (exact range). Decode speed of the RCH reads is within ±15 % of kdiff+zstd at 1 and 8 threads (`bench_rch` with `SVS_BENCH_STORES`). The step-3 parent store renders the Hāwea Flat basin section at t = 38 s and at t = 70 s (vmax 0.002) within 5/255 per channel of the lossless one.

## 35. Revision 14 (WP-L1, WP-L2, 2026-12-06): load time and latency at production scale

Recorded here for both packages (WP-L1 changed the code without a record). Numbers: `load_bench` (1920 × 1080, RTX 2060, 8 threads) on `scale.svs.h5` (grid 0 3261 × 1541 × 18 at 200 m), `rch_parent`, `rch`.

1. **Lazy chunk tables (WP-L1).** A chunk table stored as a contiguous little-endian dataset is read from the memory map on use and its rows are bounds-checked on first use (`raw::Table::Mapped`); only chunked, filtered or big-endian tables are read and checked at open. Opening no longer reads ≈ 80 MB of rows for 1500 production frames; `svs check-store` still checks every row.
2. **Parallel open (WP-L1).** `svs view` and `svs serve` open the store on a thread while the GPU device (or the window) is created (each ≈ 0.2 s at scale). Deflated f32 datasets (the relief) are inflated chunk by chunk on rayon from the map (libhdf5: 94 ms serially for 3261 × 1541); the relief pyramid averages row pairs; the elevation range is computed once; the relief mesh uploads only the level it samples; surface frames, depth planes and surface statics are uploaded in an (i, j) texture layout (the k-major layout padded each one-texel row and ran the NVIDIA device out of memory); context label placement is cached until the camera, layers or viewport change; the headless engine waits on the device after each draw so staging buffers are reclaimed.
3. **Engine start (WP-L2).** `Engine::start_timings` (and `RendererTimings`) time the phases. At scale 52 of the 63 ms were `scene_info`'s stacked relief: `lower_profile` interpolated grid 0's elevation at every node of each lower grid (40 ms), and `Topography::new` rebuilt the elevation pyramid grid 0's relief already had (10 ms). The profile fit now uses a strided sample of ≤ 2¹⁶ nodes and the stacked relief reuses the pyramid (`Topography::restacked`): 63 → 18 ms warm (8 ms pipelines, 7 ms the pyramid copy). A cold first process pays ≈ 160 ms of pipeline creation (driver shader cache), whatever the store.
4. **Cropped reads (WP-L2).** `SceneStore::lateral_chunk` gives a dataset's (i, j) chunk extents; `read_grid_plane_crop` / `read_surface_crop` read a lateral `Crop` (`[[i_lo, i_hi], [j_lo, j_hi]]` at the level, k whole; the default reads whole and crops). Each planned piece records the world (x, y) box of its part inside the frustum (`crop::visible_xy`; with relief, of its displaced bounding box), and `crop::apply` turns it into the chunk-aligned rectangle plus one chunk of margin, held while the view's chunks (no margin) stay inside it, so moves smaller than the margin request nothing; a whole plane gives way to a crop. The crop is part of the request key (`Source::Plane { crop }`, `Source::Surface { crop }`), so decode-ahead, the budget (cropped values) and eviction follow it. Chosen over a per-piece tile atlas: during playback every tile is new each frame, so an atlas saves decoding only while paused, and the margin already makes small pans free; a crop is one texture with an offset (`ResidentPlane::offset`, `ResidentVolume::offset`). The renderer draws a cropped piece as the part between its first and last texel centres from the crop and up to four strips around it from the coarsest resident volume (`split_quad`); across a slab bottom the blend uses both pieces' common crop. Screenshots read whole planes. Surfaces chunked 256 × 256 (2 × 2 chunks on RCH) are not cropped there (one chunk of margin covers them); 64 × 64 volume planes are. Close-up playback at scale: 26 → 79 advanced frames/s (level 0 instead of the over-budget level 1; 3.0 M → 2.2 M values a frame, 148 → 9 MB/s read).
5. **Coarse first (WP-L2).** A frame is presented as soon as the coarsest volumes of grid 0 and of the shown lower grids are resident, on open, on a scrub and after a camera move, and again as each finer piece arrives; a piece not yet resident is drawn from its grid's coarsest volume and its `shown` level says so. While playing, the advance still waits for a complete frame at the selected levels (one level coarser over budget), so steady playback never shows a mixed frame.

## 36. Revision 15 (user decision, 2026-12-06): code step 3 by default

1. **Default.** `prepare --code-step` (and `PrepareOptions.code_step`) defaults to 3 instead of 1: the volume and surface time series store 86 bins of 3 codes (code 0 exact, error at most 1 code ≈ ±2.9 % amplitude), with the §34.3 codecs `kdiff+idiff+zstd` (volume) and `lorenzo2+zstd` (surface). Peaks and Vs stay at step 1 (`idiff+jdiff+zstd` / `lorenzo2+zstd`). `--code-step 1` still writes lossless codes; 5 stays available. Readers are unchanged (they already honour `code_step`).
2. **Fixtures.** `scripts/make_fixture_store.py` passes `code_step=1` explicitly for `fake_v2`, `fake_v2_full`, `fake_v2_slab` and `fake_v3_multigrid` (`fake_v2_step3` keeps 3), so the stores and sidecars are byte-for-byte what they were. Tests that need exact codes pass `code_step=1`; `test_default_is_code_step_3` checks the default path against an explicit step 3 and the lossless store.
3. **Measured** (3 workers, 8 GB, re-converted with the default): `rch` 1008 → 779 MB (347 s, 2.33 GB peak RSS), `rch_parent` 1218 → 933 MB (141 s, 0.90 GB), matching the earlier explicit `*_step3` stores, which now duplicate them. `local` and `rch_allgrids` were not re-converted and remain at step 1.
