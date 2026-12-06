//! [`Hdf5Store`]: the native reader of format-3 `*.svs.h5` stores: every grid under
//! `/grids/{n}`, a single-grid store being `grid_count == 1`. libhdf5 (hdf5-metno) reads attributes and the small static
//! datasets (time, LUTs, material, rupture) at open; coded wavefield chunks
//! never go through libhdf5's filter pipeline: the file is memory-mapped read-only and
//! [`crate::raw`] reads, zstd-decodes and assembles only the chunks a request intersects,
//! on rayon.
//!
//! The store is trusted to be what the Python writer and its `verify` produce (dtypes,
//! ranks, filters, codecs, shapes); this reader checks only the format version, the
//! request ranges, and every byte range it reads from the map against the file.
//!
//! Every dataset path comes from `crate::schema::paths` (or is derived from its templates),
//! every attribute name from `crate::schema::attrs`.

use crate::codec::Codec;
use crate::raw::{Coded, Counters, IoStats};
use crate::schema::{attrs, groups, keys, layout, paths};
use crate::{
    Axis, DisplayDefaults, DisplayKind, Isochrones, LevelInfo, Lut, LutName, Luts, NodeGrid,
    RuptureData, RuptureSegment, SceneInfo, Sw4Georef,
};
use crate::{Companding, Result, StaticField, StoreError, TexBuf, TexFrame};
use hdf5::H5Type;
use hdf5::types::{VarLenAscii, VarLenUnicode};
use std::path::Path;
use std::sync::Arc;

fn h5e(ctx: &str) -> impl FnOnce(hdf5::Error) -> StoreError + '_ {
    move |e| StoreError::other(format!("hdf5: {ctx}: {e}"))
}

fn invalid(msg: impl Into<String>) -> StoreError {
    StoreError::other(format!("invalid store: {}", msg.into()))
}

/// Whether every component of `path` exists (H5Lexists needs the parents).
fn exists(file: &hdf5::File, path: &str) -> bool {
    let mut cur = String::new();
    for part in path.split('/').filter(|p| !p.is_empty()) {
        cur.push('/');
        cur.push_str(part);
        if !file.link_exists(&cur) {
            return false;
        }
    }
    true
}

/// Scalar attribute `name` of `loc`.
fn a<T: H5Type>(loc: &hdf5::Location, name: &str) -> Result<T> {
    loc.attr(name).and_then(|a| a.read_scalar::<T>()).map_err(|e| invalid(format!("{name}: {e}")))
}

/// Attribute `name` of `loc`, `None` when absent.
fn a_opt<T: H5Type>(loc: &hdf5::Location, name: &str) -> Result<Option<T>> {
    let has = loc.attr_names().is_ok_and(|n| n.iter().any(|x| x == name));
    if has { a(loc, name).map(Some) } else { Ok(None) }
}

/// 1-D attribute `name` of `loc` of `N` values.
fn a_arr<const N: usize>(loc: &hdf5::Location, name: &str) -> Result<[f64; N]> {
    let v = loc
        .attr(name)
        .and_then(|a| a.read_raw::<f64>())
        .map_err(|e| invalid(format!("{name}: {e}")))?;
    v.try_into().map_err(|v: Vec<f64>| invalid(format!("{name}: {} values, expected {N}", v.len())))
}

/// String attribute (h5py writes UTF-8 or ASCII variable-length strings).
fn a_str(loc: &hdf5::Location, name: &str) -> Result<String> {
    a::<VarLenUnicode>(loc, name)
        .map(|s| s.as_str().to_owned())
        .or_else(|_| a::<VarLenAscii>(loc, name).map(|s| s.as_str().to_owned()))
}

/// Bool attribute (h5py writes numpy bools as an HDF5 enum of i8 {FALSE, TRUE}).
fn a_bool(loc: &hdf5::Location, name: &str) -> Result<bool> {
    a::<bool>(loc, name).or_else(|_| a::<i64>(loc, name).map(|v| v != 0))
}

fn dataset(file: &hdf5::File, path: &str) -> Result<hdf5::Dataset> {
    file.dataset(path).map_err(|_| invalid(format!("missing dataset {path}")))
}

/// A whole dataset, flattened.
fn read<T: H5Type>(file: &hdf5::File, path: &str) -> Result<Vec<T>> {
    dataset(file, path)?.read_raw::<T>().map_err(h5e(path))
}

/// A whole `(n, M)` dataset, as rows.
fn read_rows<T: H5Type + Copy, const M: usize>(
    file: &hdf5::File,
    path: &str,
) -> Result<Vec<[T; M]>> {
    Ok(read::<T>(file, path)?.as_chunks::<M>().0.to_vec())
}

thread_local! {
    /// Time spent locating chunk tables in the current `open`.
    static TABLE_TIME: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// Where [`Hdf5Store::open`] spent its time (ms).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpenTimings {
    /// libhdf5 open, attributes, small datasets (everything not listed below).
    pub hdf5_ms: f64,
    /// Chunk tables: locating and bounds-checking.
    pub chunk_tables_ms: f64,
    /// Rupture datasets.
    pub rupture_ms: f64,
    /// Relief: elevation read and pyramid.
    pub topography_ms: f64,
    /// `/context`.
    pub context_ms: f64,
    /// The whole open.
    pub total_ms: f64,
}

/// Opens a coded dataset (`nt` frames if timed, else `None`) and locates its chunk table,
/// which must be a contiguous little-endian dataset inside the file (`file_len` bytes):
/// its rows are read from the map.
fn load_coded(file: &hdf5::File, path: &str, nt: Option<usize>, file_len: u64) -> Result<Coded> {
    let at = |e: StoreError| invalid(format!("{path}: {e}"));
    let ds = dataset(file, path)?;
    let chunk = ds.chunk().ok_or_else(|| invalid(format!("{path}: not chunked")))?;
    let t = usize::from(nt.is_some());
    let pad = |v: &[usize]| std::array::from_fn(|a| v.get(t + a).copied().unwrap_or(1));
    let (shape, chunk): ([usize; 3], [usize; 3]) = (pad(&ds.shape()), pad(&chunk));
    let codec = Codec::parse(&a_str(&ds, attrs::CODEC)?).map_err(at)?;
    let code_table = crate::codec::code_table(a(&ds, attrs::CODE_STEP)?).map_err(at)?;
    let companding = Companding::new(
        a(&ds, attrs::VREF)?,
        a(&ds, attrs::VCLIP)?,
        a(&ds, attrs::DECADES)?,
        crate::companding::DEFAULT_COMPANDING_BITS,
    )
    .map_err(at)?;

    let table_t0 = std::time::Instant::now();
    let grid: [usize; 3] = std::array::from_fn(|a| shape[a].div_ceil(chunk[a]));
    let frames = nt.unwrap_or(1);
    let bytes = (frames * grid.iter().product::<usize>() * 16) as u64;
    let tpath = format!("{}{path}", layout::CHUNK_TABLE_PREFIX);
    let tds = dataset(file, &tpath)?;
    let little = cfg!(target_endian = "little")
        && tds.dtype().is_ok_and(|t| t.byte_order() == hdf5::datatype::ByteOrder::LittleEndian);
    let table_offset = tds
        .offset()
        .filter(|&o| {
            little
                && !tds.is_chunked()
                && tds.storage_size() == bytes
                && o.checked_add(bytes).is_some_and(|e| e <= file_len)
        })
        .ok_or_else(|| {
            invalid(format!(
                "{tpath}: not a contiguous little-endian table of {bytes} bytes in the file"
            ))
        })?;
    TABLE_TIME.with(|t| t.set(t.get() + table_t0.elapsed()));
    Ok(Coded {
        path: path.to_owned(),
        shape,
        chunk,
        grid,
        codec,
        code_table,
        companding,
        table_offset: table_offset as usize,
    })
}

/// One grid's coded datasets, `/grids/{n}/…`.
struct GridData {
    info: crate::GridInfo,
    /// `vol{L}/mag`, level order; `None` below `volume_finest_level` except a slab's
    /// level 0 (k extent `level0_nk`).
    vol: Vec<Option<Coded>>,
    /// `peak/mag` (at `volume_finest_level`).
    peak: Coded,
    /// `peak/mag_level0` of a slab.
    peak0: Option<Coded>,
}

/// Loads grid `n` (`/grids/{n}`): its attributes and coded datasets. `surface_ij`: grid 0's
/// (fi, fj) per level, from the surface pyramid.
fn load_grid(
    file: &hdf5::File,
    n: u32,
    nt: usize,
    file_len: u64,
    surface_ij: Option<&[[u32; 2]]>,
) -> Result<GridData> {
    let gpath = groups::grid(n);
    let g = file.group(&gpath).map_err(|_| invalid(format!("missing {gpath}")))?;
    let h = a::<f64>(&g, attrs::H_M)?;
    let shape = a_arr::<3>(&g, attrs::SHAPE)?.map(|v| v as usize);
    let grid = NodeGrid::isotropic(h, a_arr::<3>(&g, attrs::ORIGIN_M)?, shape);
    let n_levels = a::<i64>(&g, attrs::LEVELS)? as u32;
    let finest = a::<i64>(&g, attrs::VOLUME_FINEST_LEVEL)? as u32;
    let level0_nk = a_opt::<i64>(&g, attrs::LEVEL0_NK)?.map_or(0, |v| v.max(0) as usize);
    let curvilinear = a_bool(&g, attrs::CURVILINEAR)?;
    let factors_of = |path: &str| -> Result<[u32; 3]> {
        Ok(a_arr::<3>(&*dataset(file, path)?, attrs::FACTORS)?.map(|x| x as u32))
    };
    // Below the finest volume level an axis halves at every level until it stops:
    // f_L = min(2^L, f_N) (fi, fj from the surface pyramid for grid 0).
    let f_finest = factors_of(&paths::grids_volume(n, finest))?;
    let (mut levels, mut vol) = (Vec::new(), Vec::new());
    for l in 0..n_levels {
        let vpath = paths::grids_volume(n, l);
        let slab = l == 0 && level0_nk > 0 && exists(file, &vpath);
        let f = if l >= finest || slab {
            vol.push(Some(load_coded(file, &vpath, Some(nt), file_len)?));
            factors_of(&vpath)?
        } else {
            vol.push(None);
            let halve = |f: u32| (1u32 << l).min(f);
            match surface_ij {
                Some(s) => [s[l as usize][0], s[l as usize][1], halve(f_finest[2])],
                None => f_finest.map(halve),
            }
        };
        levels.push(LevelInfo::of(&grid, l as u8, f));
    }
    // /vol0 of a `small` store or a slab stops above the slab depth (nkv_0 <= nk_0).
    let nkv0 = vol[0].as_ref().map_or(0, |v: &Coded| v.shape[2]);
    let peak0 = if finest > 0 && nkv0 > 0 {
        Some(load_coded(file, &paths::grids_peak_level0(n), None, file_len)?)
    } else {
        None
    };
    let layer_depth = if curvilinear {
        Some(
            read::<f32>(file, &paths::grids_layer_depth_m(n))?.into_iter().map(f64::from).collect(),
        )
    } else {
        // A Cartesian grid's layer depths are `z0 + k h`.
        a_opt::<f64>(&g, attrs::Z_FIRST_M)?
            .map(|z0| (0..shape[2]).map(|k| z0 + k as f64 * h).collect())
    };
    let mut info = crate::GridInfo::new(grid, levels, finest as u8, nkv0, layer_depth, curvilinear);
    info.n = n as u8;
    [info.depth_top_m, info.depth_bottom_m] =
        [a(&g, attrs::DEPTH_TOP_M)?, a(&g, attrs::DEPTH_BOTTOM_M)?];
    if curvilinear && n > 0 {
        info.layer_weight = Some(read::<f32>(file, &paths::grids_layer_weight(n))?);
        // The grid's own e (its first stored layer's elevation), against which its w
        // was fitted.
        info.surface_elevation_m = Some(read::<f32>(file, &paths::grids_surface_elevation_m(n))?);
    }
    let peak = load_coded(file, &paths::grids_peak(n), None, file_len)?;
    Ok(GridData { info, vol, peak, peak0 })
}

/// An open scene store.
pub struct Hdf5Store {
    /// What the viewer knows about the store, built at open.
    scene: Arc<SceneInfo>,
    file: hdf5::File,
    map: memmap2::Mmap,
    /// Every grid's volume and peak, top first.
    grids: Vec<GridData>,
    /// `/surface{L}/mag`, level order.
    surface: Vec<Coded>,
    counters: Counters,
    /// Phases of the open.
    open_timings: OpenTimings,
}

/// `/grid/surface_elevation_m` `(ni, nj)`, `/grid/layer_depth_m` `(nk,)` and
/// `/grid/layer_weight` `(nk,)` of a curvilinear top grid `grid`, as a [`Topography`]
/// (elevation pyramid built here, at open).
///
/// [`Topography`]: crate::Topography
fn read_topography(file: &hdf5::File, grid: NodeGrid, map: &[u8]) -> Result<crate::Topography> {
    let elevation = read_f32_parallel(file, paths::GRID_SURFACE_ELEVATION_M, map)?;
    let depth = read::<f32>(file, paths::GRID_LAYER_DEPTH_M)?;
    let weight = read::<f32>(file, paths::GRID_LAYER_WEIGHT)?;
    crate::Topography::new(grid, elevation, depth, weight).map_err(invalid)
}

/// The `/context` group (`sim_vis_3d.store.format` `CONTEXT*`): places and the line kinds
/// present; `None` when the group is absent.
fn read_context(file: &hdf5::File) -> Result<Option<crate::Context>> {
    use crate::context::{self as cx, LineKind};
    let group_path = groups::CONTEXT;
    if !exists(file, group_path) {
        return Ok(None);
    }
    let group = file.group(group_path).map_err(h5e(group_path))?;
    let mut ctx = crate::Context {
        sources_json: a_str(&group, attrs::CONTEXT_SOURCES)?,
        attribution: a_str(&group, attrs::CONTEXT_ATTRIBUTION)?,
        ..Default::default()
    };
    let names = |offsets: &str, utf8: &str, n: usize| -> Result<Vec<String>> {
        let (o, u) = (read::<u32>(file, offsets)?, read::<u8>(file, utf8)?);
        cx::split_names(offsets, &o, &u, n)
    };
    let xy = read_rows::<f32, 2>(file, paths::PLACE_XY_KM)?;
    let place_names = names(paths::PLACE_NAME_OFFSETS, paths::PLACE_NAME_UTF8, xy.len())?;
    ctx.places = cx::places_from(
        &xy,
        &read::<f32>(file, paths::PLACE_ELEVATION_M)?,
        &read::<u8>(file, paths::PLACE_KIND)?,
        &read::<u32>(file, paths::PLACE_RANK)?,
        &read::<u8>(file, paths::PLACE_SOURCE)?,
        place_names,
    )?;
    for kind in LineKind::ALL {
        let k = kind.name();
        let vertices_path = paths::line_vertices_km(k);
        if !exists(file, &vertices_path) {
            continue;
        }
        let vertices = read_rows::<f32, 2>(file, &vertices_path)?;
        let offsets = read::<u32>(file, &paths::line_offsets(k))?;
        let nf = offsets.len().saturating_sub(1);
        let closed = read::<u8>(file, &paths::line_closed(k))?;
        let source = read::<u8>(file, &paths::line_source(k))?;
        let line_names = names(&paths::line_name_offsets(k), &paths::line_name_utf8(k), nf)?;
        let base = format!("{}/{k}", groups::CONTEXT_LINES);
        ctx.lines[kind.index()] =
            cx::lines_from(&base, &vertices, &offsets, &closed, &source, line_names)?;
    }
    Ok(Some(ctx))
}

impl Hdf5Store {
    /// Opens a store: checks `format_version` against `crate::schema::FORMAT_VERSIONS`,
    /// reads the metadata, LUTs, material attributes, rupture, relief and context, locates
    /// every coded dataset's chunk table, and memory-maps the file. The grids' own
    /// attributes (`/grids/{n}`) describe them; the root's copies of grid 0's are not read.
    pub fn open(path: &Path) -> Result<Self> {
        let open_t0 = std::time::Instant::now();
        TABLE_TIME.with(|t| t.set(std::time::Duration::ZERO));
        let shown = path.display().to_string();
        let io = |e: std::io::Error| StoreError::other(format!("{shown}: {e}"));
        let raw = std::fs::File::open(path).map_err(io)?;
        // SAFETY: the map is read-only and private to this process; the store is immutable
        // once written (prepare writes to a temporary name and renames). A concurrent
        // truncation by another process would fault; that is outside the contract.
        let map = unsafe { memmap2::Mmap::map(&raw) }.map_err(io)?;
        let file_len = map.len() as u64;
        let file = hdf5::File::open(path).map_err(h5e(&shown))?;

        let found = a::<i64>(&file, attrs::FORMAT_VERSION)?;
        let accepted = crate::schema::FORMAT_VERSIONS;
        if !u32::try_from(found).is_ok_and(|f| accepted.contains(&f)) {
            return Err(StoreError::other(format!(
                "unsupported store format_version {found} (this reader accepts {accepted:?})"
            )));
        }

        let georef = Sw4Georef {
            azimuth_deg: a(&file, attrs::AZIMUTH_DEG)?,
            lon_lat_origin: a_arr::<2>(&file, attrs::LON_LAT_ORIGIN)?,
            projection: a_str(&file, attrs::PROJECTION)?,
        };
        let frame_times_s = read::<f64>(&file, paths::TIME_FRAME_S)?;
        let nt = frame_times_s.len();

        // The surface pyramid (grid 0's levels, from level 0; its (fi, fj) are grid 0's).
        let g0 = file.group(&groups::grid(0)).map_err(h5e("grid 0"))?;
        let (mut surface, mut surface_ij) = (Vec::new(), Vec::new());
        for l in 0..a::<i64>(&g0, attrs::LEVELS)? as u32 {
            let spath = paths::surface(l);
            surface.push(load_coded(&file, &spath, Some(nt), file_len)?);
            let f = a_arr::<3>(&*dataset(&file, &spath)?, attrs::FACTORS)?;
            surface_ij.push([f[0] as u32, f[1] as u32]);
        }

        let mut grids = Vec::new();
        let mut k_offset = 0;
        for n in 0..a::<i64>(&file, attrs::GRID_COUNT)? as u32 {
            let ij = (n == 0).then_some(&surface_ij[..]);
            let mut gd = load_grid(&file, n, nt, file_len, ij)?;
            gd.info.k_offset = k_offset;
            k_offset += gd.info.grid.shape[2];
            grids.push(gd);
        }
        let grid = grids[0].info.grid;
        let curvilinear = grids[0].info.curvilinear;

        // /display: vmax per kind, LUTs.
        let display_path = groups::DISPLAY;
        let display_group =
            file.group(display_path).map_err(|_| invalid(format!("missing {display_path}")))?;
        let mut display = DisplayDefaults::default();
        for &kind in DisplayKind::ALL {
            display.vmax.insert(kind, a(&display_group, &keys::display(kind))?);
            display.surface_vmax.insert(kind, a(&display_group, &keys::surface_display(kind))?);
        }
        let lut = |name: LutName| -> Result<Lut> {
            let p = paths::lut(name);
            Lut::from_flat(&read::<u8>(&file, &p)?).map_err(|e| invalid(format!("{p}: {e}")))
        };
        let luts = Luts {
            magnitude: lut(LutName::Magnitude)?,
            vs: lut(LutName::Vs)?,
            slip: lut(LutName::Slip)?,
        };

        // Material attributes (optional): the Vs codes'.
        let code_path = paths::MATERIAL_VS_SURFACE_CODE;
        let vs_range_m_s = if exists(&file, code_path) {
            let ds = dataset(&file, code_path)?;
            Some([a(&ds, attrs::P1)?, a(&ds, attrs::P99)?])
        } else {
            None
        };
        // An envelope store's window is its mean stored frame spacing.
        let envelope = a_str(&file, attrs::TIME_AGGREGATE)? == layout::TIME_AGGREGATE_MAX;
        let t = &frame_times_s;
        let dt = if nt >= 2 { (t[nt - 1] - t[0]) / (nt - 1) as f64 } else { 0.0 };

        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let rupture = read_rupture(&file)?.filter(|r| !r.segments.is_empty()).map(Arc::new);
        let rupture_ms = ms(t);
        let t = std::time::Instant::now();
        let topography = if curvilinear { Some(read_topography(&file, grid, &map)?) } else { None };
        let topography_ms = ms(t);
        let t = std::time::Instant::now();
        let context = read_context(&file)?.map(Arc::new);
        let context_ms = ms(t);

        // A multi-grid store is drawn in the stacked scene space (crate::stack): the
        // scene grid spans every grid's layers and the relief maps scene layers to depth.
        let infos: Vec<crate::GridInfo> = grids.iter().map(|g| g.info.clone()).collect();
        let (scene_grid, topography) = if infos.len() > 1 {
            let t = crate::stack::stack_topography(&infos, topography.as_ref()).ok();
            (crate::stack::scene_grid(&infos), t)
        } else {
            (grid, topography)
        };
        let scene = SceneInfo {
            grid: scene_grid,
            georef,
            levels: infos[0].levels.clone(),
            volume_finest_level: infos[0].volume_finest_level,
            frame_times_s,
            display,
            luts,
            vs_range_m_s,
            curvilinear,
            envelope_window_s: envelope.then_some(dt),
            rupture,
            topography: topography.map(Arc::new),
            context,
            grids: infos,
        };
        let total_ms = ms(open_t0);
        let chunk_tables_ms = TABLE_TIME.with(|t| t.get()).as_secs_f64() * 1e3;
        let open_timings = OpenTimings {
            hdf5_ms: total_ms - chunk_tables_ms - rupture_ms - topography_ms - context_ms,
            chunk_tables_ms,
            rupture_ms,
            topography_ms,
            context_ms,
            total_ms,
        };
        Ok(Hdf5Store {
            scene: Arc::new(scene),
            file,
            map,
            grids,
            surface,
            counters: Counters::default(),
            open_timings,
        })
    }

    /// What the viewer knows about the store.
    pub fn scene(&self) -> &Arc<SceneInfo> {
        &self.scene
    }

    fn grid_data(&self, grid: u8) -> Result<&GridData> {
        self.grids.get(usize::from(grid)).ok_or_else(|| {
            StoreError::Absent(format!("grid {grid} (the store has {})", self.grids.len()))
        })
    }

    /// Where [`Self::open`] spent its time.
    pub fn open_timings(&self) -> OpenTimings {
        self.open_timings
    }

    /// I/O of the raw read path since open (or [`Self::reset_io_stats`]).
    pub fn io_stats(&self) -> IoStats {
        self.counters.snapshot()
    }

    /// Zeroes [`Self::io_stats`].
    pub fn reset_io_stats(&self) {
        self.counters.reset();
    }

    fn check_frame(&self, frame: usize) -> Result<()> {
        let nt = self.scene.frame_times_s.len();
        if frame < nt {
            Ok(())
        } else {
            Err(StoreError::other(format!("out of range: frame {frame} (nt = {nt})")))
        }
    }

    fn level(&self, level: u8) -> Result<usize> {
        let l = usize::from(level);
        let n = self.surface.len();
        if l < n {
            Ok(l)
        } else {
            Err(StoreError::other(format!("out of range: level {level} (levels = {n})")))
        }
    }

    /// Grid `g`'s `vol{level}/mag`; `Absent` below `volume_finest_level` except a
    /// slab's level 0.
    fn volume_of<'a>(&self, g: &'a GridData, level: u8) -> Result<&'a Coded> {
        let l = usize::from(level);
        if l >= g.vol.len() {
            return Err(StoreError::other(format!(
                "out of range: level {level} (levels = {})",
                g.vol.len()
            )));
        }
        g.vol[l].as_ref().ok_or_else(|| {
            StoreError::Absent(format!(
                "volume level {level} of grid {} (the volume starts at level {})",
                g.info.n, g.info.volume_finest_level
            ))
        })
    }

    fn codes(&self, c: &Coded, frame: usize, lo: [usize; 3], hi: [usize; 3]) -> Result<TexFrame> {
        let data = c.read_box(&self.map, frame, lo, hi, &self.counters)?;
        Ok(TexFrame {
            dims: std::array::from_fn(|a| hi[a] - lo[a]),
            buf: TexBuf::Codes { data, companding: c.companding },
        })
    }

    fn plane_of(
        &self,
        g: &GridData,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
    ) -> Result<TexFrame> {
        let v = self.volume_of(g, level)?;
        self.check_frame(frame)?;
        let a = axis.index();
        if index >= v.shape[a] {
            // a depth plane below a slab has no level 0; never a coarser level.
            if level == 0 && axis == Axis::Z && index < g.info.grid.shape[2] {
                return Err(StoreError::Absent(format!(
                    "level 0 of grid {} at k = {index} (the slab stops at k = {})",
                    g.info.n, v.shape[2]
                )));
            }
            return Err(StoreError::other(format!(
                "out of range: {axis:?} index {index} at level {level} (n = {})",
                v.shape[a]
            )));
        }
        let mut lo = [0; 3];
        let mut hi = v.shape;
        lo[a] = index;
        hi[a] = index + 1;
        self.codes(v, frame, lo, hi)
    }

    /// Level-L peak codes of a grid: the stored peak at its finest level (the slab's
    /// level-0 peak at level 0), coarser levels block-meaned from it with the pyramid's
    /// edge-replicated pair means, re-companded.
    ///
    /// The store has the peak at one level; coarser levels are derived here (from
    /// codes, so at code precision) for the engine's coarse resident volume.
    fn peak_of(&self, g: &GridData, l: usize) -> Result<TexFrame> {
        let finest = usize::from(g.info.volume_finest_level);
        if l == 0
            && finest > 0
            && let Some(p0) = &g.peak0
        {
            return self.codes(p0, 0, [0; 3], p0.shape);
        }
        if l < finest {
            return Err(StoreError::Absent(format!(
                "peak level {l} of grid {} (the volume starts at level {finest})",
                g.info.n
            )));
        }
        if l >= g.info.levels.len() {
            return Err(StoreError::other(format!("out of range: level {l}")));
        }
        let comp = g.peak.companding;
        let mut shape = g.peak.shape;
        if l == finest {
            return self.codes(&g.peak, 0, [0; 3], shape);
        }
        let codes = g.peak.read_box(&self.map, 0, [0; 3], shape, &self.counters)?;
        let mut v: Vec<f64> = codes.iter().map(|&q| comp.decode_f64(q)).collect();
        for w in finest + 1..=l {
            let (prev, cur) = (g.info.levels[w - 1].factors, g.info.levels[w].factors);
            (v, shape) = block_mean(v, shape, std::array::from_fn(|a| cur[a] / prev[a]));
        }
        Ok(TexFrame {
            dims: shape,
            buf: TexBuf::Codes {
                data: v.iter().map(|&x| comp.encode_f64(x)).collect(),
                companding: comp,
            },
        })
    }

    fn vs_of(&self, g: &GridData, l: usize) -> Result<TexFrame> {
        if l >= g.info.levels.len() {
            return Err(StoreError::other(format!("out of range: level {l}")));
        }
        let path = paths::grids_material_vs_code(u32::from(g.info.n), l as u32);
        if !exists(&self.file, &path) {
            return Err(StoreError::Absent(format!(
                "Vs level {l} of grid {} (no material, or Vs starts at level {})",
                g.info.n, g.info.volume_finest_level
            )));
        }
        self.vs_codes(&path)
    }

    /// `/material/surface_vs_code` decoded, `[ni, nj, 1]` f16 Vs (m/s); `Absent` without
    /// material.
    fn surface_vs(&self) -> Result<TexFrame> {
        let code_path = paths::MATERIAL_VS_SURFACE_CODE;
        if !exists(&self.file, code_path) {
            return Err(StoreError::Absent("material (the store has no Vs codes)".into()));
        }
        self.vs_codes(code_path)
    }

    /// A Vs code dataset decoded to f16 Vs (m/s): `format.vs_decode` in f64, rounded
    /// to f32 then f16 (as the Python reader's float32 values cast to float16).
    fn vs_codes(&self, path: &str) -> Result<TexFrame> {
        let ds = dataset(&self.file, path)?;
        let lut = crate::vs_decode_lut(a(&ds, attrs::MIN)?, a(&ds, attrs::MAX)?);
        let (v, dims) = read_zstd_u8(&ds, &self.map, path, &lut)?;
        Ok(TexFrame { dims, buf: TexBuf::F16(v) })
    }
}

/// A whole 2-D or 3-D u8 zstd dataset without a chunk table (the Vs codes), each code
/// mapped through `lut`: libhdf5's chunk index gives each chunk's address and size, the
/// bytes come from the map and are zstd-decoded and predictor-undone on rayon (libhdf5 has
/// no zstd filter in this build). Returns the values and the shape padded to 3-D with
/// trailing 1s.
fn read_zstd_u8<T: Copy + Default>(
    ds: &hdf5::Dataset,
    map: &[u8],
    path: &str,
    lut: &[T],
) -> Result<(Vec<T>, [usize; 3])> {
    let codec =
        Codec::parse(&a_str(ds, attrs::CODEC)?).map_err(|e| invalid(format!("{path}: {e}")))?;
    let (shape, chunk) = (ds.shape(), ds.chunk().unwrap_or_else(|| ds.shape()));
    let pad = |v: &[usize]| std::array::from_fn::<usize, 3, _>(|a| v.get(a).copied().unwrap_or(1));
    let (s, c) = (pad(&shape), pad(&chunk));
    let chunks = chunks_from_map(
        ds,
        map,
        path,
        s,
        c,
        c.iter().product(),
        zstd::bulk::decompress,
        |bytes| codec.undo(bytes, c, [0; 3], c),
    )?;
    let mut out = vec![T::default(); s.iter().product()];
    for (o, bytes) in chunks {
        scatter(&mut out, s, c, o, &bytes, |q| lut[usize::from(q)]);
    }
    Ok((out, s))
}

/// Every chunk of a chunked dataset of extents `s`, chunks `c` (both padded to 3-D with
/// 1s), decoded on rayon from the map: libhdf5's chunk index gives each chunk's address
/// and size, `decode(stored, clen)` undoes the filter unless the chunk's filter mask says
/// it was stored raw, then `finish` runs on the `clen` decoded bytes. Returns each chunk's
/// offset (padded with 0s) and its bytes.
#[expect(clippy::too_many_arguments, reason = "private helper with two callers")]
fn chunks_from_map(
    ds: &hdf5::Dataset,
    map: &[u8],
    path: &str,
    s: [usize; 3],
    c: [usize; 3],
    clen: usize,
    decode: impl Fn(&[u8], usize) -> std::io::Result<Vec<u8>> + Sync,
    finish: impl Fn(&mut [u8]) + Sync,
) -> Result<Vec<([usize; 3], Vec<u8>)>> {
    use rayon::prelude::*;
    let n_chunks: usize = (0..3).map(|a| s[a].div_ceil(c[a])).product();
    let infos: Vec<_> = (0..n_chunks)
        .map(|i| ds.chunk_info(i).ok_or_else(|| invalid(format!("{path}: no chunk {i}"))))
        .collect::<Result<_>>()?;
    infos
        .par_iter()
        .enumerate()
        .map(|(index, info)| {
            let (addr, size) = (info.addr as usize, info.size as usize);
            let src = map
                .get(addr..addr.saturating_add(size))
                .ok_or_else(|| invalid(format!("{path}: chunk {index} outside the file")))?;
            let mut bytes = if info.filter_mask & 1 == 0 {
                decode(src, clen).map_err(|e| {
                    StoreError::other(format!("decode failed: {path} chunk {index}: {e}"))
                })?
            } else {
                src.to_vec()
            };
            if bytes.len() != clen {
                return Err(StoreError::other(format!(
                    "decode failed: {path} chunk {index}: {} bytes",
                    bytes.len()
                )));
            }
            finish(&mut bytes);
            let o = std::array::from_fn(|a| info.offset.get(a).map_or(0, |&x| x as usize));
            Ok((o, bytes))
        })
        .collect()
}

/// Copies a decoded chunk `chunk` (extents `c`) at offset `o` into `out` (extents `s`)
/// through `f`, dropping what lies past the edge.
fn scatter<U: Copy, T>(
    out: &mut [T],
    s: [usize; 3],
    c: [usize; 3],
    o: [usize; 3],
    chunk: &[U],
    f: impl Fn(U) -> T,
) {
    let nk = c[2].min(s[2].saturating_sub(o[2]));
    for i in 0..c[0].min(s[0].saturating_sub(o[0])) {
        for j in 0..c[1].min(s[1].saturating_sub(o[1])) {
            let from = (i * c[1] + j) * c[2];
            let to = ((o[0] + i) * s[1] + o[1] + j) * s[2] + o[2];
            for (d, &v) in out[to..to + nk].iter_mut().zip(&chunk[from..from + nk]) {
                *d = f(v);
            }
        }
    }
}

/// An f32 dataset whose only filter is deflate, inflated chunk by chunk on rayon
/// from the memory map (libhdf5 inflates serially: 94 ms for a 3261 × 1541 relief grid).
/// Anything else (contiguous, other filters, other dtypes) goes through libhdf5.
fn read_f32_parallel(file: &hdf5::File, path: &str, map: &[u8]) -> Result<Vec<f32>> {
    use std::io::Read;
    const DEFLATE: i32 = 1;
    let ds = dataset(file, path)?;
    let shape = ds.shape();
    let filters: Vec<i32> = ds.filters().iter().map(|f| f.id()).collect();
    let little_f32 = matches!(
        ds.dtype().and_then(|t| t.to_descriptor()),
        Ok(hdf5::types::TypeDescriptor::Float(hdf5::types::FloatSize::U4))
    ) && cfg!(target_endian = "little");
    let chunk = match ds.chunk() {
        Some(c) if shape.len() == 2 && c.len() == 2 && filters == [DEFLATE] && little_f32 => c,
        _ => return read::<f32>(file, path),
    };
    let (s, c) = ([shape[0], shape[1], 1], [chunk[0], chunk[1], 1]);
    let inflate = |src: &[u8], clen: usize| {
        let mut bytes = Vec::with_capacity(clen);
        flate2::read::ZlibDecoder::new(src).read_to_end(&mut bytes)?;
        Ok(bytes)
    };
    let chunks = chunks_from_map(&ds, map, path, s, c, c[0] * c[1] * 4, inflate, |_| {})?;
    let mut out = vec![0f32; s[0] * s[1]];
    for (o, bytes) in chunks {
        scatter(&mut out, s, c, o, bytes.as_chunks::<4>().0, f32::from_le_bytes);
    }
    Ok(out)
}

/// Mean of index pairs along `axis`, the last odd one paired with itself (edge
/// replication), as prepare's pyramid.
pub(crate) fn pair_mean(v: &[f64], shape: [usize; 3], axis: usize) -> (Vec<f64>, [usize; 3]) {
    let mut out_shape = shape;
    out_shape[axis] = shape[axis].div_ceil(2);
    let [_, nj, nk] = shape;
    let [oi, oj, ok] = out_shape;
    let mut out = Vec::with_capacity(oi * oj * ok);
    for i in 0..oi {
        for j in 0..oj {
            for k in 0..ok {
                let mut a = [i, j, k];
                let mut b = [i, j, k];
                a[axis] *= 2;
                b[axis] = (2 * b[axis] + 1).min(shape[axis] - 1);
                let at = |n: [usize; 3]| v[(n[0] * nj + n[1]) * nk + n[2]];
                out.push((at(a) + at(b)) / 2.0);
            }
        }
    }
    (out, out_shape)
}

/// The block mean over cumulative per-axis `factors` (powers of two): successive pair
/// means along each axis, one per halving (`ssi_store.block_mean` generalised).
pub(crate) fn block_mean(
    v: Vec<f64>,
    shape: [usize; 3],
    factors: [u32; 3],
) -> (Vec<f64>, [usize; 3]) {
    let (mut v, mut shape) = (v, shape);
    for (axis, f) in factors.into_iter().enumerate() {
        debug_assert!(f.is_power_of_two());
        for _ in 0..f.trailing_zeros() {
            (v, shape) = pair_mean(&v, shape, axis);
        }
    }
    (v, shape)
}

/// Rupture products (`None` without `/rupture`), segments in file creation order.
fn read_rupture(file: &hdf5::File) -> Result<Option<RuptureData>> {
    let group_path = groups::RUPTURE;
    if !exists(file, group_path) {
        return Ok(None);
    }
    let g = file.group(group_path).map_err(h5e(group_path))?;
    let seg_path = groups::RUPTURE_SEGMENTS;
    let seg_group = file.group(seg_path).map_err(|_| invalid(format!("missing {seg_path}")))?;
    let names_in_order = seg_group
        .member_names_by(hdf5::IndexType::CreationOrder, hdf5::IterationOrder::Increasing)
        .or_else(|_| seg_group.member_names())
        .map_err(h5e(seg_path))?;
    let mut segments = Vec::new();
    for name in names_in_order {
        let n = name.as_str();
        let iso_level = paths::isochrone_level_s(n);
        let isochrones = if exists(file, &iso_level) {
            Isochrones {
                level_s: read::<f64>(file, &iso_level)?,
                polylines: read_rows::<f32, 3>(file, &paths::isochrone_polylines(n))?,
                offsets: read::<u32>(file, &paths::isochrone_offsets(n))?,
            }
        } else {
            Isochrones::default()
        };
        segments.push(RuptureSegment {
            name: name.clone(),
            quad_vertices_km: read_rows::<f32, 3>(file, &paths::segment_quad_vertices_km(n))?,
            triangles: read_rows::<u32, 3>(file, &paths::segment_triangles(n))?,
            cell_ij: read_rows::<u32, 2>(file, &paths::segment_cell_ij(n))?,
            slip_m: read::<f32>(file, &paths::segment_slip_m(n))?,
            final_slip_m: read::<f32>(file, &paths::segment_final_slip_m(n))?,
            onset_s: read::<f32>(file, &paths::segment_onset_s(n))?,
            isochrones,
        });
    }
    Ok(Some(RuptureData {
        segments,
        slip_time_s: read::<f64>(file, paths::RUPTURE_SLIP_TIME_S)?,
        slip_max_m: a(&g, attrs::SLIP_MAX_M)?,
        hypocentre_km: a_arr::<3>(&g, attrs::HYPOCENTRE_WORLD_KM)?,
        hypocentre_segment: a_str(&g, attrs::HYPOCENTRE_SEGMENT)?,
        m0_generator_nm: a(&g, attrs::M0_GENERATOR_NM)?,
        m0_sw4_nm: a(&g, attrs::M0_SW4_NM)?,
        pulse_dt_s: a(&g, attrs::PULSE_DT_S)?,
        crs_wkt: a_str(&g, attrs::CRS_WKT)?,
        moment_time_s: read::<f64>(file, paths::MOMENT_RATE_TIME_S)?,
        moment_rate: read::<f64>(file, paths::MOMENT_RATE)?,
    }))
}

impl Hdf5Store {
    /// The free surface of one frame at a level of the surface pyramid (`/surface{L}/mag`),
    /// `[ni_L, nj_L, 1]`, or its `crop`.
    pub fn read_surface(
        &self,
        frame: usize,
        level: u8,
        crop: Option<crate::Crop>,
    ) -> Result<TexFrame> {
        let l = self.level(level)?;
        self.check_frame(frame)?;
        let s = &self.surface[l];
        let Some(crop) = crop else { return self.codes(s, frame, [0; 3], s.shape) };
        let (lo, hi) = crate::crop_box(Axis::Z, crop, s.shape);
        if (0..3).any(|a| hi[a] <= lo[a]) {
            return Err(StoreError::other(format!("out of range: empty crop {crop:?}")));
        }
        self.codes(s, frame, lo, hi)
    }

    /// Whole volume frame of one level of grid `grid`, `[i][j][k]` order.
    pub fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> Result<TexFrame> {
        let g = self.grid_data(grid)?;
        let v = self.volume_of(g, level)?;
        self.check_frame(frame)?;
        self.codes(v, frame, [0; 3], v.shape)
    }

    /// One axis plane of a level of grid `grid` (slab of thickness 1; `index` is a
    /// level-`level` index of that grid), in the `[i][j][k]` layout with the fixed axis of
    /// extent 1. Level 0 outside a slab (a depth plane at k >= `level0_nk`) is `Absent`,
    /// never a coarser level. With `crop`, only the plane's in-plane lateral ranges (k is
    /// always whole), with the cropped extents.
    pub fn read_grid_plane(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
        crop: Option<crate::Crop>,
    ) -> Result<TexFrame> {
        let g = self.grid_data(grid)?;
        let Some(crop) = crop else { return self.plane_of(g, axis, index, frame, level) };
        let v = self.volume_of(g, level)?;
        if index >= v.shape[axis.index()] {
            // The whole-plane read gives the right error.
            return self.plane_of(g, axis, index, frame, level);
        }
        self.check_frame(frame)?;
        let (mut lo, mut hi) = crate::crop_box(axis, crop, v.shape);
        lo[axis.index()] = index;
        hi[axis.index()] = index + 1;
        if (0..3).any(|a| hi[a] <= lo[a]) {
            return Err(StoreError::other(format!("out of range: empty crop {crop:?}")));
        }
        self.codes(v, frame, lo, hi)
    }

    /// A static volume of grid `grid` at a level: peak mag (codes), Vs (f16), surface Vs
    /// (f16, grid 0).
    pub fn read_grid_static(&self, grid: u8, what: StaticField, level: u8) -> Result<TexFrame> {
        let g = self.grid_data(grid)?;
        let l = usize::from(level);
        match what {
            StaticField::PeakMag => self.peak_of(g, l),
            StaticField::Vs => self.vs_of(g, l),
            StaticField::SurfaceVs if g.info.n == 0 => self.surface_vs(),
            StaticField::SurfaceVs => Err(StoreError::Absent("surface Vs below grid 0".into())),
        }
    }

    /// The lateral (i, j) chunk extents of grid `grid`'s level-`level` volume (`surface`:
    /// of the surface pyramid, grid 0), so the engine can ask for chunk-aligned crops.
    pub fn lateral_chunk(&self, grid: u8, level: u8, surface: bool) -> Option<[usize; 2]> {
        let c = if surface {
            self.surface.get(usize::from(level))?
        } else {
            self.grids.get(usize::from(grid))?.vol.get(usize::from(level))?.as_ref()?
        };
        Some([c.chunk[0], c.chunk[1]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_path_literals_in_sources() {
        // No hand-written dataset paths in this crate's sources.
        for (name, src) in [
            ("lib.rs", include_str!("lib.rs")),
            ("h5.rs", include_str!("h5.rs")),
            ("raw.rs", include_str!("raw.rs")),
            ("codec/mod.rs", include_str!("codec/mod.rs")),
        ] {
            for (n, line) in src.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                assert!(
                    !code.contains(&['"', '/'].iter().collect::<String>()),
                    "{name}:{}: {line}",
                    n + 1
                );
            }
        }
    }

    #[test]
    fn pair_mean_replicates_the_edge() {
        let v: Vec<f64> = (0..5).map(f64::from).collect();
        let (m, s) = pair_mean(&v, [1, 1, 5], 2);
        assert_eq!(s, [1, 1, 3]);
        assert_eq!(m, vec![0.5, 2.5, 4.0]);
    }
}
