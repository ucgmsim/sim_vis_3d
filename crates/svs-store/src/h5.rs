//! [`Hdf5Store`]: the native reader of format-2 `*.svs.h5` stores (§4.3.2 as revised by
//! §23, §24.4, §26, §27, §29). libhdf5 (hdf5-metno) reads attributes and the small static
//! datasets (time, LUTs, material, rupture, chunk tables) at open; coded wavefield chunks
//! never go through libhdf5's filter pipeline: the file is memory-mapped read-only and
//! [`crate::raw`] reads, zstd-decodes and assembles only the chunks a request intersects,
//! on rayon.
//!
//! Every dataset path comes from `svs_schema::paths` (or is derived from its templates);
//! attribute names are in [`names`], checked against the schema by a test.
//!
//! Owner: WP-R2.

use crate::codec::Codec;
use crate::raw::{ChunkId, Coded, Counters, IoStats};
use crate::{
    Companding, CostEstimate, Result, SceneStore, StaticField, StoreError, StoreMeta, TexBuf,
    TexFrame,
};
use hdf5::types::{IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;
use svs_core::{
    Axis, DisplayDefaults, DisplayKind, Isochrones, LevelInfo, Lut, LutName, Luts, MomentCurve,
    NodeGrid, RuptureData, RuptureSegment, Sw4Georef,
};
use svs_schema::{Field, keys, paths};

/// Attribute names and enumerated attribute values used by the reader. Each is checked
/// against `svs_schema` by `names_are_in_schema`.
pub(crate) mod names {
    pub const FORMAT_VERSION: &str = "format_version";
    pub const SSI_HEADER_SHA256: &str = "ssi_header_sha256";
    pub const H_M: &str = "h_m";
    pub const ORIGIN_M: &str = "origin_m";
    pub const SHAPE: &str = "shape";
    pub const LEVELS: &str = "levels";
    pub const AZIMUTH_DEG: &str = "azimuth_deg";
    pub const LON_LAT_ORIGIN: &str = "lon_lat_origin";
    pub const PROJECTION: &str = "projection";
    pub const CURVILINEAR: &str = "curvilinear";
    pub const F_MAX_HZ: &str = "f_max_hz";
    /// Optional root attribute (§31); absent means 0.
    pub const VOLUME_FINEST_LEVEL: &str = "volume_finest_level";
    #[cfg(test)]
    pub const ROOT: [&str; 11] = [
        FORMAT_VERSION,
        SSI_HEADER_SHA256,
        H_M,
        ORIGIN_M,
        SHAPE,
        LEVELS,
        AZIMUTH_DEG,
        LON_LAT_ORIGIN,
        PROJECTION,
        CURVILINEAR,
        F_MAX_HZ,
    ];

    pub const CODEC: &str = "codec";
    pub const COMPANDING: &str = "companding";
    pub const VREF: &str = "vref";
    pub const VCLIP: &str = "vclip";
    pub const DECADES: &str = "decades";
    pub const BITS: &str = "bits";
    pub const PREDICTOR: &str = "predictor";
    /// §34: optional code quantisation step of a coded dataset (absent: 1).
    pub const CODE_STEP: &str = "code_step";
    pub const FACTORS: &str = "factors";
    #[cfg(test)]
    pub const CODED: [&str; 8] =
        [CODEC, COMPANDING, VREF, VCLIP, DECADES, BITS, PREDICTOR, FACTORS];

    /// The one companding of format 2 (`format.COMPANDING_LOG`).
    pub const COMPANDING_LOG: &str = "log";
    /// `format.PREDICTOR_K_DIFFERENCE`.
    #[cfg(test)]
    pub const PREDICTOR_K_DIFFERENCE: &str = crate::codec::PREDICTOR_K_DIFFERENCE;
    /// `format.PREDICTOR_NONE`.
    #[cfg(test)]
    pub const PREDICTOR_NONE: &str = crate::codec::PREDICTOR_NONE;
    /// `format.PREDICTOR_CODEC` (§34).
    #[cfg(test)]
    pub const PREDICTOR_CODEC: &str = crate::codec::PREDICTOR_CODEC;

    pub const VS: &str = "vs";
    pub const VP: &str = "vp";
    pub const P1: &str = "p1";
    pub const P99: &str = "p99";
    pub const MAX: &str = "max";
    pub const MIN: &str = "min";
    /// Attribute of the Vs code datasets (§31): Vp's maximum (m/s).
    pub const VP_MAX: &str = "vp_max";

    pub const CRS_WKT: &str = "crs_wkt";
    pub const HYPOCENTRE_WORLD_KM: &str = "hypocentre_world_km";
    pub const HYPOCENTRE_SEGMENT: &str = "hypocentre_segment";
    pub const M0_GENERATOR_NM: &str = "m0_generator_nm";
    pub const M0_SW4_NM: &str = "m0_sw4_nm";
    pub const PULSE_DT_S: &str = "pulse_dt_s";
    pub const SLIP_MAX_M: &str = "slip_max_m";
    #[cfg(test)]
    pub const RUPTURE: [&str; 7] = [
        CRS_WKT,
        HYPOCENTRE_WORLD_KM,
        HYPOCENTRE_SEGMENT,
        M0_GENERATOR_NM,
        M0_SW4_NM,
        PULSE_DT_S,
        SLIP_MAX_M,
    ];
}

/// The schema's `layout` JSON, one field by key path (compact generated JSON, so a key
/// search suffices; svs-store does not depend on serde_json).
fn layout_field(path: &[&str]) -> Option<&'static str> {
    let mut rest = svs_schema::LAYOUT_JSON;
    for key in path {
        let pat = format!("\"{key}\":");
        rest = &rest[rest.find(&pat)? + pat.len()..];
    }
    let rest = rest.trim_start();
    Some(match rest.strip_prefix('"') {
        Some(s) => &s[..s.find('"')?],
        None => &rest[..rest.find([',', '}', ']'])?],
    })
}

/// Prefix of chunk tables (`/index`).
fn chunk_table_prefix() -> &'static str {
    static P: OnceLock<&'static str> = OnceLock::new();
    P.get_or_init(|| layout_field(&["chunk_table", "prefix"]).unwrap_or_default())
}

/// HDF5 filter id of zstd (32015).
fn zstd_filter_id() -> Option<i32> {
    layout_field(&["codecs", "zstd", "filter_id"])?.parse().ok()
}

/// The parent group of a path template (`/rupture/slip_time_s` → `/rupture`).
fn parent(template: &str) -> &str {
    &template[..template.rfind('/').unwrap_or(0)]
}

/// The group holding one `{segment}` child per rupture segment of a template.
fn per_segment_group(template: &str) -> &str {
    let end = template.find("{segment}").unwrap_or(template.len());
    template[..end].trim_end_matches('/')
}

fn h5e(ctx: &str) -> impl FnOnce(hdf5::Error) -> StoreError + '_ {
    move |e| StoreError::Hdf5(format!("{ctx}: {e}"))
}

fn invalid(msg: impl Into<String>) -> StoreError {
    StoreError::Invalid(msg.into())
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

fn attr(loc: &hdf5::Location, owner: &str, name: &str) -> Result<hdf5::Attribute> {
    loc.attr(name).map_err(|_| invalid(format!("{owner}: missing attribute {name:?}")))
}

fn attr_f64(loc: &hdf5::Location, owner: &str, name: &str) -> Result<f64> {
    attr(loc, owner, name)?
        .read_scalar::<f64>()
        .map_err(|e| invalid(format!("{owner}: attribute {name:?} is not a number: {e}")))
}

fn attr_i64(loc: &hdf5::Location, owner: &str, name: &str) -> Result<i64> {
    attr(loc, owner, name)?
        .read_scalar::<i64>()
        .map_err(|e| invalid(format!("{owner}: attribute {name:?} is not an integer: {e}")))
}

fn attr_f64s<const N: usize>(loc: &hdf5::Location, owner: &str, name: &str) -> Result<[f64; N]> {
    let v = attr(loc, owner, name)?
        .read_raw::<f64>()
        .map_err(|e| invalid(format!("{owner}: attribute {name:?}: {e}")))?;
    v.try_into().map_err(|v: Vec<f64>| {
        invalid(format!("{owner}: attribute {name:?} has {} values, expected {N}", v.len()))
    })
}

fn attr_str(loc: &hdf5::Location, owner: &str, name: &str) -> Result<String> {
    let a = attr(loc, owner, name)?;
    if let Ok(s) = a.read_scalar::<VarLenUnicode>() {
        return Ok(s.as_str().to_owned());
    }
    a.read_scalar::<VarLenAscii>()
        .map(|s| s.as_str().to_owned())
        .map_err(|e| invalid(format!("{owner}: attribute {name:?} is not a string: {e}")))
}

fn attr_bool(loc: &hdf5::Location, owner: &str, name: &str) -> Result<bool> {
    let a = attr(loc, owner, name)?;
    // h5py writes numpy bools as an HDF5 enum of i8 {FALSE, TRUE}.
    if let Ok(b) = a.read_scalar::<bool>() {
        return Ok(b);
    }
    a.read_scalar::<i64>()
        .map(|v| v != 0)
        .map_err(|e| invalid(format!("{owner}: attribute {name:?} is not a bool: {e}")))
}

fn dataset(file: &hdf5::File, path: &str) -> Result<hdf5::Dataset> {
    file.dataset(path).map_err(|_| invalid(format!("missing dataset {path}")))
}

fn check_dtype(ds: &hdf5::Dataset, path: &str, want: TypeDescriptor) -> Result<()> {
    let got = ds.dtype().and_then(|t| t.to_descriptor()).map_err(h5e(path))?;
    if got != want {
        return Err(invalid(format!("{path}: dtype {got}, expected {want}")));
    }
    Ok(())
}

/// A whole dataset with its shape.
fn read_all<T: hdf5::H5Type>(file: &hdf5::File, path: &str) -> Result<(Vec<T>, Vec<usize>)> {
    let ds = dataset(file, path)?;
    let shape = ds.shape();
    let v = ds.read_raw::<T>().map_err(h5e(path))?;
    Ok((v, shape))
}

/// A whole dataset whose shape must be `(n, M)` (M = 0: 1-D), as rows.
fn read_rows<T: hdf5::H5Type + Copy + Default, const M: usize>(
    file: &hdf5::File,
    path: &str,
) -> Result<Vec<[T; M]>> {
    let (v, shape) = read_all::<T>(file, path)?;
    if shape.len() != 2 || shape[1] != M {
        return Err(invalid(format!("{path}: shape {shape:?}, expected (n, {M})")));
    }
    Ok(v.as_chunks::<M>().0.to_vec())
}

fn read_1d<T: hdf5::H5Type>(file: &hdf5::File, path: &str) -> Result<Vec<T>> {
    let (v, shape) = read_all::<T>(file, path)?;
    if shape.len() != 1 {
        return Err(invalid(format!("{path}: shape {shape:?}, expected 1-D")));
    }
    Ok(v)
}

thread_local! {
    /// WP-L1: time spent loading and checking chunk tables in the current `open`.
    static TABLE_TIME: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// WP-L1: where [`Hdf5Store::open`] spent its time (ms).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpenTimings {
    /// libhdf5 open, attributes, small datasets (everything not listed below).
    pub hdf5_ms: f64,
    /// Chunk tables: reading and bounds-checking.
    pub chunk_tables_ms: f64,
    /// Rupture datasets.
    pub rupture_ms: f64,
    /// Relief: elevation read and pyramid.
    pub topography_ms: f64,
    /// `/context`.
    pub context_ms: f64,
    /// Memory map and decode-cost calibration (one coarsest-level decode).
    pub calibrate_ms: f64,
    /// The whole open.
    pub total_ms: f64,
}

/// Opens a coded dataset and its chunk table, checking dtype, rank, chunking, filter,
/// codec, predictor and companding, and every table row against the file length.
fn load_coded(
    file: &hdf5::File,
    path: &str,
    timed: bool,
    nt: usize,
    file_len: u64,
) -> Result<Coded> {
    let ds = dataset(file, path)?;
    check_dtype(&ds, path, TypeDescriptor::Unsigned(IntSize::U1))?;
    let shape = ds.shape();
    let chunk = ds.chunk().ok_or_else(|| invalid(format!("{path}: not chunked")))?;
    let t = usize::from(timed);
    if !(shape.len() == t + 2 || shape.len() == t + 3) || chunk.len() != shape.len() {
        return Err(invalid(format!("{path}: shape {shape:?} / chunks {chunk:?} of wrong rank")));
    }
    if timed && (shape[0] != nt || chunk[0] != 1) {
        return Err(invalid(format!(
            "{path}: shape {shape:?} / chunks {chunk:?}, expected {nt} frames in chunks of 1"
        )));
    }
    let mut s = [1usize; 3];
    let mut c = [1usize; 3];
    for (a, (&n, &k)) in shape[t..].iter().zip(&chunk[t..]).enumerate() {
        s[a] = n;
        c[a] = k;
    }
    if s.contains(&0) || c.contains(&0) {
        return Err(invalid(format!("{path}: empty shape {shape:?} or chunks {chunk:?}")));
    }
    let filters: Vec<i32> = ds.filters().iter().map(|f| f.id()).collect();
    if filters.len() != 1 || Some(filters[0]) != zstd_filter_id() {
        return Err(invalid(format!(
            "{path}: filter pipeline {filters:?}, expected the single zstd filter {:?}",
            zstd_filter_id()
        )));
    }
    let codec = Codec::parse(&attr_str(&ds, path, names::CODEC)?)
        .map_err(|e| invalid(format!("{path}: {e}")))?;
    let predictor = attr_str(&ds, path, names::PREDICTOR)?;
    if predictor != codec.predictor() || (codec.needs_k() && shape.len() == t + 2) {
        return Err(invalid(format!(
            "{path}: codec {codec:?} with predictor {predictor:?} on a {}-D dataset",
            shape.len() - t
        )));
    }
    // §34: optional; absent means 1.
    let step =
        if has_attr(&ds, names::CODE_STEP) { attr_i64(&ds, path, names::CODE_STEP)? } else { 1 };
    let code_table = crate::codec::code_table(step).map_err(|e| invalid(format!("{path}: {e}")))?;
    let comp = attr_str(&ds, path, names::COMPANDING)?;
    if comp != names::COMPANDING_LOG {
        return Err(invalid(format!("{path}: companding {comp:?}, expected log")));
    }
    // Non-integer since the noise-aware floor (§30.3); older stores wrote an integer.
    let decades = attr_f64(&ds, path, names::DECADES)
        .or_else(|_| attr_i64(&ds, path, names::DECADES).map(|d| d as f64))?;
    let bits = u32::try_from(attr_i64(&ds, path, names::BITS)?)
        .map_err(|_| invalid(format!("{path}: bad bits")))?;
    let companding = Companding::new(
        attr_f64(&ds, path, names::VREF)?,
        attr_f64(&ds, path, names::VCLIP)?,
        decades,
        bits,
    )
    .map_err(|e| invalid(format!("{path}: companding: {e}")))?;
    if bits != 8 {
        return Err(invalid(format!("{path}: {bits}-bit codes; the store holds u1")));
    }

    let table_t0 = std::time::Instant::now();
    let tpath = format!("{}{path}", chunk_table_prefix());
    let tds = file
        .dataset(&tpath)
        .map_err(|_| invalid(format!("{path}: missing chunk table {tpath}")))?;
    check_dtype(&tds, &tpath, TypeDescriptor::Unsigned(IntSize::U8))?;
    let grid: [usize; 3] = std::array::from_fn(|a| s[a].div_ceil(c[a]));
    let frames = if timed { nt } else { 1 };
    let cpf: usize = grid.iter().product();
    if tds.shape() != [frames, cpf, 2] {
        return Err(invalid(format!(
            "{tpath}: shape {:?}, expected [{frames}, {cpf}, 2]",
            tds.shape()
        )));
    }
    // WP-L1: a contiguous little-endian table inside the file is read from the map on use.
    let bytes = (frames * cpf * 16) as u64;
    let mapped = tds.offset().filter(|&o| {
        !tds.is_chunked()
            && cfg!(target_endian = "little")
            && tds.dtype().is_ok_and(|t| t.byte_order() == hdf5::datatype::ByteOrder::LittleEndian)
            && tds.storage_size() == bytes
            && o.checked_add(bytes).is_some_and(|e| e <= file_len)
    });
    let table = match mapped {
        Some(offset) => crate::raw::Table::Mapped { offset: offset as usize },
        None => crate::raw::Table::Owned(tds.read_raw::<u64>().map_err(h5e(&tpath))?),
    };
    let coded = Coded {
        path: path.to_owned(),
        timed,
        nt: frames,
        shape: s,
        chunk: c,
        grid,
        codec,
        code_table,
        companding,
        table,
    };
    coded.validate_table(file_len)?;
    TABLE_TIME.with(|t| t.set(t.get() + table_t0.elapsed()));
    Ok(coded)
}

/// WP-MG2: one grid's coded datasets: the root ones of a format-2 store, or
/// `/grids/{n}/…` of a format-3 store (DESIGN.md §32).
struct GridData {
    /// `Some(n)` for `/grids/{n}` paths, `None` for the root (format 2).
    group: Option<u32>,
    info: svs_core::GridInfo,
    /// `vol{L}/mag`, level order; `None` below `volume_finest_level` except a slab's
    /// level 0 (k extent `level0_nk`).
    vol: Vec<Option<Coded>>,
    /// `peak/mag` (at `volume_finest_level`).
    peak: Coded,
    /// `peak/mag_level0` of a slab.
    peak0: Option<Coded>,
    costs: Vec<CostEstimate>,
}

impl GridData {
    fn volume_path(&self, level: u32) -> String {
        match self.group {
            Some(n) => paths::grids_volume(n, level, Field::Mag),
            None => paths::volume(level, Field::Mag),
        }
    }

    fn vs_code_path(&self, level: u32) -> String {
        match self.group {
            Some(n) => paths::grids_material_vs_code(n, level),
            None => paths::material_vs_code(level),
        }
    }

    fn finest(&self) -> u8 {
        self.info.volume_finest_level
    }
}

/// Attribute names of the multi-grid layout (§32), checked against the schema.
pub(crate) mod grid_names {
    pub const GRID_COUNT: &str = "grid_count";
    pub const LEVEL0_NK: &str = "level0_nk";
    pub const DEPTH_TOP_M: &str = "depth_top_m";
    pub const DEPTH_BOTTOM_M: &str = "depth_bottom_m";
    pub const Z_FIRST_M: &str = "z_first_m";
}

/// Whether `loc` has attribute `name`.
fn has_attr(loc: &hdf5::Location, name: &str) -> bool {
    loc.attr_names().map(|n| n.iter().any(|a| a == name)).unwrap_or(false)
}

/// Inputs of [`load_grid`] that differ between the root grid and a `/grids/{n}` group.
struct GridSpec {
    group: Option<u32>,
    grid: NodeGrid,
    n_levels: u32,
    finest: u32,
    level0_nk: usize,
    curvilinear: bool,
    depth_top_bottom: Option<[f64; 2]>,
    /// (fi, fj) per level from the surface pyramid (grid 0 only).
    surface_ij: Option<Vec<[u32; 2]>>,
}

/// Loads one grid's coded datasets and describes it (§31, §32.3).
fn load_grid(file: &hdf5::File, spec: GridSpec, nt: usize, file_len: u64) -> Result<GridData> {
    let GridSpec { group, grid, n_levels, finest, level0_nk, curvilinear, .. } = spec;
    let mut gd = GridData {
        group,
        info: svs_core::GridInfo::single(grid, Vec::new(), finest as u8, level0_nk, None, false),
        vol: Vec::new(),
        // Placeholder replaced below (Coded has no Default).
        peak: load_coded(
            file,
            &match group {
                Some(n) => paths::grids_peak(n, Field::Mag),
                None => paths::peak(Field::Mag),
            },
            false,
            1,
            file_len,
        )?,
        peak0: None,
        costs: Vec::new(),
    };
    let factors_of = |path: &str| -> Result<[u32; 3]> {
        let ds = dataset(file, path)?;
        let f = attr_f64s::<3>(&ds, path, names::FACTORS)?;
        if f.iter().any(|&x| !(x >= 1.0 && x.fract() == 0.0)) {
            return Err(invalid(format!("{path}: bad factors {f:?}")));
        }
        Ok(f.map(|x| x as u32))
    };
    // Below the finest volume level an axis halves at every level until it stops
    // (§27.1): f_L = min(2^L, f_N) (fi, fj from the surface pyramid for grid 0).
    let f_finest = factors_of(&gd.volume_path(finest))?;
    let mut levels = Vec::new();
    for l in 0..n_levels {
        let vpath = gd.volume_path(l);
        let slab = l == 0 && level0_nk > 0 && exists(file, &vpath);
        let (v, f) = if l >= finest || slab {
            (Some(load_coded(file, &vpath, true, nt, file_len)?), factors_of(&vpath)?)
        } else {
            let fk = (1u32 << l).min(f_finest[2]);
            let [fi, fj] = match &spec.surface_ij {
                Some(s) => s[l as usize],
                None => [(1u32 << l).min(f_finest[0]), (1u32 << l).min(f_finest[1])],
            };
            (None, [fi, fj, fk])
        };
        let info = LevelInfo::of(&grid, l as u8, f);
        // /vol0 of a `small` store or a slab stops above the slab depth (nkv_0 <= nk_0).
        if let Some(v) = &v
            && (v.shape[0] != info.shape[0]
                || v.shape[1] != info.shape[1]
                || v.shape[2] > info.shape[2])
        {
            return Err(invalid(format!(
                "{vpath}: shape {:?} does not match the level's {:?}",
                v.shape, info.shape
            )));
        }
        levels.push(info);
        gd.vol.push(v);
    }
    let peak_shape = levels[finest as usize].shape;
    if gd.peak.shape != peak_shape {
        return Err(invalid(format!("peak shape {:?} != {:?}", gd.peak.shape, peak_shape)));
    }
    let nkv0 = gd.vol[0].as_ref().map_or(0, |v| v.shape[2]);
    if finest > 0 && nkv0 > 0 {
        let p0 = match group {
            Some(n) => paths::grids_peak_level0(n, Field::Mag),
            None => paths::peak_level0(Field::Mag),
        };
        if exists(file, &p0) {
            gd.peak0 = Some(load_coded(file, &p0, false, 1, file_len)?);
        }
    }
    let nk = grid.shape[2];
    let layer_depth = match (group, curvilinear) {
        (Some(n), true) => Some(read_1d::<f32>(file, &paths::grids_layer_depth_m(n))?),
        (None, true) if exists(file, &paths::grid_layer_depth_m()) => {
            Some(read_1d::<f32>(file, &paths::grid_layer_depth_m())?)
        }
        _ => None,
    };
    if let Some(d) = &layer_depth
        && d.len() != nk
    {
        return Err(invalid(format!("grid {group:?}: {} layer depths for nk = {nk}", d.len())));
    }
    let mut info = svs_core::GridInfo::single(
        grid,
        levels,
        finest as u8,
        nkv0,
        layer_depth.map(|d| d.into_iter().map(f64::from).collect()),
        curvilinear,
    );
    if let Some(n) = group {
        info.n = n as u8;
        if curvilinear && n > 0 {
            let w = paths::grids_layer_weight(n);
            if exists(file, &w) {
                info.layer_weight = Some(read_1d::<f32>(file, &w)?);
            }
            // WP-MG3: the grid's own e (its first stored layer's elevation), against
            // which its w was fitted (DESIGN.md §32.5).
            let e = paths::grids_surface_elevation_m(n);
            if exists(file, &e) {
                let (values, shape) = read_all::<f32>(file, &e)?;
                if shape != [grid.shape[0], grid.shape[1]] {
                    return Err(invalid(format!(
                        "{e}: shape {shape:?}, expected the grid's (ni, nj)"
                    )));
                }
                info.surface_elevation_m = Some(values);
            }
        }
    }
    if let Some([top, bottom]) = spec.depth_top_bottom {
        info.depth_top_m = top;
        info.depth_bottom_m = bottom;
    }
    gd.info = info;
    Ok(gd)
}

/// An open scene store.
pub struct Hdf5Store {
    meta: StoreMeta,
    file: hdf5::File,
    map: memmap2::Mmap,
    /// WP-MG2: every grid's volume, peak and costs, top first (one for format 2).
    grids: Vec<GridData>,
    /// `/surface{L}/mag`, level order.
    surface: Vec<Coded>,
    /// `/peak/surface_mag`.
    surface_peak: Coded,
    rupture: Option<RuptureData>,
    /// WP-TOPO: the relief (curvilinear stores with `/grid` datasets).
    topography: Option<std::sync::Arc<svs_core::Topography>>,
    /// WP-CTX2: the `/context` group.
    context: Option<std::sync::Arc<svs_core::Context>>,
    counters: Counters,
    /// WP-L1: phases of the open.
    open_timings: OpenTimings,
}

/// WP-TOPO: `/grid/surface_elevation_m` `(ni, nj)`, `/grid/layer_depth_m` `(nk,)` and the
/// optional `/grid/layer_weight` `(nk,)` of a curvilinear store, as a [`Topography`]
/// (elevation pyramid built here, at open). `None` for flat stores or stores without the
/// `/grid` datasets.
///
/// [`Topography`]: svs_core::Topography
fn read_topography(
    file: &hdf5::File,
    meta: &StoreMeta,
    map: &[u8],
) -> Result<Option<std::sync::Arc<svs_core::Topography>>> {
    let (elevation_path, depth_path, weight_path) = (
        paths::grid_surface_elevation_m(),
        paths::grid_layer_depth_m(),
        paths::grid_layer_weight(),
    );
    let (elevation_p, depth_p, weight_p) =
        (elevation_path.as_str(), depth_path.as_str(), weight_path.as_str());
    if !meta.curvilinear || !exists(file, elevation_p) || !exists(file, depth_p) {
        return Ok(None);
    }
    let (elevation, shape) = read_f32_parallel(file, elevation_p, map)?;
    let [ni, nj, _] = meta.grid.shape;
    if shape != [ni, nj] {
        return Err(invalid(format!("{elevation_p}: shape {shape:?}, expected [{ni}, {nj}]")));
    }
    let depth = read_1d::<f32>(file, depth_p)?;
    let weight = if exists(file, weight_p) { Some(read_1d::<f32>(file, weight_p)?) } else { None };
    svs_core::Topography::new(meta.grid, elevation, depth, weight)
        .map(|t| Some(std::sync::Arc::new(t)))
        .map_err(invalid)
}

/// WP-CTX2: the `/context` group (`sim_vis_3d.store.format` `CONTEXT*`): places and the
/// line kinds present; `None` when the group is absent. Malformed offsets, names or
/// lengths are [`StoreError::Context`].
fn read_context(file: &hdf5::File) -> Result<Option<std::sync::Arc<svs_core::Context>>> {
    use svs_core::context::{self as cx, LineKind};
    // The group paths are the parents of the schema's place dataset paths.
    let xy_path = paths::place_xy_km();
    let places_group = xy_path.rsplit_once('/').map_or("", |p| p.0);
    let group_path = places_group.rsplit_once('/').map_or("", |p| p.0);
    if group_path.is_empty() || !exists(file, group_path) {
        return Ok(None);
    }
    let group = file.group(group_path).map_err(h5e(group_path))?;
    let mut ctx = svs_core::Context {
        sources_json: attr_str(&group, group_path, "sources").unwrap_or_default(),
        attribution: attr_str(&group, group_path, "attribution").unwrap_or_default(),
        ..Default::default()
    };
    let names = |offsets: String, utf8: String, n: usize| -> Result<Vec<String>> {
        if !exists(file, &offsets) || !exists(file, &utf8) {
            return Ok(Vec::new());
        }
        let (o, u) = (read_1d::<u32>(file, &offsets)?, read_1d::<u8>(file, &utf8)?);
        Ok(cx::split_names(&offsets, &o, &u, n)?)
    };
    if exists(file, &xy_path) {
        let xy = read_rows::<f32, 2>(file, &xy_path)?;
        let n = xy.len();
        let mut place_names = names(paths::place_name_offsets(), paths::place_name_utf8(), n)?;
        if place_names.is_empty() {
            place_names = vec![String::new(); n];
        }
        ctx.places = cx::places_from(
            &xy,
            &read_1d::<f32>(file, &paths::place_elevation_m())?,
            &read_1d::<u8>(file, &paths::place_kind())?,
            &read_1d::<u32>(file, &paths::place_rank())?,
            &read_1d::<u8>(file, &paths::place_source())?,
            place_names,
        )?;
    }
    for kind in LineKind::ALL {
        let k = kind.name();
        let vertices_path = paths::line_vertices_km(k);
        if !exists(file, &vertices_path) {
            continue;
        }
        let vertices = read_rows::<f32, 2>(file, &vertices_path)?;
        let offsets = read_1d::<u32>(file, &paths::line_offsets(k))?;
        let nf = offsets.len().saturating_sub(1);
        let closed = read_1d::<u8>(file, &paths::line_closed(k))?;
        let source_path = paths::line_source(k);
        let source = if exists(file, &source_path) {
            read_1d::<u8>(file, &source_path)?
        } else {
            vec![0; nf]
        };
        let line_names = names(paths::line_name_offsets(k), paths::line_name_utf8(k), nf)?;
        let base = vertices_path.rsplit_once('/').map_or("", |p| p.0);
        ctx.lines[kind.index()] =
            cx::lines_from(base, &vertices, &offsets, &closed, &source, line_names)?;
    }
    Ok(Some(std::sync::Arc::new(ctx)))
}

impl Hdf5Store {
    /// Opens a store: checks `format_version` against `svs_schema::FORMAT_VERSIONS`, reads
    /// the metadata, LUTs, material attributes and rupture, loads and bounds-checks every
    /// coded dataset's chunk table, memory-maps the file and calibrates the decode cost.
    pub fn open(path: &Path) -> Result<Self> {
        let open_t0 = std::time::Instant::now();
        TABLE_TIME.with(|t| t.set(std::time::Duration::ZERO));
        let shown = path.display().to_string();
        let io = |source| StoreError::Io { path: shown.clone(), source };
        let file_len = std::fs::metadata(path).map_err(io)?.len();
        let file = hdf5::File::open(path).map_err(h5e(&shown))?;
        let owner = shown.as_str();

        let found = attr_i64(&file, owner, names::FORMAT_VERSION)?;
        let accepted = svs_schema::FORMAT_VERSIONS;
        let found = u32::try_from(found).unwrap_or(u32::MAX);
        if !accepted.contains(&found) {
            return Err(StoreError::UnsupportedVersion { found, accepted });
        }

        let h_m = attr_f64(&file, owner, names::H_M)?;
        let origin_m = attr_f64s::<3>(&file, owner, names::ORIGIN_M)?;
        let shape_f = attr_f64s::<3>(&file, owner, names::SHAPE)?;
        let bad_h = h_m.is_nan() || h_m <= 0.0;
        if shape_f.iter().any(|&n| !(n >= 1.0 && n.fract() == 0.0)) || bad_h {
            return Err(invalid(format!("{owner}: bad shape {shape_f:?} or h_m {h_m}")));
        }
        let grid = NodeGrid::isotropic(h_m, origin_m, shape_f.map(|n| n as usize));
        let georef = Sw4Georef {
            azimuth_deg: attr_f64(&file, owner, names::AZIMUTH_DEG)?,
            lon_lat_origin: attr_f64s::<2>(&file, owner, names::LON_LAT_ORIGIN)?,
            projection: attr_str(&file, owner, names::PROJECTION)?,
        };
        let frame_times_s = read_1d::<f64>(&file, &paths::time_frame_s())?;
        let nt = frame_times_s.len();
        if nt == 0 {
            return Err(invalid(format!("{owner}: no frames")));
        }
        let n_levels = attr_i64(&file, owner, names::LEVELS)?;
        if !(1..=32).contains(&n_levels) {
            return Err(invalid(format!("{owner}: levels = {n_levels}")));
        }

        // §31: the volume (and its peak and Vs) may start at a coarser level than the
        // surface pyramid, which always starts at level 0.
        let has_finest = has_attr(&file, names::VOLUME_FINEST_LEVEL);
        let finest =
            if has_finest { attr_i64(&file, owner, names::VOLUME_FINEST_LEVEL)? } else { 0 };
        if !(0..n_levels).contains(&finest) {
            return Err(invalid(format!(
                "{owner}: volume_finest_level = {finest} (levels = {n_levels})"
            )));
        }
        let finest = finest as u32;
        let mut surface = Vec::new();
        let mut surface_ij = Vec::new();
        for l in 0..n_levels as u32 {
            let spath = paths::surface(l, Field::Mag);
            let s = load_coded(&file, &spath, true, nt, file_len)?;
            let ds = dataset(&file, &spath)?;
            let f = attr_f64s::<3>(&ds, &spath, names::FACTORS)?;
            let [fi, fj] = [f[0] as u32, f[1] as u32];
            let shape = [grid.shape[0].div_ceil(fi as usize), grid.shape[1].div_ceil(fj as usize)];
            if s.shape != [shape[0], shape[1], 1] {
                return Err(invalid(format!("{spath}: shape {:?} for level {l}", s.shape)));
            }
            surface.push(s);
            surface_ij.push([fi, fj]);
        }
        let surface_peak = load_coded(&file, &paths::surface_peak(Field::Mag), false, 1, file_len)?;
        if surface_peak.shape != [grid.shape[0], grid.shape[1], 1] {
            return Err(invalid(format!("surface peak shape {:?}", surface_peak.shape)));
        }

        // WP-MG2 (§32): one grid at the root (format 2, with an optional slab), or every
        // `/grids/{n}` group (format 3; grid 0's description is also the root's).
        let grid_count = if has_attr(&file, grid_names::GRID_COUNT) {
            attr_i64(&file, owner, grid_names::GRID_COUNT)?
        } else {
            0
        };
        let root_slab = if has_attr(&file, grid_names::LEVEL0_NK) {
            attr_i64(&file, owner, grid_names::LEVEL0_NK)?.max(0) as usize
        } else {
            0
        };
        let curvilinear = attr_bool(&file, owner, names::CURVILINEAR)?;
        let mut grids = Vec::new();
        if grid_count < 2 {
            let spec = GridSpec {
                group: None,
                grid,
                n_levels: n_levels as u32,
                finest,
                level0_nk: root_slab,
                curvilinear,
                depth_top_bottom: None,
                surface_ij: Some(surface_ij),
            };
            grids.push(load_grid(&file, spec, nt, file_len)?);
        } else {
            let mut k_offset = 0;
            for n in 0..grid_count as u32 {
                let gpath =
                    parent(parent(paths::GRIDS_VOLUME.template)).replace("{grid}", &n.to_string());
                let g = file.group(&gpath).map_err(|_| invalid(format!("missing {gpath}")))?;
                let o = gpath.as_str();
                let h = attr_f64(&g, o, names::H_M)?;
                let shape = attr_f64s::<3>(&g, o, names::SHAPE)?;
                if h.is_nan() || h <= 0.0 || shape.iter().any(|&v| !(v >= 1.0 && v.fract() == 0.0))
                {
                    return Err(invalid(format!("{o}: bad shape {shape:?} or h_m {h}")));
                }
                let ggrid = NodeGrid::isotropic(
                    h,
                    attr_f64s::<3>(&g, o, names::ORIGIN_M)?,
                    shape.map(|v| v as usize),
                );
                let gl = attr_i64(&g, o, names::LEVELS)?;
                let gf = attr_i64(&g, o, names::VOLUME_FINEST_LEVEL)?;
                if !(1..=32).contains(&gl) || !(0..gl).contains(&gf) {
                    return Err(invalid(format!("{o}: levels {gl}, volume_finest_level {gf}")));
                }
                let slab = if has_attr(&g, grid_names::LEVEL0_NK) {
                    attr_i64(&g, o, grid_names::LEVEL0_NK)?.max(0) as usize
                } else {
                    0
                };
                let spec = GridSpec {
                    group: Some(n),
                    grid: ggrid,
                    n_levels: gl as u32,
                    finest: gf as u32,
                    level0_nk: slab,
                    curvilinear: attr_bool(&g, o, names::CURVILINEAR)?,
                    depth_top_bottom: Some([
                        attr_f64(&g, o, grid_names::DEPTH_TOP_M)?,
                        attr_f64(&g, o, grid_names::DEPTH_BOTTOM_M)?,
                    ]),
                    surface_ij: (n == 0).then(|| surface_ij.clone()),
                };
                let mut gd = load_grid(&file, spec, nt, file_len)?;
                if !gd.info.curvilinear && has_attr(&g, grid_names::Z_FIRST_M) {
                    let z0 = attr_f64(&g, o, grid_names::Z_FIRST_M)?;
                    gd.info.layer_depth_m =
                        (0..ggrid.shape[2]).map(|k| z0 + k as f64 * h).collect();
                }
                gd.info.k_offset = k_offset;
                k_offset += ggrid.shape[2];
                grids.push(gd);
            }
            if grids[0].info.grid.shape != grid.shape
                || grids[0].info.levels.len() != n_levels as usize
            {
                return Err(invalid(format!("{owner}: grid 0 does not match the root attributes")));
            }
        }
        let levels = grids[0].info.levels.clone();

        // /stats: every attribute.
        let stats_path = parent(paths::FRAME_MAX.template);
        let stats_group =
            file.group(stats_path).map_err(|_| invalid(format!("missing {stats_path}")))?;
        let mut stats = BTreeMap::new();
        for name in stats_group.attr_names().map_err(h5e(stats_path))? {
            stats.insert(name.clone(), attr_f64(&stats_group, stats_path, &name)?);
        }

        // /display: vmax per kind, LUTs.
        let lut_group = parent(paths::LUT.template);
        let display_path = parent(lut_group);
        let display_group =
            file.group(display_path).map_err(|_| invalid(format!("missing {display_path}")))?;
        let mut display = DisplayDefaults::default();
        for &kind in DisplayKind::ALL {
            let v = attr_f64(&display_group, display_path, &keys::display(kind))?;
            let s = attr_f64(&display_group, display_path, &keys::surface_display(kind))?;
            display.vmax.insert(kind, v);
            display.surface_vmax.insert(kind, s);
        }
        let lut = |name: LutName| -> Result<Lut> {
            let p = paths::lut(name);
            let (v, shape) = read_all::<u8>(&file, &p)?;
            if shape != [256, 3] {
                return Err(invalid(format!("{p}: shape {shape:?}")));
            }
            Lut::from_flat(&v).map_err(|e| invalid(format!("{p}: {e}")))
        };
        let luts = Luts {
            magnitude: lut(LutName::Magnitude)?,
            vs: lut(LutName::Vs)?,
            slip: lut(LutName::Slip)?,
        };

        // Material attributes (optional group): the Vs codes' (§31), or the float datasets'.
        let vs_path = paths::material(names::VS);
        let code_path = paths::material_vs_surface_code();
        let (vs_range_m_s, vp_max_m_s) = if exists(&file, &code_path) {
            let ds = dataset(&file, &code_path)?;
            let vp_max = attr_f64(&ds, &code_path, names::VP_MAX)?;
            (
                Some([
                    attr_f64(&ds, &code_path, names::P1)?,
                    attr_f64(&ds, &code_path, names::P99)?,
                ]),
                vp_max.is_finite().then_some(vp_max),
            )
        } else if exists(&file, &vs_path) {
            let vs = dataset(&file, &vs_path)?;
            let vp_path = paths::material(names::VP);
            let vp = dataset(&file, &vp_path)?;
            (
                Some([attr_f64(&vs, &vs_path, names::P1)?, attr_f64(&vs, &vs_path, names::P99)?]),
                Some(attr_f64(&vp, &vp_path, names::MAX)?),
            )
        } else {
            (None, None)
        };

        let meta = StoreMeta {
            path: shown.clone(),
            format_version: found,
            ssi_header_sha256: attr_str(&file, owner, names::SSI_HEADER_SHA256)?,
            grid,
            georef,
            frame_times_s,
            levels,
            volume_finest_level: finest as u8,
            curvilinear,
            f_max_hz: attr_f64(&file, owner, names::F_MAX_HZ)?,
            stats,
            display,
            luts,
            vs_range_m_s,
            vp_max_m_s,
            layout_json: attr_str(&file, owner, "layout").ok(),
            time_stride: attr_i64(&file, owner, "time_stride")
                .ok()
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(1),
            time_aggregate: attr_str(&file, owner, "time_aggregate")
                .unwrap_or_else(|_| "none".into()),
            grids: grids.iter().map(|g| g.info.clone()).collect(),
        };
        let raw = std::fs::File::open(path).map_err(io)?;
        // SAFETY: the map is read-only and private to this process; the store is immutable
        // once written (prepare writes to a temporary name and renames). A concurrent
        // truncation by another process would fault; that is outside the contract.
        let map = unsafe { memmap2::Mmap::map(&raw) }.map_err(io)?;
        if map.len() as u64 != file_len {
            return Err(invalid(format!("{owner}: file changed while opening")));
        }
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let rupture = read_rupture(&file)?;
        let rupture_ms = ms(t);
        let t = std::time::Instant::now();
        let topography = read_topography(&file, &meta, &map)?;
        let topography_ms = ms(t);
        let t = std::time::Instant::now();
        let context = read_context(&file)?;
        let context_ms = ms(t);
        let t_cal = std::time::Instant::now();

        let mut store = Hdf5Store {
            meta,
            file,
            map,
            grids,
            surface,
            surface_peak,
            rupture,
            topography,
            context,
            counters: Counters::default(),
            open_timings: OpenTimings::default(),
        };
        store.calibrate()?;
        let total_ms = ms(open_t0);
        let chunk_tables_ms = TABLE_TIME.with(|t| t.get()).as_secs_f64() * 1e3;
        let calibrate_ms = ms(t_cal);
        store.open_timings = OpenTimings {
            hdf5_ms: total_ms
                - chunk_tables_ms
                - rupture_ms
                - topography_ms
                - context_ms
                - calibrate_ms,
            chunk_tables_ms,
            rupture_ms,
            topography_ms,
            context_ms,
            calibrate_ms,
            total_ms,
        };
        Ok(store)
    }

    /// R2: decode cost from one timed decode of the middle frame of the coarsest level at
    /// open (≤ 2 M values, a few ms), scaled by values to every level.
    fn calibrate(&mut self) -> Result<()> {
        let top = self.grids[0].vol.len() - 1;
        let t0 = std::time::Instant::now();
        let frame = self.read_frame(top as u8, self.meta.frame_times_s.len() / 2)?;
        let per_value = t0.elapsed().as_secs_f64() / frame.dims.iter().product::<usize>() as f64;
        self.counters.reset();
        for g in &mut self.grids {
            g.costs = g
                .vol
                .iter()
                .map(|v| {
                    v.as_ref().map_or_else(CostEstimate::default, |v| {
                        let values = v.shape.iter().product::<usize>() as u64;
                        CostEstimate {
                            values_per_frame: values,
                            chunks_per_frame: v.chunks_per_frame() as u64,
                            seconds_per_frame: Some(per_value * values as f64),
                        }
                    })
                })
                .collect();
        }
        Ok(())
    }

    /// Every coded dataset (volumes and peaks of every grid, surfaces, the surface peak).
    fn all_coded(&self) -> Vec<&Coded> {
        let mut all: Vec<&Coded> = Vec::new();
        for g in &self.grids {
            all.extend(g.vol.iter().flatten());
            all.push(&g.peak);
            all.extend(g.peak0.iter());
        }
        all.extend(&self.surface);
        all.push(&self.surface_peak);
        all
    }

    fn grid_data(&self, grid: u8) -> Result<&GridData> {
        self.grids.get(usize::from(grid)).ok_or_else(|| {
            StoreError::Absent(format!("grid {grid} (the store has {})", self.grids.len()))
        })
    }

    /// WP-L1: where [`Self::open`] spent its time.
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

    /// Starts (or stops) logging every chunk the raw path touches; for tests.
    pub fn log_chunks(&self, on: bool) {
        self.counters.set_logging(on);
    }

    /// The chunks touched since logging started, emptying the log.
    pub fn take_chunk_log(&self) -> Vec<ChunkId> {
        self.counters.take_log()
    }

    /// `/peak/surface_mag`, `[ni, nj, 1]` codes (not part of [`SceneStore`]).
    pub fn read_surface_peak(&self) -> Result<TexFrame> {
        self.codes(&self.surface_peak, 0, [0; 3], self.surface_peak.shape)
    }

    /// Row `chunk` of frame `frame` of the chunk table of coded dataset `dataset`:
    /// [byte offset, stored size].
    pub fn chunk_table_row(&self, dataset: &str, frame: usize, chunk: usize) -> Option<[u64; 2]> {
        let c = self.all_coded().into_iter().find(|c| c.path == dataset)?;
        if frame >= c.nt || chunk >= c.chunks_per_frame() {
            return None;
        }
        Some(c.raw_row(&self.map, frame * c.chunks_per_frame() + chunk))
    }

    /// Chunk grid (chunks per axis) and chunk shape of `/vol{level}/mag`.
    pub fn chunk_layout(&self, level: u8) -> Option<([usize; 3], [usize; 3])> {
        self.grids[0].vol.get(usize::from(level))?.as_ref().map(|v| (v.grid, v.chunk))
    }

    /// WP-MG2: chunk grid and chunk shape of any coded dataset (e.g. `/grids/{n}/vol{L}/mag`).
    pub fn chunk_layout_of(&self, dataset: &str) -> Option<([usize; 3], [usize; 3])> {
        self.all_coded().into_iter().find(|c| c.path == dataset).map(|c| (c.grid, c.chunk))
    }

    /// `svs check-store`: every coded dataset's chunk table against libhdf5's chunk index
    /// (a sample of rows per dataset), and with `deep` the raw decode of every chunk.
    /// Returns the problems found.
    ///
    /// R2: libhdf5 cannot decode the chunks itself without the zstd filter plugin, so the
    /// deep check proves every chunk decodes to its full size rather than comparing bytes.
    pub fn check(&self, deep: bool) -> Result<Vec<String>> {
        let mut problems = Vec::new();
        let all = self.all_coded();
        for c in all {
            let ds = dataset(&self.file, &c.path)?;
            let total = c.nt * c.chunks_per_frame();
            // WP-L1: every row against the file (open checks rows lazily, on first use).
            if let Some(e) = (0..total).find_map(|n| c.row(&self.map, n).err()) {
                problems.push(e.to_string());
            }
            let samples: Vec<usize> = (0..16).map(|n| n * (total - 1) / 15).collect();
            for index in samples {
                let Some(info) = ds.chunk_info(index) else {
                    problems.push(format!("{}: libhdf5 has no chunk {index}", c.path));
                    continue;
                };
                // Linear (frame, chunk) of the chunk's logical offset.
                let off: Vec<usize> = info.offset.iter().map(|&o| o as usize).collect();
                let t = usize::from(c.timed);
                let frame = if t == 1 { off[0] } else { 0 };
                let mut cid = [0usize; 3];
                for (a, &o) in off[t..].iter().enumerate() {
                    cid[a] = o / c.chunk[a];
                }
                let lin = (cid[0] * c.grid[1] + cid[1]) * c.grid[2] + cid[2];
                let [t_off, t_size] = c.raw_row(&self.map, frame * c.chunks_per_frame() + lin);
                if (t_off, t_size) != (info.addr, info.size) {
                    problems.push(format!(
                        "{}: chunk {off:?}: table ({t_off}, {t_size}) != libhdf5 ({}, {})",
                        c.path, info.addr, info.size
                    ));
                }
            }
            if deep {
                for frame in 0..c.nt {
                    if let Err(e) = c.read_box(&self.map, frame, [0; 3], c.shape, &self.counters) {
                        problems.push(format!("{} frame {frame}: {e}", c.path));
                    }
                }
            }
        }
        Ok(problems)
    }

    fn check_frame(&self, frame: usize) -> Result<()> {
        let nt = self.meta.frame_times_s.len();
        if frame < nt {
            Ok(())
        } else {
            Err(StoreError::OutOfRange(format!("frame {frame} (nt = {nt})")))
        }
    }

    fn level(&self, level: u8) -> Result<usize> {
        let l = usize::from(level);
        let n = self.surface.len();
        if l < n {
            Ok(l)
        } else {
            Err(StoreError::OutOfRange(format!("level {level} (levels = {n})")))
        }
    }

    /// Grid `g`'s `vol{level}/mag`; `Absent` below `volume_finest_level` (§31) except a
    /// slab's level 0.
    fn volume_of<'a>(&self, g: &'a GridData, level: u8) -> Result<&'a Coded> {
        let l = usize::from(level);
        if l >= g.vol.len() {
            return Err(StoreError::OutOfRange(format!(
                "level {level} (levels = {})",
                g.vol.len()
            )));
        }
        g.vol[l].as_ref().ok_or_else(|| {
            StoreError::Absent(format!(
                "volume level {level} of grid {} (the volume starts at level {})",
                g.info.n,
                g.finest()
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
            // §32.3: a depth plane below a slab has no level 0; never a coarser level.
            if level == 0 && axis == Axis::Z && index < g.info.grid.shape[2] {
                return Err(StoreError::Absent(format!(
                    "level 0 of grid {} at k = {index} (the slab stops at k = {})",
                    g.info.n, v.shape[2]
                )));
            }
            return Err(StoreError::OutOfRange(format!(
                "{axis:?} index {index} at level {level} (n = {})",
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
    /// R2: format 2 stores the peak at one level; coarser levels are derived here (from
    /// codes, so at code precision) for the engine's coarse resident volume.
    fn peak_of(&self, g: &GridData, l: usize) -> Result<TexFrame> {
        let finest = usize::from(g.finest());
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
        let comp = g.peak.companding;
        let mut shape = g.peak.shape;
        if l == finest {
            return self.codes(&g.peak, 0, [0; 3], shape);
        }
        let codes = g.peak.read_box(&self.map, 0, [0; 3], shape, &self.counters)?;
        let mut v: Vec<f64> = codes.iter().map(|&q| comp.decode_f64(q)).collect();
        for w in finest + 1..=l {
            let (prev, cur) = (g.info.levels[w - 1].factors, g.info.levels[w].factors);
            for a in 0..3 {
                if cur[a] == 2 * prev[a] {
                    (v, shape) = pair_mean(&v, shape, a);
                }
            }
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
            return Err(StoreError::OutOfRange(format!("level {l}")));
        }
        // The level's stored extent (a slab's level 0 has level0_nk layers).
        let want = g.vol[l].as_ref().map_or(g.info.levels[l].shape, |v| v.shape);
        if g.group.is_some() || exists(&self.file, &paths::material_vs_surface_code()) {
            let path = g.vs_code_path(l as u32);
            if !exists(&self.file, &path) {
                return Err(StoreError::Absent(format!(
                    "Vs level {l} of grid {} (Vs starts at level {})",
                    g.info.n,
                    g.finest()
                )));
            }
            let (v, shape) = self.vs_codes(&path)?;
            if shape != want {
                return Err(invalid(format!("{path}: shape {shape:?}, expected {want:?}")));
            }
            return Ok(TexFrame { dims: want, buf: TexBuf::F16(v) });
        }
        let path =
            if l == 0 { paths::material(names::VS) } else { paths::material_vs_level(l as u32) };
        if !exists(&self.file, &paths::material(names::VS)) {
            return Err(StoreError::Absent("material (the store has no /material)".into()));
        }
        let (v, shape) = read_all::<f32>(&self.file, &path)?;
        let want = g.info.levels[l].shape;
        if shape != want {
            return Err(invalid(format!("{path}: shape {shape:?}, expected {want:?}")));
        }
        Ok(TexFrame {
            dims: want,
            buf: TexBuf::F16(v.into_iter().map(half::f16::from_f32).collect()),
        })
    }

    fn static_of(&self, g: &GridData, what: StaticField, level: u8) -> Result<TexFrame> {
        let l = usize::from(level);
        match what {
            StaticField::PeakMag => self.peak_of(g, l),
            StaticField::Vs => self.vs_of(g, l),
            // R2: format 2 has no topography mask dataset (§23.8 keeps the curvilinear
            // store in index space); always absent until the topography milestone.
            StaticField::Mask => {
                Err(StoreError::Absent("topography mask (not in format 2)".into()))
            }
            StaticField::SurfaceVs if g.group.unwrap_or(0) == 0 => self.read_surface_vs(),
            StaticField::SurfaceVs => Err(StoreError::Absent("surface Vs below grid 0".into())),
        }
    }
}

impl Hdf5Store {
    /// A Vs code dataset (§31) decoded to f16 Vs (m/s): `format.vs_decode` in f64, rounded
    /// to f32 then f16 (as the Python reader's float32 values cast to float16).
    fn vs_codes(&self, path: &str) -> Result<(Vec<half::f16>, [usize; 3])> {
        let ds = dataset(&self.file, path)?;
        let (lo, hi) = (attr_f64(&ds, path, names::MIN)?, attr_f64(&ds, path, names::MAX)?);
        if !(lo > 0.0 && hi >= lo) {
            return Err(invalid(format!("{path}: Vs code range [{lo}, {hi}]")));
        }
        let (codes, shape) = read_zstd_u8(&ds, &self.map, path)?;
        let lut = crate::vs_decode_lut(lo, hi);
        Ok((codes.iter().map(|&q| lut[usize::from(q)]).collect(), shape))
    }

    /// `/material/surface_vs_code` decoded, `[ni, nj, 1]` f16 Vs (m/s), or for an older
    /// store k = 0 of `/material/vs` (not part of [`SceneStore`]); `Absent` without material.
    pub fn read_surface_vs(&self) -> Result<TexFrame> {
        let [ni, nj, _] = self.meta.grid.shape;
        let code_path = paths::material_vs_surface_code();
        if exists(&self.file, &code_path) {
            let (v, shape) = self.vs_codes(&code_path)?;
            if shape != [ni, nj, 1] {
                return Err(invalid(format!("{code_path}: shape {shape:?}")));
            }
            return Ok(TexFrame { dims: shape, buf: TexBuf::F16(v) });
        }
        let full = self.vs_of(&self.grids[0], 0)?;
        let TexBuf::F16(v) = &full.buf else { unreachable!("Vs is f16") };
        let nk = full.dims[2];
        let top = (0..ni * nj).map(|n| v[n * nk]).collect();
        Ok(TexFrame { dims: [ni, nj, 1], buf: TexBuf::F16(top) })
    }
}

/// A whole 2-D or 3-D u8 zstd dataset without a chunk table (the Vs codes, §31): libhdf5's
/// chunk index gives each chunk's address and size, the bytes come from the map and are
/// zstd-decoded here (libhdf5 has no zstd filter in this build). Returns the values and
/// the shape padded to 3-D with trailing 1s.
fn read_zstd_u8(ds: &hdf5::Dataset, map: &[u8], path: &str) -> Result<(Vec<u8>, [usize; 3])> {
    check_dtype(ds, path, TypeDescriptor::Unsigned(IntSize::U1))?;
    let (shape, chunk) = (ds.shape(), ds.chunk().unwrap_or_else(|| ds.shape()));
    if !(2..=3).contains(&shape.len()) || chunk.len() != shape.len() || chunk.contains(&0) {
        return Err(invalid(format!("{path}: shape {shape:?} / chunks {chunk:?}")));
    }
    let filters: Vec<i32> = ds.filters().iter().map(|f| f.id()).collect();
    if filters.len() != 1 || Some(filters[0]) != zstd_filter_id() {
        return Err(invalid(format!("{path}: filter pipeline {filters:?}, expected zstd")));
    }
    // §34: the Vs codes name their codec; a store before it has none (plain zstd).
    let codec = if has_attr(ds, names::CODEC) {
        Codec::parse(&attr_str(ds, path, names::CODEC)?)
            .map_err(|e| invalid(format!("{path}: {e}")))?
    } else {
        Codec::ZSTD
    };
    if codec.needs_k() && shape.len() == 2 {
        return Err(invalid(format!("{path}: codec {codec:?} on a 2-D dataset")));
    }
    let pad = |v: &[usize]| std::array::from_fn::<usize, 3, _>(|a| v.get(a).copied().unwrap_or(1));
    let (s, c) = (pad(&shape), pad(&chunk));
    let n_chunks: usize = (0..3).map(|a| s[a].div_ceil(c[a])).product();
    let clen: usize = c.iter().product();
    let mut out = vec![0u8; s.iter().product()];
    for index in 0..n_chunks {
        let info =
            ds.chunk_info(index).ok_or_else(|| invalid(format!("{path}: no chunk {index}")))?;
        let (addr, size) = (info.addr as usize, info.size as usize);
        let src = map
            .get(addr..addr.saturating_add(size))
            .ok_or_else(|| invalid(format!("{path}: chunk {index} outside the file")))?;
        let mut bytes = if info.filter_mask & 1 == 0 {
            zstd::bulk::decompress(src, clen)
                .map_err(|e| StoreError::Decode(format!("{path} chunk {index}: {e}")))?
        } else {
            src.to_vec()
        };
        if bytes.len() != clen {
            return Err(StoreError::Decode(format!("{path} chunk {index}: {} bytes", bytes.len())));
        }
        codec.undo(&mut bytes, c, [0; 3], c);
        let o = pad(&info.offset.iter().map(|&x| x as usize).collect::<Vec<_>>());
        let o = [o[0], o[1], if shape.len() == 2 { 0 } else { o[2] }];
        for i in 0..c[0].min(s[0].saturating_sub(o[0])) {
            for j in 0..c[1].min(s[1].saturating_sub(o[1])) {
                let nk = c[2].min(s[2].saturating_sub(o[2]));
                let from = (i * c[1] + j) * c[2];
                let to = ((o[0] + i) * s[1] + o[1] + j) * s[2] + o[2];
                out[to..to + nk].copy_from_slice(&bytes[from..from + nk]);
            }
        }
    }
    Ok((out, s))
}

/// WP-L1: an f32 dataset whose only filter is deflate, inflated chunk by chunk on rayon
/// from the memory map (libhdf5 inflates serially: 94 ms for a 3261 × 1541 relief grid).
/// Anything else (contiguous, other filters, other dtypes) goes through [`read_all`].
fn read_f32_parallel(file: &hdf5::File, path: &str, map: &[u8]) -> Result<(Vec<f32>, Vec<usize>)> {
    use rayon::prelude::*;
    use std::io::Read;
    const DEFLATE: i32 = 1;
    let ds = dataset(file, path)?;
    let shape = ds.shape();
    let filters: Vec<i32> = ds.filters().iter().map(|f| f.id()).collect();
    let little_f32 = matches!(
        ds.dtype().and_then(|t| t.to_descriptor()),
        Ok(TypeDescriptor::Float(hdf5::types::FloatSize::U4))
    ) && cfg!(target_endian = "little");
    let chunk = match ds.chunk() {
        Some(c) if shape.len() == 2 && c.len() == 2 && filters == [DEFLATE] && little_f32 => c,
        _ => return read_all::<f32>(file, path),
    };
    let (s, c) = ([shape[0], shape[1]], [chunk[0], chunk[1]]);
    let n_chunks = s[0].div_ceil(c[0]) * s[1].div_ceil(c[1]);
    let clen = c[0] * c[1] * 4;
    let infos: Vec<_> = (0..n_chunks)
        .map(|i| ds.chunk_info(i).ok_or_else(|| invalid(format!("{path}: no chunk {i}"))))
        .collect::<Result<_>>()?;
    let decoded: Vec<(Vec<usize>, Vec<u8>)> = infos
        .par_iter()
        .enumerate()
        .map(|(index, info)| {
            let (addr, size) = (info.addr as usize, info.size as usize);
            let src = map
                .get(addr..addr.saturating_add(size))
                .ok_or_else(|| invalid(format!("{path}: chunk {index} outside the file")))?;
            let mut bytes = Vec::with_capacity(clen);
            if info.filter_mask & 1 == 0 {
                flate2::read::ZlibDecoder::new(src)
                    .read_to_end(&mut bytes)
                    .map_err(|e| StoreError::Decode(format!("{path} chunk {index}: {e}")))?;
            } else {
                bytes.extend_from_slice(src);
            }
            if bytes.len() != clen {
                return Err(StoreError::Decode(format!(
                    "{path} chunk {index}: {} bytes",
                    bytes.len()
                )));
            }
            Ok((info.offset.iter().map(|&x| x as usize).collect(), bytes))
        })
        .collect::<Result<_>>()?;
    let mut out = vec![0f32; s[0] * s[1]];
    for (o, bytes) in decoded {
        for i in 0..c[0].min(s[0].saturating_sub(o[0])) {
            let nj = c[1].min(s[1].saturating_sub(o[1]));
            let from = i * c[1] * 4;
            let to = (o[0] + i) * s[1] + o[1];
            let words = bytes[from..from + 4 * nj].as_chunks::<4>().0;
            for (d, b) in out[to..to + nj].iter_mut().zip(words) {
                *d = f32::from_le_bytes(*b);
            }
        }
    }
    Ok((out, shape))
}

/// Mean of index pairs along `axis`, the last odd one paired with itself (edge
/// replication), as prepare's pyramid.
fn pair_mean(v: &[f64], shape: [usize; 3], axis: usize) -> (Vec<f64>, [usize; 3]) {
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

/// Rupture products (`None` without `/rupture`), segments in file creation order.
fn read_rupture(file: &hdf5::File) -> Result<Option<RuptureData>> {
    let group_path = parent(paths::RUPTURE_SLIP_TIME_S.template);
    if !exists(file, group_path) {
        return Ok(None);
    }
    let g = file.group(group_path).map_err(h5e(group_path))?;
    let seg_path = per_segment_group(paths::SEGMENT_QUAD_VERTICES_KM.template);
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
                level_s: read_1d::<f64>(file, &iso_level)?,
                polylines: read_rows::<f32, 3>(file, &paths::isochrone_polylines(n))?,
                offsets: read_1d::<u32>(file, &paths::isochrone_offsets(n))?,
            }
        } else {
            Isochrones::default()
        };
        let cell_ij = read_rows::<u32, 2>(file, &paths::segment_cell_ij(n))?;
        let (slip_m, slip_shape) = read_all::<f32>(file, &paths::segment_slip_m(n))?;
        if slip_shape.len() != 2 || slip_shape[1] != cell_ij.len() {
            return Err(invalid(format!("{}: shape {slip_shape:?}", paths::segment_slip_m(n))));
        }
        segments.push(RuptureSegment {
            name: name.clone(),
            quad_vertices_km: read_rows::<f32, 3>(file, &paths::segment_quad_vertices_km(n))?,
            triangles: read_rows::<u32, 3>(file, &paths::segment_triangles(n))?,
            cell_ij,
            slip_m,
            final_slip_m: read_1d::<f32>(file, &paths::segment_final_slip_m(n))?,
            onset_s: read_1d::<f32>(file, &paths::segment_onset_s(n))?,
            isochrones,
        });
    }
    let mut moment_rate = BTreeMap::new();
    for &curve in MomentCurve::ALL {
        let p = paths::moment_rate(curve);
        if exists(file, &p) {
            moment_rate.insert(curve, read_1d::<f64>(file, &p)?);
        }
    }
    Ok(Some(RuptureData {
        segments,
        slip_time_s: read_1d::<f64>(file, &paths::rupture_slip_time_s())?,
        slip_max_m: attr_f64(&g, group_path, names::SLIP_MAX_M)?,
        hypocentre_km: attr_f64s::<3>(&g, group_path, names::HYPOCENTRE_WORLD_KM)?,
        hypocentre_segment: attr_str(&g, group_path, names::HYPOCENTRE_SEGMENT)?,
        m0_generator_nm: attr_f64(&g, group_path, names::M0_GENERATOR_NM)?,
        m0_sw4_nm: attr_f64(&g, group_path, names::M0_SW4_NM)?,
        pulse_dt_s: attr_f64(&g, group_path, names::PULSE_DT_S)?,
        crs_wkt: attr_str(&g, group_path, names::CRS_WKT)?,
        moment_time_s: read_1d::<f64>(file, &paths::moment_rate_time_s())?,
        moment_rate,
    }))
}

impl SceneStore for Hdf5Store {
    fn meta(&self) -> &StoreMeta {
        &self.meta
    }

    /// (ni_L, nj_L, nkv_L) of `/vol{L}/mag` (nkv_0 < nk_0 for a `small` store or a slab);
    /// `[0, 0, 0]` for a level the store does not have.
    fn level_shape(&self, level: u8) -> [usize; 3] {
        self.grid_level_shape(0, level)
    }

    fn read_frame(&self, level: u8, frame: usize) -> Result<TexFrame> {
        self.read_grid_frame(0, level, frame)
    }

    fn read_plane(&self, axis: Axis, index: usize, frame: usize, level: u8) -> Result<TexFrame> {
        self.read_grid_plane(0, axis, index, frame, level)
    }

    fn read_surface(&self, frame: usize, level: u8) -> Result<TexFrame> {
        let l = self.level(level)?;
        self.check_frame(frame)?;
        let s = &self.surface[l];
        self.codes(s, frame, [0; 3], s.shape)
    }

    fn read_static(&self, what: StaticField, level: u8) -> Result<TexFrame> {
        self.read_grid_static(0, what, level)
    }

    fn rupture(&self) -> Option<&RuptureData> {
        self.rupture.as_ref()
    }

    fn decode_cost(&self, level: u8) -> CostEstimate {
        self.grid_decode_cost(0, level)
    }

    fn topography(&self) -> Option<std::sync::Arc<svs_core::Topography>> {
        self.topography.clone()
    }

    fn context(&self) -> Option<std::sync::Arc<svs_core::Context>> {
        self.context.clone()
    }

    fn grid_level_shape(&self, grid: u8, level: u8) -> [usize; 3] {
        self.grids
            .get(usize::from(grid))
            .and_then(|g| g.vol.get(usize::from(level)))
            .and_then(Option::as_ref)
            .map_or([0; 3], |v| v.shape)
    }

    fn read_grid_frame(&self, grid: u8, level: u8, frame: usize) -> Result<TexFrame> {
        let g = self.grid_data(grid)?;
        let v = self.volume_of(g, level)?;
        self.check_frame(frame)?;
        self.codes(v, frame, [0; 3], v.shape)
    }

    fn read_grid_plane(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
    ) -> Result<TexFrame> {
        let g = self.grid_data(grid)?;
        self.plane_of(g, axis, index, frame, level)
    }

    fn read_grid_static(&self, grid: u8, what: StaticField, level: u8) -> Result<TexFrame> {
        let g = self.grid_data(grid)?;
        self.static_of(g, what, level)
    }

    fn lateral_chunk(&self, grid: u8, level: u8, surface: bool) -> Option<[usize; 2]> {
        let c = if surface {
            self.surface.get(usize::from(level))?
        } else {
            self.grids.get(usize::from(grid))?.vol.get(usize::from(level))?.as_ref()?
        };
        Some([c.chunk[0], c.chunk[1]])
    }

    fn read_grid_plane_crop(
        &self,
        grid: u8,
        axis: Axis,
        index: usize,
        frame: usize,
        level: u8,
        crop: crate::Crop,
    ) -> Result<TexFrame> {
        let g = self.grid_data(grid)?;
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
            return Err(StoreError::OutOfRange(format!("empty crop {crop:?}")));
        }
        self.codes(v, frame, lo, hi)
    }

    fn read_surface_crop(&self, frame: usize, level: u8, crop: crate::Crop) -> Result<TexFrame> {
        let l = self.level(level)?;
        self.check_frame(frame)?;
        let s = &self.surface[l];
        let (lo, hi) = crate::crop_box(Axis::Z, crop, s.shape);
        if (0..3).any(|a| hi[a] <= lo[a]) {
            return Err(StoreError::OutOfRange(format!("empty crop {crop:?}")));
        }
        self.codes(s, frame, lo, hi)
    }

    fn grid_decode_cost(&self, grid: u8, level: u8) -> CostEstimate {
        self.grids
            .get(usize::from(grid))
            .and_then(|g| g.costs.get(usize::from(level)))
            .copied()
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_in_schema() {
        let root: Vec<&str> = svs_schema::ROOT_ATTRS.iter().map(|a| a.name).collect();
        for n in names::ROOT {
            assert!(root.contains(&n), "{n} not a root attribute");
        }
        let volume = svs_schema::DATASETS.iter().find(|d| d.constant == "VOLUME").unwrap();
        for n in names::CODED {
            assert!(volume.attrs.contains(&n), "{n} not a coded attribute");
        }
        let material = svs_schema::DATASETS.iter().find(|d| d.constant == "MATERIAL").unwrap();
        for n in [names::P1, names::P99, names::MAX] {
            assert!(material.attrs.contains(&n), "{n} not a material attribute");
        }
        assert!(svs_schema::enums::MATERIAL_NAMES.contains(&names::VS));
        assert!(svs_schema::enums::MATERIAL_NAMES.contains(&names::VP));
        assert_eq!(
            svs_schema::enums::PREDICTORS,
            &[names::PREDICTOR_K_DIFFERENCE, names::PREDICTOR_NONE, names::PREDICTOR_CODEC]
        );
        assert!(volume.attrs.contains(&names::CODE_STEP));
        assert_eq!(svs_schema::enums::CODE_STEPS, &["1", "3", "5"]);
        let rupture = parent(paths::RUPTURE_SLIP_TIME_S.template);
        let (_, attrs) = svs_schema::GROUP_ATTRS.iter().find(|(g, _)| *g == rupture).unwrap();
        for n in names::RUPTURE {
            assert!(attrs.iter().any(|a| a.name == n), "{n} not a rupture attribute");
        }
        assert!(
            svs_schema::GROUP_ATTRS.iter().any(|(g, _)| *g == parent(paths::FRAME_MAX.template))
        );
        assert!(
            svs_schema::GROUP_ATTRS.iter().any(|(g, _)| *g == parent(parent(paths::LUT.template)))
        );
        // The codec attribute values, the chunk-table layout and the zstd filter id.
        assert_eq!(
            layout_field(&["legacy_predictors", crate::codec::KDIFF_ZSTD]),
            Some(names::PREDICTOR_K_DIFFERENCE)
        );
        assert_eq!(layout_field(&["codec_stages", "entropy"]), Some(crate::codec::ENTROPY));
        assert!(chunk_table_prefix().starts_with('/') && chunk_table_prefix().len() > 1);
        assert_eq!(layout_field(&["chunk_table", "dtype"]), Some("<u8"));
        assert_eq!(zstd_filter_id(), Some(32015));
        // WP-MG2: the multi-grid attributes.
        let grids = parent(parent(paths::GRIDS_VOLUME.template));
        let (_, attrs) = svs_schema::GROUP_ATTRS.iter().find(|(g, _)| *g == grids).unwrap();
        for n in [
            grid_names::LEVEL0_NK,
            grid_names::DEPTH_TOP_M,
            grid_names::DEPTH_BOTTOM_M,
            grid_names::Z_FIRST_M,
        ] {
            assert!(attrs.iter().any(|a| a.name == n), "{n} not a grid attribute");
        }
    }

    #[test]
    fn no_path_literals_in_sources() {
        // §4.4: no hand-written dataset paths in this crate's sources.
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
