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
    pub const FACTORS: &str = "factors";
    #[cfg(test)]
    pub const CODED: [&str; 8] =
        [CODEC, COMPANDING, VREF, VCLIP, DECADES, BITS, PREDICTOR, FACTORS];

    /// The one companding of format 2 (`format.COMPANDING_LOG`).
    pub const COMPANDING_LOG: &str = "log";
    /// `format.PREDICTOR_K_DIFFERENCE` / `PREDICTOR_NONE`.
    pub const PREDICTOR_K_DIFFERENCE: &str = "k_difference";
    pub const PREDICTOR_NONE: &str = "none";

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
    let want =
        if codec.k_difference() { names::PREDICTOR_K_DIFFERENCE } else { names::PREDICTOR_NONE };
    if predictor != want || (codec.k_difference() && shape.len() == t + 2) {
        return Err(invalid(format!(
            "{path}: codec {codec:?} with predictor {predictor:?} on a {}-D dataset",
            shape.len() - t
        )));
    }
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
    let table = tds.read_raw::<u64>().map_err(h5e(&tpath))?;
    let coded = Coded {
        path: path.to_owned(),
        timed,
        nt: frames,
        shape: s,
        chunk: c,
        grid,
        codec,
        companding,
        table,
    };
    coded.validate_table(file_len)?;
    Ok(coded)
}

/// An open scene store.
pub struct Hdf5Store {
    meta: StoreMeta,
    file: hdf5::File,
    map: memmap2::Mmap,
    /// `/vol{L}/mag`, level order; `None` below `volume_finest_level` (§31).
    vol: Vec<Option<Coded>>,
    /// `/surface{L}/mag`, level order.
    surface: Vec<Coded>,
    /// `/peak/mag`.
    peak: Coded,
    /// `/peak/surface_mag`.
    surface_peak: Coded,
    rupture: Option<RuptureData>,
    /// WP-TOPO: the relief (curvilinear stores with `/grid` datasets).
    topography: Option<std::sync::Arc<svs_core::Topography>>,
    /// WP-CTX2: the `/context` group.
    context: Option<std::sync::Arc<svs_core::Context>>,
    costs: Vec<CostEstimate>,
    counters: Counters,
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
    let (elevation, shape) = read_all::<f32>(file, elevation_p)?;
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
        let has_finest =
            file.attr_names().map_err(h5e(owner))?.iter().any(|n| n == names::VOLUME_FINEST_LEVEL);
        let finest =
            if has_finest { attr_i64(&file, owner, names::VOLUME_FINEST_LEVEL)? } else { 0 };
        if !(0..n_levels).contains(&finest) {
            return Err(invalid(format!(
                "{owner}: volume_finest_level = {finest} (levels = {n_levels})"
            )));
        }
        let finest = finest as u32;
        let factors_of = |path: &str| -> Result<[u32; 3]> {
            let ds = dataset(&file, path)?;
            let f = attr_f64s::<3>(&ds, path, names::FACTORS)?;
            if f.iter().any(|&x| !(x >= 1.0 && x.fract() == 0.0)) {
                return Err(invalid(format!("{path}: bad factors {f:?}")));
            }
            Ok(f.map(|x| x as u32))
        };
        let mut vol = Vec::new();
        let mut surface = Vec::new();
        let mut levels = Vec::new();
        // fk below the finest volume level: an axis halves at every level until it stops
        // (§27.1), so fk_L = min(2^L, fk_N).
        let fk_finest = factors_of(&paths::volume(finest, Field::Mag))?[2];
        for l in 0..n_levels as u32 {
            let vpath = paths::volume(l, Field::Mag);
            let spath = paths::surface(l, Field::Mag);
            let s = load_coded(&file, &spath, true, nt, file_len)?;
            let (v, f) = if l >= finest {
                (Some(load_coded(&file, &vpath, true, nt, file_len)?), factors_of(&vpath)?)
            } else {
                let [fi, fj, _] = factors_of(&spath)?;
                (None, [fi, fj, (1u32 << l).min(fk_finest)])
            };
            let info = LevelInfo::of(&grid, l as u8, f);
            // R2: /vol0 of a `small` store stops above the slab depth (nkv_0 <= nk_0).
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
            if s.shape != [info.shape[0], info.shape[1], 1] {
                return Err(invalid(format!("{spath}: shape {:?} for level {l}", s.shape)));
            }
            levels.push(info);
            vol.push(v);
            surface.push(s);
        }
        let peak = load_coded(&file, &paths::peak(Field::Mag), false, 1, file_len)?;
        let peak_shape = levels[finest as usize].shape;
        if peak.shape != peak_shape {
            return Err(invalid(format!("peak shape {:?} != {:?}", peak.shape, peak_shape)));
        }
        let surface_peak = load_coded(&file, &paths::surface_peak(Field::Mag), false, 1, file_len)?;
        if surface_peak.shape != [grid.shape[0], grid.shape[1], 1] {
            return Err(invalid(format!("surface peak shape {:?}", surface_peak.shape)));
        }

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
            curvilinear: attr_bool(&file, owner, names::CURVILINEAR)?,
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
        };
        let rupture = read_rupture(&file)?;
        let topography = read_topography(&file, &meta)?;
        let context = read_context(&file)?;

        let raw = std::fs::File::open(path).map_err(io)?;
        // SAFETY: the map is read-only and private to this process; the store is immutable
        // once written (prepare writes to a temporary name and renames). A concurrent
        // truncation by another process would fault; that is outside the contract.
        let map = unsafe { memmap2::Mmap::map(&raw) }.map_err(io)?;
        if map.len() as u64 != file_len {
            return Err(invalid(format!("{owner}: file changed while opening")));
        }

        let mut store = Hdf5Store {
            meta,
            file,
            map,
            vol,
            surface,
            peak,
            surface_peak,
            rupture,
            topography,
            context,
            costs: Vec::new(),
            counters: Counters::default(),
        };
        store.calibrate()?;
        Ok(store)
    }

    /// R2: decode cost from one timed decode of the middle frame of the coarsest level at
    /// open (≤ 2 M values, a few ms), scaled by values to every level.
    fn calibrate(&mut self) -> Result<()> {
        let top = self.vol.len() - 1;
        let t0 = std::time::Instant::now();
        let frame = self.read_frame(top as u8, self.meta.frame_times_s.len() / 2)?;
        let per_value = t0.elapsed().as_secs_f64() / frame.dims.iter().product::<usize>() as f64;
        self.counters.reset();
        self.costs = self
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
        Ok(())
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
        let c = self
            .vol
            .iter()
            .flatten()
            .chain(&self.surface)
            .chain([&self.peak, &self.surface_peak])
            .find(|c| c.path == dataset)?;
        if frame >= c.nt || chunk >= c.chunks_per_frame() {
            return None;
        }
        let row = (frame * c.chunks_per_frame() + chunk) * 2;
        Some([c.table[row], c.table[row + 1]])
    }

    /// Chunk grid (chunks per axis) and chunk shape of `/vol{level}/mag`.
    pub fn chunk_layout(&self, level: u8) -> Option<([usize; 3], [usize; 3])> {
        self.vol.get(usize::from(level))?.as_ref().map(|v| (v.grid, v.chunk))
    }

    /// `svs check-store`: every coded dataset's chunk table against libhdf5's chunk index
    /// (a sample of rows per dataset), and with `deep` the raw decode of every chunk.
    /// Returns the problems found.
    ///
    /// R2: libhdf5 cannot decode the chunks itself without the zstd filter plugin, so the
    /// deep check proves every chunk decodes to its full size rather than comparing bytes.
    pub fn check(&self, deep: bool) -> Result<Vec<String>> {
        let mut problems = Vec::new();
        let all: Vec<&Coded> = self
            .vol
            .iter()
            .flatten()
            .chain(&self.surface)
            .chain([&self.peak, &self.surface_peak])
            .collect();
        for c in all {
            let ds = dataset(&self.file, &c.path)?;
            let total = c.nt * c.chunks_per_frame();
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
                let row = (frame * c.chunks_per_frame() + lin) * 2;
                if (c.table[row], c.table[row + 1]) != (info.addr, info.size) {
                    problems.push(format!(
                        "{}: chunk {off:?}: table ({}, {}) != libhdf5 ({}, {})",
                        c.path,
                        c.table[row],
                        c.table[row + 1],
                        info.addr,
                        info.size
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
        if l < self.vol.len() {
            Ok(l)
        } else {
            Err(StoreError::OutOfRange(format!("level {level} (levels = {})", self.vol.len())))
        }
    }

    /// `/vol{level}/mag`; `Absent` below `volume_finest_level` (§31).
    fn volume(&self, level: u8) -> Result<&Coded> {
        let l = self.level(level)?;
        self.vol[l].as_ref().ok_or_else(|| {
            StoreError::Absent(format!(
                "volume level {level} (the volume starts at level {})",
                self.meta.volume_finest_level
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

    /// Level-L peak codes: the level-0 peak decoded, block-meaned with the pyramid's
    /// edge-replicated pair means level by level, re-companded.
    ///
    /// R2: format 2 stores the peak at level 0 only; coarser levels are derived here (from
    /// codes, so at code precision) for the engine's coarse resident volume.
    fn peak_level(&self, l: usize) -> Result<TexFrame> {
        let comp = self.peak.companding;
        let mut shape = self.peak.shape;
        let codes = self.peak.read_box(&self.map, 0, [0; 3], shape, &self.counters)?;
        let mut v: Vec<f64> = codes.iter().map(|&q| comp.decode_f64(q)).collect();
        for w in usize::from(self.meta.volume_finest_level) + 1..=l {
            let (prev, cur) = (self.meta.levels[w - 1].factors, self.meta.levels[w].factors);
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

    fn vs(&self, l: usize) -> Result<TexFrame> {
        if exists(&self.file, &paths::material_vs_surface_code()) {
            let path = paths::material_vs_code(l as u32);
            if !exists(&self.file, &path) {
                return Err(StoreError::Absent(format!(
                    "Vs level {l} (Vs starts at level {})",
                    self.meta.volume_finest_level
                )));
            }
            let (v, shape) = self.vs_codes(&path)?;
            let want = self.meta.levels[l].shape;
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
        let want = self.meta.levels[l].shape;
        if shape != want {
            return Err(invalid(format!("{path}: shape {shape:?}, expected {want:?}")));
        }
        Ok(TexFrame {
            dims: want,
            buf: TexBuf::F16(v.into_iter().map(half::f16::from_f32).collect()),
        })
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
        let full = self.vs(0)?;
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
        let bytes = if info.filter_mask & 1 == 0 {
            zstd::bulk::decompress(src, clen)
                .map_err(|e| StoreError::Decode(format!("{path} chunk {index}: {e}")))?
        } else {
            src.to_vec()
        };
        if bytes.len() != clen {
            return Err(StoreError::Decode(format!("{path} chunk {index}: {} bytes", bytes.len())));
        }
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

    /// (ni_L, nj_L, nkv_L) of `/vol{L}/mag` (nkv_0 < nk_0 only for a `small` store);
    /// `[0, 0, 0]` for a level the store does not have.
    fn level_shape(&self, level: u8) -> [usize; 3] {
        self.vol.get(usize::from(level)).and_then(Option::as_ref).map_or([0; 3], |v| v.shape)
    }

    fn read_frame(&self, level: u8, frame: usize) -> Result<TexFrame> {
        let v = self.volume(level)?;
        self.check_frame(frame)?;
        self.codes(v, frame, [0; 3], v.shape)
    }

    fn read_plane(&self, axis: Axis, index: usize, frame: usize, level: u8) -> Result<TexFrame> {
        let v = self.volume(level)?;
        self.check_frame(frame)?;
        let a = axis.index();
        if index >= v.shape[a] {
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

    fn read_surface(&self, frame: usize, level: u8) -> Result<TexFrame> {
        let l = self.level(level)?;
        self.check_frame(frame)?;
        let s = &self.surface[l];
        self.codes(s, frame, [0; 3], s.shape)
    }

    fn read_static(&self, what: StaticField, level: u8) -> Result<TexFrame> {
        let l = self.level(level)?;
        match what {
            StaticField::PeakMag if l < usize::from(self.meta.volume_finest_level) => {
                Err(StoreError::Absent(format!(
                    "peak level {l} (the volume starts at level {})",
                    self.meta.volume_finest_level
                )))
            }
            StaticField::PeakMag if l == usize::from(self.meta.volume_finest_level) => {
                self.codes(&self.peak, 0, [0; 3], self.peak.shape)
            }
            StaticField::PeakMag => self.peak_level(l),
            StaticField::Vs => self.vs(l),
            // R2: format 2 has no topography mask dataset (§23.8 keeps the curvilinear
            // store in index space); always absent until the topography milestone.
            StaticField::Mask => {
                Err(StoreError::Absent("topography mask (not in format 2)".into()))
            }
        }
    }

    fn rupture(&self) -> Option<&RuptureData> {
        self.rupture.as_ref()
    }

    fn decode_cost(&self, level: u8) -> CostEstimate {
        self.costs.get(usize::from(level)).copied().unwrap_or_default()
    }

    fn topography(&self) -> Option<std::sync::Arc<svs_core::Topography>> {
        self.topography.clone()
    }

    fn context(&self) -> Option<std::sync::Arc<svs_core::Context>> {
        self.context.clone()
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
            &[names::PREDICTOR_K_DIFFERENCE, names::PREDICTOR_NONE]
        );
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
            layout_field(&["codec_of_predictor", names::PREDICTOR_K_DIFFERENCE]),
            Some("kdiff+zstd")
        );
        assert!(chunk_table_prefix().starts_with('/') && chunk_table_prefix().len() > 1);
        assert_eq!(layout_field(&["chunk_table", "dtype"]), Some("<u8"));
        assert_eq!(zstd_filter_id(), Some(32015));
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
