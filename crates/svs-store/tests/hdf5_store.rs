//! `Hdf5Store` against the two fixtures' sidecars (`fake_single`, `fake_multigrid`: points
//! in every grid, slab points, both sides of each interface, the depth-to-grid map, chunk
//! rows, context rows, the moment rate), the Python reference reader (`ViewStore`, run
//! through `uv run python tests/python_expect.py`), chunk-level culling, and corrupted
//! copies of `fake_single`. Tests on `.scratch/stores/*.svs.h5` are skipped (with a note)
//! when those real stores are absent.

mod common;

use common::*;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use svs_store::schema::paths;
use svs_store::{Axis, stack};
use svs_store::{Hdf5Store, SceneStore, StaticField, StoreError, TexBuf, TexFrame};

fn sidecar(name: &str) -> Value {
    let p = root().join(format!("testdata/stores/{name}.expected.json"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn single_py() -> &'static Value {
    static V: OnceLock<Value> = OnceLock::new();
    V.get_or_init(|| python("python_expect.py", &fixture("fake_single"), "0,30,59", "single"))
}

fn axis_of(n: u64) -> Axis {
    [Axis::X, Axis::Y, Axis::Z][n as usize]
}

/// The axis plane `index` of a whole `[i][j][k]` frame.
fn slice_plane<T: Copy>(data: &[T], dims: [usize; 3], axis: usize, index: usize) -> Vec<T> {
    let (mut lo, mut hi) = ([0; 3], dims);
    (lo[axis], hi[axis]) = (index, index + 1);
    svs_store::sub_box(data, dims, lo, hi)
}

/// What a dataset path of a sidecar point is.
enum Target {
    Surface(u8),
    SurfacePeak,
    SurfaceVs,
    Volume(u8, u8),
    Peak(u8),
    PeakLevel0(u8),
    Vs(u8, u8),
}

fn resolve(ds: &str, grids: u32) -> Target {
    if ds == paths::surface_peak() {
        return Target::SurfacePeak;
    }
    if ds == paths::material_vs_surface_code() {
        return Target::SurfaceVs;
    }
    for l in 0..4u32 {
        if ds == paths::surface(l) {
            return Target::Surface(l as u8);
        }
    }
    for g in 0..grids {
        let gu = g as u8;
        for l in 0..4u32 {
            if ds == paths::grids_volume(g, l) {
                return Target::Volume(gu, l as u8);
            }
            if ds == paths::grids_material_vs_code(g, l) {
                return Target::Vs(gu, l as u8);
            }
        }
        if ds == paths::grids_peak(g) {
            return Target::Peak(gu);
        }
        if ds == paths::grids_peak_level0(g) {
            return Target::PeakLevel0(gu);
        }
    }
    panic!("unexpected dataset {ds}")
}

/// One sidecar point: a code (and its value) of a coded dataset, or the Vs a Vs code
/// decodes to.
fn check_point(store: &Hdf5Store, file: &hdf5::File, p: &Value) {
    let ds = p["dataset"].as_str().unwrap();
    let m = store.meta();
    let frame = || p["frame"].as_u64().unwrap() as usize;
    let finest = |g: u8| m.grids[usize::from(g)].volume_finest_level;
    let t = match resolve(ds, m.grids.len() as u32) {
        Target::Surface(l) => store.read_surface(frame(), l, None),
        Target::SurfacePeak => store.read_surface_peak(),
        Target::SurfaceVs => store.read_surface_vs(),
        Target::Volume(g, l) => store.read_grid_frame(g, l, frame()),
        Target::Peak(g) => store.read_grid_static(g, StaticField::PeakMag, finest(g)),
        Target::PeakLevel0(g) => store.read_grid_static(g, StaticField::PeakMag, 0),
        Target::Vs(g, l) => store.read_grid_static(g, StaticField::Vs, l),
    }
    .unwrap();
    let idx = usizes(&p["index"]);
    let [_, nj, nk] = t.dims;
    let n = (idx[0] * nj + idx[1]) * nk + idx.get(2).copied().unwrap_or(0);
    let code = p["code"].as_u64().unwrap() as u8;
    match &t.buf {
        TexBuf::Codes { data, companding } => {
            assert_eq!(data[n], code, "{p}");
            let value = companding.decode_f64(code);
            let want = p["value_m_s"].as_f64().unwrap();
            assert!((value - want).abs() <= 1e-12 * want.abs(), "{p}: {value}");
        }
        TexBuf::F16(v) => {
            let a = file.dataset(ds).unwrap();
            let attr = |k: &str| a.attr(k).unwrap().read_scalar::<f64>().unwrap();
            let lut = svs_store::vs_decode_lut(attr("min"), attr("max"));
            assert_eq!(v[n], lut[usize::from(code)], "{p}");
        }
    }
}

fn check_chunk_rows(store: &Hdf5Store, exp: &Value) {
    let rows = exp["chunk_rows"].as_array().unwrap();
    assert!(!rows.is_empty());
    for r in rows {
        let ds = r["dataset"].as_str().unwrap();
        let frame = r["frame"].as_u64().unwrap() as usize;
        let chunk = usizes(&r["chunks"][0]);
        let (grid, cshape) = store.chunk_layout_of(ds).unwrap();
        assert_eq!(cshape.to_vec(), chunk[1..].to_vec(), "{ds}");
        for row in r["rows"].as_array().unwrap() {
            let c = usizes(&row["chunk"]);
            assert_eq!(c[0], frame);
            let lin = (c[1] * grid[1] + c[2]) * grid[2] + c[3];
            let got = store.chunk_table_row(ds, frame, lin).unwrap();
            assert_eq!(got, [row["offset"].as_u64().unwrap(), row["size"].as_u64().unwrap()]);
        }
    }
}

/// `/context` against the sidecar's rows (places, every line kind, names).
fn check_context(store: &Hdf5Store, e: &Value) {
    let Some(ctx) = store.context() else {
        assert!(e.is_null(), "the sidecar has context, the store none");
        return;
    };
    let places = e["places"].as_array().unwrap();
    assert_eq!(ctx.places.len(), places.len());
    for (p, q) in ctx.places.iter().zip(places) {
        assert_eq!(p.name, q["name"].as_str().unwrap());
        assert_eq!(p.kind.name(), q["kind"].as_str().unwrap());
        assert_eq!(u64::from(p.rank), q["rank"].as_u64().unwrap());
        assert_eq!(u64::from(p.source), q["source"].as_u64().unwrap());
        assert_eq!(p.elevation_m, q["elevation_m"].as_f64().unwrap());
        for c in 0..2 {
            assert_eq!(p.xy_km[c], q["xy_km"][c].as_f64().unwrap());
        }
    }
    let lines = e["lines"].as_object().unwrap();
    for kind in svs_store::LineKind::ALL {
        let got = ctx.lines_of(kind);
        let want = lines.get(kind.name()).and_then(Value::as_array).cloned().unwrap_or_default();
        assert_eq!(got.len(), want.len(), "{}", kind.name());
        for (l, w) in got.iter().zip(&want) {
            assert_eq!(l.name, w["name"].as_str().unwrap());
            assert_eq!(l.closed, w["closed"].as_bool().unwrap());
            assert_eq!(u64::from(l.source), w["source"].as_u64().unwrap());
            let v = w["vertices_km"].as_array().unwrap();
            assert_eq!(l.vertices_km.len(), v.len());
            for (a, b) in l.vertices_km.iter().zip(v) {
                assert_eq!(a[0], b[0].as_f64().unwrap());
                assert_eq!(a[1], b[1].as_f64().unwrap());
            }
        }
    }
    assert!(!ctx.attribution.is_empty());
}

fn check_moment_rate(store: &Hdf5Store, e: &Value) {
    let Some(r) = store.rupture() else {
        assert!(e.is_null(), "the sidecar has a moment rate, the store no rupture");
        return;
    };
    assert_eq!(r.moment_rate.len(), e["length"].as_u64().unwrap() as usize);
    assert_eq!(r.moment_time_s.len(), r.moment_rate.len());
    let head = f64s(&e["rate_n_m_s"]);
    assert_eq!(r.moment_rate[..head.len()], head[..]);
    assert_eq!(r.moment_time_s[..head.len()], f64s(&e["time_s"])[..]);
    let peak = e["peak_index"].as_u64().unwrap() as usize;
    assert_eq!(r.moment_rate[peak], e["peak_rate_n_m_s"].as_f64().unwrap());
    assert_eq!(r.moment_time_s[peak], e["peak_time_s"].as_f64().unwrap());
    assert_eq!(r.m0_generator_nm, e["m0_generator_nm"].as_f64().unwrap());
    assert_eq!(r.m0_sw4_nm, e["m0_sw4_nm"].as_f64().unwrap());
}

/// Everything a sidecar records.
fn sidecar_matches(name: &str) {
    let exp = sidecar(name);
    let path = fixture(name);
    let store = Hdf5Store::open(&path).unwrap();
    let file = hdf5::File::open(&path).unwrap();
    let m = store.meta();
    assert_eq!(m.format_version, exp["format_version"].as_u64().unwrap() as u32);
    assert_eq!(m.levels.len(), exp["surface_levels"].as_u64().unwrap() as usize);
    assert_eq!(u64::from(m.volume_finest_level), exp["volume_finest_level"].as_u64().unwrap());
    let comp = store.read_surface(0, 0, None).unwrap().buf.companding().unwrap();
    assert_eq!(comp.vref, exp["vref"].as_f64().unwrap());
    assert_eq!(comp.vclip, exp["vclip"].as_f64().unwrap());
    assert_eq!(comp.decades, exp["decades"].as_f64().unwrap());
    let n = exp["grid_count"].as_u64().unwrap() as usize;
    assert_eq!(m.grids.len(), n);
    let mut k_offset = 0;
    for (g, e) in m.grids.iter().zip(exp["grids"].as_array().unwrap()) {
        assert_eq!(g.h_m(), e["h_m"].as_f64().unwrap());
        assert_eq!(g.grid.shape.to_vec(), usizes(&e["shape"]));
        assert_eq!(g.grid.origin_m.to_vec(), f64s(&e["origin_m"]));
        assert_eq!(g.curvilinear, e["curvilinear"].as_bool().unwrap());
        assert_eq!(u64::from(g.volume_finest_level), e["volume_finest_level"].as_u64().unwrap());
        assert_eq!(g.levels.len(), e["levels"].as_u64().unwrap() as usize);
        assert_eq!(g.depth_top_m, e["depth_top_m"].as_f64().unwrap());
        assert_eq!(g.depth_bottom_m, e["depth_bottom_m"].as_f64().unwrap());
        let nk = g.grid.shape[2];
        let slab =
            if g.volume_finest_level == 0 { nk } else { e["level0_nk"].as_u64().unwrap() as usize };
        assert_eq!(g.level0_nk, slab, "grid {}", g.n);
        if let Some(z0) = e["z_first_m"].as_f64() {
            assert_eq!(g.layer_depth_m[0], z0);
            assert_eq!(*g.layer_depth_m.last().unwrap(), e["z_last_m"].as_f64().unwrap());
        }
        assert_eq!(g.k_offset, k_offset);
        k_offset += nk;
    }
    let points = exp["points"].as_array().unwrap();
    for p in points {
        check_point(&store, &file, p);
    }
    // A point in every grid.
    for g in 0..n as u32 {
        let v = paths::grids_volume(g, 0);
        assert!(points.iter().any(|p| p["dataset"] == v.as_str()), "no point in grid {g}");
    }
    for s in exp["slab_points"].as_array().unwrap() {
        let g = s["grid"].as_u64().unwrap() as u8;
        let nk0 = s["level0_nk"].as_u64().unwrap() as usize;
        assert_eq!(m.grids[usize::from(g)].level0_nk, nk0);
        check_point(&store, &file, &s["level0_last"]);
        check_point(&store, &file, &s["finest_below"]);
        // Level 0 below the slab is absent, never coarser.
        let below = store.read_grid_plane(g, Axis::Z, nk0, 0, 0, None);
        assert!(matches!(below, Err(StoreError::Absent(_))), "{below:?}");
        assert_eq!(store.grid_level_shape(g, 0)[2], nk0);
    }
    for ip in exp["interface_points"].as_array().unwrap() {
        check_point(&store, &file, &ip["upper_last_layer"]);
        check_point(&store, &file, &ip["lower_first_layer"]);
    }
    for d in exp["depth_to_grid"].as_array().unwrap() {
        let z = d["z_m"].as_f64().unwrap();
        let (g, k) = stack::locate_depth(&m.grids, z);
        let want = (d["grid"].as_u64().unwrap(), d["k"].as_u64().unwrap());
        assert_eq!((g as u64, k as u64), want, "z = {z}");
    }
    check_chunk_rows(&store, &exp);
    check_context(&store, &exp["context"]);
    check_moment_rate(&store, &exp["moment_rate"]);
    assert!(matches!(store.read_grid_frame(n as u8, 0, 0), Err(StoreError::Absent(_))));
    let problems = libhdf5_problems(&store, &path, true);
    assert!(problems.is_empty(), "{problems:?}");
}

#[test]
fn single_matches_its_sidecar() {
    sidecar_matches("fake_single");
}

#[test]
fn multigrid_matches_its_sidecar() {
    sidecar_matches("fake_multigrid");
}

#[test]
fn single_meta() {
    let store = Hdf5Store::open(&fixture("fake_single")).unwrap();
    let m = store.meta();
    assert_eq!(m.volume_finest_level, 1);
    assert_eq!(m.levels[0].factors, [1, 1, 1]);
    assert_eq!(m.levels[1].factors, [2, 2, 1]);
    assert_eq!(m.frame_times_s.len(), 60);
    assert_eq!(m.grid.shape, [40, 36, 20]);
    assert_eq!(m.grid.h_m, [200.0; 3]);
    assert_eq!(m.georef.azimuth_deg, 30.0);
    assert!(!m.curvilinear);
    assert!(store.topography().is_none());
    assert!(m.stats.contains_key(&svs_store::schema::keys::stats("mag", "p99.9")));
    assert!(m.vs_range_m_s.is_some() && m.vp_max_m_s.is_some());
    assert!(!m.display.vmax.is_empty());
    assert_eq!((m.time_stride, m.time_aggregate.as_str()), (1, "none"));
    let info = svs_store::scene_info(&store);
    assert_eq!(info.grid.shape, [40, 36, 20]);
    assert_eq!(info.nt(), 60);
    assert_eq!(info.volume_finest_level, 1);
    let r = info.rupture.unwrap();
    assert_eq!(r.segments.len(), 2);
    assert_eq!(r.hypocentre_segment, "alpha");
    for l in 0..2u8 {
        let c = store.grid_decode_cost(0, l);
        let shape = store.grid_level_shape(0, l);
        assert_eq!(c.values_per_frame, shape.iter().product::<usize>() as u64);
        assert!(c.seconds_per_frame.unwrap() > 0.0);
    }
    let s = info.context_summary.expect("summary");
    assert_eq!((s.towns, s.stations), (2, 1));
    assert_eq!(s.basin_names, ["Wanaka"]);
    // The slab: level 0 for the leading layers, the coarser level whole.
    assert_eq!(store.grid_level_shape(0, 0), [40, 36, 16]);
    assert_eq!(store.read_grid_plane(0, Axis::X, 3, 0, 0, None).unwrap().dims, [1, 36, 16]);
    assert_eq!(store.read_grid_static(0, StaticField::PeakMag, 1).unwrap().dims, [20, 18, 20]);
    assert_eq!(store.read_grid_static(0, StaticField::Vs, 0).unwrap().dims, [40, 36, 16]);
    assert_eq!(store.read_surface_vs().unwrap().dims, [40, 36, 1]);
    assert_eq!(store.read_surface_peak().unwrap().dims, [40, 36, 1]);
    let parts = stack::parts(&m.grids);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].k_range[1], 15.5);
    assert!(parts[0].slab && !parts[1].slab);
}

#[test]
fn single_errors() {
    let store = Hdf5Store::open(&fixture("fake_single")).unwrap();
    let oor = |r: svs_store::Result<TexFrame>| matches!(r, Err(StoreError::OutOfRange(_)));
    assert!(oor(store.read_grid_frame(0, 2, 0)));
    assert!(oor(store.read_grid_frame(0, 1, 60)));
    assert!(oor(store.read_grid_plane(0, Axis::Y, 36, 0, 0, None)));
    assert!(oor(store.read_grid_plane(0, Axis::Y, 18, 0, 1, None)));
    assert!(oor(store.read_surface(60, 0, None)));
    assert!(oor(store.read_surface(0, 2, None)));
    assert!(oor(store.read_grid_static(0, StaticField::Vs, 2)));
    assert_eq!(store.grid_level_shape(0, 9), [0; 3]);
    assert_eq!(store.grid_level_shape(1, 0), [0; 3]);
}

/// The stacked scene of the multi-grid fixture: every grid's layers, the relief remapping
/// depth.
#[test]
fn multigrid_scene() {
    let store = Hdf5Store::open(&fixture("fake_multigrid")).unwrap();
    let m = store.meta();
    let scene = svs_store::scene_info(&store);
    let nk: usize = m.grids.iter().map(|g| g.grid.shape[2]).sum();
    assert_eq!(scene.grid.shape[2], nk);
    let t = scene.topography.as_deref().expect("stack relief");
    let lower = &m.grids[1];
    let p = t.displace_km(scene.grid.node_world_km([0, 0, lower.k_offset + 1]));
    assert!((p.z + lower.layer_depth_m[1] / 1000.0).abs() < 1e-6, "{p}");
}

/// Every plane, surface, peak plane and Vs plane the Python script wrote.
fn compare_with_python(store: &Hdf5Store, py: &Value) {
    let m = store.meta();
    let finest = py["volume_finest_level"].as_u64().unwrap() as u8;
    assert_eq!(m.volume_finest_level, finest);
    for (l, s) in py["levels"].as_array().unwrap().iter().enumerate() {
        let s: Vec<usize> =
            s.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        assert_eq!(store.grid_level_shape(0, l as u8).to_vec(), s);
    }
    let mut axes = BTreeSet::new();
    for p in py["planes"].as_array().unwrap() {
        let (l, a) = (p["level"].as_u64().unwrap() as u8, p["axis"].as_u64().unwrap());
        let (index, frame) =
            (p["index"].as_u64().unwrap() as usize, p["frame"].as_u64().unwrap() as usize);
        let t = store.read_grid_plane(0, axis_of(a), index, frame, l, None).unwrap();
        let mut dims = store.grid_level_shape(0, l);
        dims[a as usize] = 1;
        assert_eq!(t.dims, dims);
        assert!(
            t.buf.codes().unwrap().0 == u8s(&p["codes"]).as_slice(),
            "plane L{l} axis {a} index {index} frame {frame}"
        );
        axes.insert((l, a));
    }
    let slab = usize::from(py["slab_nk"].as_u64().unwrap_or(0) > 0);
    assert_eq!(
        axes.len(),
        3 * (m.levels.len() - usize::from(finest) + slab),
        "all axes, all levels"
    );
    for s in py["surfaces"].as_array().unwrap() {
        let (l, frame) =
            (s["level"].as_u64().unwrap() as u8, s["frame"].as_u64().unwrap() as usize);
        let t = store.read_surface(frame, l, None).unwrap();
        let sh = m.levels[usize::from(l)].shape;
        assert_eq!(t.dims, [sh[0], sh[1], 1]);
        assert!(
            t.buf.codes().unwrap().0 == u8s(&s["codes"]).as_slice(),
            "surface L{l} frame {frame}"
        );
    }
    let peak = store.read_grid_static(0, StaticField::PeakMag, finest).unwrap();
    assert_eq!(peak.dims, m.levels[usize::from(finest)].shape);
    for p in py["peak_planes"].as_array().unwrap() {
        let (a, index) =
            (p["axis"].as_u64().unwrap() as usize, p["index"].as_u64().unwrap() as usize);
        assert!(
            slice_plane(peak.buf.codes().unwrap().0, peak.dims, a, index) == u8s(&p["codes"]),
            "peak axis {a} {index}"
        );
    }
    for l in finest + 1..m.levels.len() as u8 {
        let p = store.read_grid_static(0, StaticField::PeakMag, l).unwrap();
        assert_eq!(p.dims, m.levels[usize::from(l)].shape);
    }
    match &py["material"] {
        Value::Null => {
            assert!(matches!(
                store.read_grid_static(0, StaticField::Vs, 0),
                Err(StoreError::Absent(_))
            ));
            assert!(m.vs_range_m_s.is_none());
        }
        mat => {
            for p in mat.as_array().unwrap() {
                let (l, a) =
                    (p["level"].as_u64().unwrap() as u8, p["axis"].as_u64().unwrap() as usize);
                let index = p["index"].as_u64().unwrap() as usize;
                let t = store.read_grid_static(0, StaticField::Vs, l).unwrap();
                assert_eq!(t.dims, store.grid_level_shape(0, l));
                let TexBuf::F16(v) = &t.buf else { panic!("Vs is f16") };
                let bits: Vec<u64> = slice_plane(v, t.dims, a, index)
                    .iter()
                    .map(|h| u64::from(h.to_bits()))
                    .collect();
                let want: Vec<u64> =
                    p["f16_bits"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                assert!(bits == want, "Vs L{l} axis {a}");
            }
        }
    }
    if let Some(want) = py["surface_vs_f16_bits"].as_array() {
        let TexBuf::F16(v) = store.read_surface_vs().unwrap().buf else { panic!("f16") };
        let want: Vec<u16> = want.iter().map(|x| x.as_u64().unwrap() as u16).collect();
        assert!(v.iter().map(|h| h.to_bits()).collect::<Vec<_>>() == want, "surface Vs");
    }
    compare_rupture(store, &py["rupture"]);
    compare_decoded(store, py);
}

/// Physical values of `read_plane` equal Python `ViewStore.read` (f32), which checks the
/// store's (possibly non-integer) `decades`.
fn compare_decoded(store: &Hdf5Store, py: &Value) {
    let Some(entries) = py["decoded"].as_array() else { return };
    assert!(!entries.is_empty());
    for p in entries {
        let (l, a) = (p["level"].as_u64().unwrap() as u8, p["axis"].as_u64().unwrap());
        let (index, frame) =
            (p["index"].as_u64().unwrap() as usize, p["frame"].as_u64().unwrap() as usize);
        let t = store.read_grid_plane(0, axis_of(a), index, frame, l, None).unwrap();
        let want = f64s(&p["values"]);
        assert_eq!(t.buf.len(), want.len());
        let mut nonzero = 0;
        for (n, w) in want.iter().enumerate() {
            let (got, w) = (t.buf.value(n), *w as f32);
            let ulps = (got.to_bits() as i64).abs_diff(w.to_bits() as i64);
            assert!(ulps <= 1, "L{l} axis {a} index {index} value {n}: {got:e} vs {w:e}");
            nonzero += usize::from(w > 0.0);
        }
        assert!(nonzero > 0, "L{l} axis {a}: all values below the floor");
    }
}

fn compare_rupture(store: &Hdf5Store, py: &Value) {
    let Some(r) = store.rupture() else {
        assert!(py.is_null());
        return;
    };
    assert_eq!(r.slip_time_s, f64s(&py["slip_time_s"]));
    assert_eq!(r.slip_max_m, py["slip_max_m"].as_f64().unwrap());
    assert_eq!(r.hypocentre_km.to_vec(), f64s(&py["hypocentre_km"]));
    assert_eq!(r.moment_time_s, f64s(&py["moment_time_s"]));
    assert_eq!(r.moment_rate, f64s(&py["moment_rate"]));
    assert_eq!(r.m0_generator_nm, py["m0_nm"]["generator"].as_f64().unwrap());
    match py["m0_nm"].get("sw4") {
        Some(v) => assert_eq!(r.m0_sw4_nm, v.as_f64().unwrap()),
        None => assert!(!r.m0_sw4_nm.is_finite()),
    }
    let segs = py["segments"].as_array().unwrap();
    assert_eq!(r.segments.len(), segs.len());
    let f32s = |v: &Value| -> Vec<f32> { f64s(v).into_iter().map(|x| x as f32).collect() };
    let u32s = |v: &Value| -> Vec<u32> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
    };
    for (s, p) in r.segments.iter().zip(segs) {
        assert_eq!(s.name, p["name"].as_str().unwrap(), "segment order");
        assert_eq!(s.quad_vertices_km.concat(), f32s(&p["quad_vertices_km"]));
        assert_eq!(s.triangles.concat(), u32s(&p["triangles"]));
        assert_eq!(s.cell_ij.concat(), u32s(&p["cell_ij"]));
        assert_eq!(s.slip_m, f32s(&p["slip_m"]));
        assert_eq!(s.final_slip_m, f32s(&p["final_slip_m"]));
        assert_eq!(s.onset_s, f32s(&p["onset_s"]));
        let iso = &s.isochrones;
        assert_eq!(iso.level_s, f64s(&p["isochrone_level_s"]));
        assert_eq!(iso.polylines.concat(), f32s(&p["isochrone_polylines"]));
        let lengths: Vec<u32> = iso.offsets.windows(2).map(|w| w[1] - w[0]).collect();
        assert_eq!(lengths, u32s(&p["isochrone_lengths"]));
    }
}

#[test]
fn single_equals_python_reader() {
    let store = Hdf5Store::open(&fixture("fake_single")).unwrap();
    compare_with_python(&store, single_py());
}

#[test]
fn multigrid_grid0_equals_python_reader() {
    let path = fixture("fake_multigrid");
    let store = Hdf5Store::open(&path).unwrap();
    compare_with_python(&store, &python("python_expect.py", &path, "0,4,7", "multigrid"));
}

#[test]
fn local_store_equals_python_reader() {
    let Some(path) = scratch("local.svs.h5") else { return };
    let store = Hdf5Store::open(&path).unwrap();
    let py = python("python_expect.py", &path, "0,125,249", "local");
    assert!(!py["material"].is_null(), "the local store has material");
    compare_with_python(&store, &py);
}

#[test]
fn rch_store_equals_python_reader() {
    let Some(path) = scratch("rch.svs.h5") else { return };
    let store = Hdf5Store::open(&path).unwrap();
    let m = store.meta();
    assert_eq!(m.levels.len(), 2);
    assert!(m.curvilinear);
    assert_eq!((m.time_stride, m.time_aggregate.as_str()), (1, "none"));
    let py = python("python_expect.py", &path, "150", "rch");
    let decades = py["decades"].as_f64().unwrap();
    assert!(decades.fract() != 0.0, "RCH decades {decades} should be non-integer ");
    assert!(!py["material"].is_null(), "the RCH store has material");
    assert!(m.vs_range_m_s.is_some());
    compare_with_python(&store, &py);
    assert!(libhdf5_problems(&store, &path, false).is_empty());
}

#[test]
fn rch_small_is_an_envelope() {
    let Some(path) = scratch("rch_small.svs.h5") else { return };
    let store = Hdf5Store::open(&path).unwrap();
    let m = store.meta();
    assert_eq!(m.time_aggregate, "max");
    assert!(m.time_stride > 1);
    assert!(libhdf5_problems(&store, &path, false).is_empty());
}

/// `read_grid_plane` touches exactly the chunks the plane intersects; `read_grid_frame`
/// all of a frame's; `read_surface` none of the volume's. Every grid, every stored level.
fn culling(store: &Hdf5Store) {
    store.log_chunks(true);
    for (n, g) in store.meta().grids.iter().enumerate() {
        let gn = n as u8;
        for level in 0..g.levels.len() as u8 {
            let shape = store.grid_level_shape(gn, level);
            if shape == [0; 3] {
                continue;
            }
            let vpath = paths::grids_volume(n as u32, level.into());
            let (grid, chunk) = store.chunk_layout_of(&vpath).unwrap();
            for axis in [Axis::X, Axis::Y, Axis::Z] {
                let a = axis.index();
                let mut indices = vec![0, shape[a] / 2, shape[a] - 1];
                if shape[a] > chunk[a] {
                    indices.extend([chunk[a] - 1, chunk[a]]);
                }
                for index in indices {
                    store.take_chunk_log();
                    store.reset_io_stats();
                    store.read_grid_plane(gn, axis, index, 3, level, None).unwrap();
                    let got: BTreeSet<_> = store.take_chunk_log().into_iter().collect();
                    let mut want = BTreeSet::new();
                    for ci in 0..grid[0] {
                        for cj in 0..grid[1] {
                            for ck in 0..grid[2] {
                                if [ci, cj, ck][a] == index / chunk[a] {
                                    let lin = (ci * grid[1] + cj) * grid[2] + ck;
                                    want.insert((vpath.clone(), 3, lin));
                                }
                            }
                        }
                    }
                    assert_eq!(got, want, "grid {n} L{level} {axis:?} {index}");
                    let stats = store.io_stats();
                    assert_eq!(stats.chunks as usize, want.len());
                    assert_eq!(stats.values as usize, want.len() * chunk.iter().product::<usize>());
                }
            }
            store.take_chunk_log();
            store.read_grid_frame(gn, level, 4).unwrap();
            let got = store.take_chunk_log();
            assert_eq!(got.len(), grid.iter().product::<usize>());
            assert!(got.iter().all(|(p, f, _)| *p == vpath && *f == 4));
        }
    }
    for level in 0..store.meta().levels.len() as u8 {
        store.take_chunk_log();
        store.read_surface(4, level, None).unwrap();
        let s = paths::surface(level.into());
        assert!(store.take_chunk_log().iter().all(|(p, _, _)| *p == s));
    }
    store.log_chunks(false);
}

#[test]
fn culling_local() {
    let Some(path) = scratch("local.svs.h5") else { return };
    let store = Hdf5Store::open(&path).unwrap();
    let v = paths::grids_volume(0, 0);
    assert_eq!(store.chunk_layout_of(&v).unwrap().0, [3, 3, 3]);
    culling(&store);
}

#[test]
fn culling_rch() {
    let Some(path) = scratch("rch.svs.h5") else { return };
    culling(&Hdf5Store::open(&path).unwrap());
}

#[test]
fn culling_fixtures() {
    culling(&Hdf5Store::open(&fixture("fake_single")).unwrap());
    culling(&Hdf5Store::open(&fixture("fake_multigrid")).unwrap());
}

// --- corrupted copies ------------------------------------------------------------------

fn copy_fixture(tag: &str) -> PathBuf {
    let p = tmp_dir(tag).join("store.svs.h5");
    std::fs::copy(fixture("fake_single"), &p).unwrap();
    p
}

fn table_path(ds: &str) -> String {
    // The chunk-table prefix as the format documents it (`format.CHUNK_TABLE_PREFIX`).
    format!("/index{ds}")
}

/// Every coded dataset's chunk table (as the reader maps it) against libhdf5's own chunk
/// index (16 chunks per dataset, every chunk with `deep`). With `deep`, also a decode of
/// everything the reader serves (libhdf5 cannot decode the zstd chunks without the filter
/// plugin, so the deep pass proves each chunk decodes to its full size rather than
/// comparing bytes). Returns the problems found.
fn libhdf5_problems(store: &Hdf5Store, path: &Path, deep: bool) -> Vec<String> {
    fn tables(g: &hdf5::Group, out: &mut Vec<String>) {
        out.extend(g.datasets().unwrap().iter().map(|d| d.name()));
        for sub in g.groups().unwrap() {
            tables(&sub, out);
        }
    }
    let file = hdf5::File::open(path).unwrap();
    let mut names = Vec::new();
    tables(&file.group("/index").unwrap(), &mut names);
    let mut problems = Vec::new();
    let mut checked = 0;
    for name in &names {
        let ds_path = name.strip_prefix("/index").unwrap();
        let Some((grid, chunk)) = store.chunk_layout_of(ds_path) else { continue };
        checked += 1;
        let timed = file.dataset(name).unwrap().shape()[0] > 1;
        let ds = file.dataset(ds_path).unwrap();
        // libhdf5 walks its chunk index per lookup: every chunk when deep, else 16 spread out.
        let total = ds.num_chunks().unwrap();
        let indices: Vec<usize> = if deep {
            (0..total).collect()
        } else {
            (0..16).map(|n| n * (total - 1) / 15).collect()
        };
        for index in indices {
            let info = ds.chunk_info(index).unwrap();
            let off: Vec<usize> = info.offset.iter().map(|&o| o as usize).collect();
            let t = usize::from(timed);
            let frame = if timed { off[0] } else { 0 };
            let mut cid = [0usize; 3];
            for (a, &o) in off[t..].iter().enumerate() {
                cid[a] = o / chunk[a];
            }
            let lin = (cid[0] * grid[1] + cid[1]) * grid[2] + cid[2];
            let row = store.chunk_table_row(ds_path, frame, lin);
            if row != Some([info.addr, info.size]) {
                problems.push(format!(
                    "{ds_path}: chunk {off:?}: table {row:?} != libhdf5 ({}, {})",
                    info.addr, info.size
                ));
            }
        }
    }
    assert!(checked > 0, "no coded dataset has a table under /index");
    if deep {
        let m = store.meta();
        let (nt, nl) = (m.frame_times_s.len(), m.levels.len() as u8);
        let mut note = |what: String, r: Result<TexFrame, StoreError>| match r {
            Ok(_) | Err(StoreError::Absent(_) | StoreError::OutOfRange(_)) => {}
            Err(e) => problems.push(format!("{what}: {e}")),
        };
        note("surface peak".into(), store.read_surface_peak());
        for level in 0..nl {
            for frame in 0..nt {
                note(
                    format!("surface L{level} frame {frame}"),
                    store.read_surface(frame, level, None),
                );
            }
        }
        for (g, grid) in m.grids.iter().enumerate() {
            let g = g as u8;
            for level in 0..grid.levels.len() as u8 {
                note(
                    format!("grid {g} peak L{level}"),
                    store.read_grid_static(g, StaticField::PeakMag, level),
                );
                for frame in 0..nt {
                    note(
                        format!("grid {g} L{level} frame {frame}"),
                        store.read_grid_frame(g, level, frame),
                    );
                }
            }
        }
    }
    problems
}

fn open_err(p: &Path) -> StoreError {
    match Hdf5Store::open(p) {
        Ok(_) => panic!("{} opened", p.display()),
        Err(e) => e,
    }
}

#[test]
fn corrupt_truncated() {
    let p = copy_fixture("trunc");
    let len = std::fs::metadata(&p).unwrap().len();
    for cut in [len / 2, len - 100, 1000] {
        std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(cut).unwrap();
        let e = open_err(&p);
        assert!(
            matches!(e, StoreError::Hdf5(_) | StoreError::Invalid(_) | StoreError::Io { .. }),
            "{e}"
        );
    }
}

#[test]
fn corrupt_missing_chunk_table() {
    let p = copy_fixture("notable");
    hdf5::File::open_rw(&p).unwrap().unlink(&table_path(&paths::grids_volume(0, 1))).unwrap();
    let e = open_err(&p);
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("missing chunk table")), "{e}");
}

/// Chunk tables are read from the map and checked on first use: a row outside the
/// file does not fail the open, it fails the read that needs it (typed), other frames
/// still read, and the libhdf5 comparison reports it.
#[test]
fn corrupt_row_out_of_bounds() {
    let p = copy_fixture("oob");
    let len = std::fs::metadata(&p).unwrap().len();
    let vol0 = paths::grids_volume(0, 0);
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        let ds = f.dataset(&table_path(&vol0)).unwrap();
        let mut t = ds.read_raw::<u64>().unwrap();
        let cpf = ds.shape()[1];
        t[2 * 7 * cpf] = len - 10; // frame 7, chunk 0: offset near the end, size past it
        ds.write_raw(&t).unwrap();
    }
    let store = Hdf5Store::open(&p).expect("open checks rows lazily");
    let clean = Hdf5Store::open(&fixture("fake_single")).unwrap();
    let e = store.read_grid_frame(0, 0, 7).unwrap_err();
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("outside the file")), "{e}");
    assert!(e.to_string().contains("frame 7, chunk 0"), "{e}");
    assert_eq!(
        store.read_grid_frame(0, 0, 6).unwrap().buf,
        clean.read_grid_frame(0, 0, 6).unwrap().buf
    );
    let problems = libhdf5_problems(&store, &p, true);
    assert!(problems.iter().any(|m| m.contains("outside the file")), "{problems:?}");
    assert!(problems.iter().any(|m| m.contains("libhdf5")), "{problems:?}");
}

/// The rows the reader uses (mapped from the file) are the table HDF5 holds.
#[test]
fn mapped_chunk_tables_match_hdf5() {
    let p = fixture("fake_single");
    let store = Hdf5Store::open(&p).unwrap();
    let f = hdf5::File::open(&p).unwrap();
    for ds_path in [paths::grids_volume(0, 0), paths::grids_volume(0, 1)] {
        let ds = f.dataset(&table_path(&ds_path)).unwrap();
        let (frames, cpf) = (ds.shape()[0], ds.shape()[1]);
        let t = ds.read_raw::<u64>().unwrap();
        for frame in 0..frames {
            for chunk in 0..cpf {
                let n = 2 * (frame * cpf + chunk);
                let row = store.chunk_table_row(&ds_path, frame, chunk).unwrap();
                assert_eq!(row, [t[n], t[n + 1]], "{ds_path} frame {frame} chunk {chunk}");
            }
        }
    }
    assert!(libhdf5_problems(&store, &p, false).is_empty());
}

#[test]
fn corrupt_unknown_codec() {
    let p = copy_fixture("codec");
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        let ds = f.dataset(&paths::grids_volume(0, 0)).unwrap();
        ds.delete_attr("codec").unwrap();
        let v: hdf5::types::VarLenUnicode = "lz4".parse().unwrap();
        ds.new_attr::<hdf5::types::VarLenUnicode>()
            .create("codec")
            .unwrap()
            .write_scalar(&v)
            .unwrap();
    }
    let e = open_err(&p);
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("unknown codec")), "{e}");
}

/// a misspelt stage, a k difference on a surface and a bad or missing code step are
/// typed errors.
#[test]
fn corrupt_codec_stage_predictor_and_step() {
    let set_str = |p: &Path, name: &str, value: &str| {
        let f = hdf5::File::open_rw(p).unwrap();
        let ds = f.dataset(&paths::grids_volume(0, 1)).unwrap();
        ds.delete_attr(name).unwrap();
        let v: hdf5::types::VarLenUnicode = value.parse().unwrap();
        ds.new_attr::<hdf5::types::VarLenUnicode>().create(name).unwrap().write_scalar(&v).unwrap();
    };
    let p = copy_fixture("stage");
    set_str(&p, "codec", "idiff+jdif+zstd");
    let e = open_err(&p);
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("unknown stage")), "{e}");
    let p = copy_fixture("kdiff2d");
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        let ds = f.dataset(&paths::surface(0)).unwrap();
        ds.delete_attr("codec").unwrap();
        let v: hdf5::types::VarLenUnicode = "kdiff+zstd".parse().unwrap();
        ds.new_attr::<hdf5::types::VarLenUnicode>()
            .create("codec")
            .unwrap()
            .write_scalar(&v)
            .unwrap();
    }
    let e = open_err(&p);
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("2-D")), "{e}");
    let p = copy_fixture("step");
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        let ds = f.dataset(&paths::grids_volume(0, 1)).unwrap();
        let _ = ds.delete_attr("code_step");
        ds.new_attr::<i64>().create("code_step").unwrap().write_scalar(&4i64).unwrap();
    }
    let e = open_err(&p);
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("code_step")), "{e}");
    let p = copy_fixture("nostep");
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        f.dataset(&paths::grids_volume(0, 1)).unwrap().delete_attr("code_step").unwrap();
    }
    let e = open_err(&p);
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("code_step")), "{e}");
}

#[test]
fn corrupt_wrong_dtype() {
    let p = copy_fixture("dtype");
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        let path = table_path(&paths::surface(0));
        let shape = f.dataset(&path).unwrap().shape();
        f.unlink(&path).unwrap();
        let ds = f.new_dataset::<f64>().shape(shape.clone()).create(path.as_str()).unwrap();
        ds.write_raw(&vec![0.0f64; shape.iter().product()]).unwrap();
    }
    let e = open_err(&p);
    assert!(matches!(&e, StoreError::Invalid(m) if m.contains("dtype")), "{e}");
}

#[test]
fn corrupt_format_version() {
    let p = copy_fixture("version");
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        f.delete_attr("format_version").unwrap();
        f.new_attr::<i64>().create("format_version").unwrap().write_scalar(&1i64).unwrap();
    }
    let e = open_err(&p);
    assert!(matches!(e, StoreError::UnsupportedVersion { found: 1, .. }), "{e}");
}

#[test]
fn corrupt_chunk_bytes() {
    let p = copy_fixture("bytes");
    let [offset, size] =
        Hdf5Store::open(&p).unwrap().chunk_table_row(&paths::grids_volume(0, 0), 5, 0).unwrap();
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::Start(offset)).unwrap();
        f.write_all(&vec![0xA5; size as usize]).unwrap();
    }
    let store = Hdf5Store::open(&p).unwrap();
    assert!(matches!(store.read_grid_frame(0, 0, 5), Err(StoreError::Decode(_))));
    assert!(matches!(store.read_grid_plane(0, Axis::Z, 3, 5, 0, None), Err(StoreError::Decode(_))));
    assert!(store.read_grid_frame(0, 0, 6).is_ok());
    let problems = libhdf5_problems(&store, &p, true);
    assert_eq!(problems.len(), 1, "{problems:?}");
}

/// RCH's relief is read with its pyramid and the per-layer weight (1 at the surface, 0 at
/// the flat bottom).
#[test]
fn topography_rch() {
    let Some(path) = scratch("rch.svs.h5") else { return };
    let store = Hdf5Store::open(&path).unwrap();
    let t = store.topography().expect("RCH is curvilinear");
    let [lo, hi] = t.elevation_range_m();
    assert!((15.0..30.0).contains(&lo) && (2400.0..2700.0).contains(&hi), "{lo} {hi}");
    assert_eq!(t.levels[0].shape, [401, 451]);
    assert_eq!(t.levels[1].shape, [201, 226]);
    assert!((t.layer_weight[0] - 1.0).abs() < 1e-4);
    assert!(t.layer_weight[76].abs() < 1e-3);
    let g = store.meta().grid;
    let b = t.displace_km(g.node_world_km([200, 200, 76]));
    assert!((b.z + 14.0).abs() < 0.01, "bottom at {b}");
}

/// Malformed offsets and names are `StoreError::Context`.
#[test]
fn context_errors_are_typed() {
    type Corrupt = fn(&hdf5::Dataset);
    let cases: [(&str, &str, Corrupt); 3] = [
        ("ctxoff", "/context/places/name_offsets", |ds| {
            let mut v = ds.read_raw::<u32>().unwrap();
            v[1] = v[2] + 1; // decreasing
            ds.write_raw(&v).unwrap();
        }),
        ("ctxutf8", "/context/places/name_utf8", |ds| {
            let mut v = ds.read_raw::<u8>().unwrap();
            v[0] = 0xff;
            ds.write_raw(&v).unwrap();
        }),
        ("ctxline", "/context/lines/lake/offsets", |ds| {
            let mut v = ds.read_raw::<u32>().unwrap();
            let n = v.len();
            v[n - 1] += 7; // past the vertices
            ds.write_raw(&v).unwrap();
        }),
    ];
    for (tag, path, corrupt) in cases {
        let p = copy_fixture(tag);
        {
            let f = hdf5::File::open_rw(&p).unwrap();
            corrupt(&f.dataset(path).unwrap());
        }
        let e = open_err(&p);
        assert!(matches!(e, StoreError::Context(_)), "{tag}: {e}");
    }
    // Without the group: no context, the store opens.
    let p = copy_fixture("ctxnone");
    hdf5::File::open_rw(&p).unwrap().unlink("/context").unwrap();
    assert!(Hdf5Store::open(&p).unwrap().context().is_none());
}

/// The RCH store's context (skipped when absent).
#[test]
fn context_rch() {
    let Some(path) = scratch("rch.svs.h5") else { return };
    let s = svs_store::scene_info(&Hdf5Store::open(&path).unwrap()).context_summary.unwrap();
    assert_eq!((s.towns, s.stations), (18, 4));
    assert_eq!(s.lines.get("lake"), Some(&22));
    assert_eq!(s.lines.get("river"), Some(&162));
    assert_eq!(s.lines.get("basin"), Some(&9));
    assert_eq!(s.basin_names, ["Wanaka", "Wakatipu"]);
}

/// The relief grid inflated in parallel from the map equals libhdf5's read: the
/// one-chunk fixture always, and the multi-chunk (edge-clipped) real store when present.
#[test]
fn parallel_relief_read_matches_hdf5() {
    let candidates = [fixture("fake_multigrid"), root().join(".scratch/stores/rch_parent.svs.h5")];
    let mut checked = 0;
    for p in candidates.iter().filter(|p| p.exists()) {
        let store = Hdf5Store::open(p).unwrap();
        let topo = store.topography().expect("relief");
        let f = hdf5::File::open(p).unwrap();
        let want =
            f.dataset(&paths::grid_surface_elevation_m()).unwrap().read_raw::<f32>().unwrap();
        assert_eq!(topo.levels[0].elevation_m, want, "{}", p.display());
        checked += 1;
    }
    assert!(checked >= 1);
}
