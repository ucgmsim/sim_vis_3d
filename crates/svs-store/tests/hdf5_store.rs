//! `Hdf5Store` against the two fixtures' sidecars (`fake_single`, `fake_multigrid`: points
//! in every grid, slab points, both sides of each interface, the depth-to-grid map, context
//! rows, the moment rate), chunk-level culling, two corrupted copies of `fake_single`, and,
//! opt-in, a real `.scratch/stores` store against the Python reference reader (`ViewStore`,
//! through `uv run python tests/python_expect.py`).

use proptest::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};
use svs_store::schema::paths;
use svs_store::{Axis, Hdf5Store, StaticField, StoreError, TexBuf, stack};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> PathBuf {
    root().join(format!("testdata/stores/{name}.svs.h5"))
}

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("svs-store-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn u(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

fn axis_of(n: usize) -> Axis {
    [Axis::X, Axis::Y, Axis::Z][n]
}

/// The axis plane `index` of a whole `[i][j][k]` frame.
fn slice_plane<T: Copy>(data: &[T], dims: [usize; 3], axis: usize, index: usize) -> Vec<T> {
    let mut out = Vec::new();
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                if [i, j, k][axis] == index {
                    out.push(data[(i * dims[1] + j) * dims[2] + k]);
                }
            }
        }
    }
    out
}

/// One sidecar point: a code (and its value) of a coded dataset, or the Vs a Vs code
/// decodes to. The surface peak, which the reader does not serve, is skipped.
fn check_point(store: &Hdf5Store, file: &hdf5::File, p: &Value) {
    let ds = p["dataset"].as_str().unwrap();
    let m = store.scene();
    let frame = || u(&p["frame"]);
    let mut t = None;
    if ds == paths::MATERIAL_VS_SURFACE_CODE {
        t = Some(store.read_grid_static(0, StaticField::SurfaceVs, 0));
    }
    for l in 0..4u8 {
        if ds == paths::surface(l.into()) {
            t = Some(store.read_surface(frame(), l, None));
        }
    }
    for (g, info) in m.grids.iter().enumerate() {
        let (n, gn) = (g as u32, g as u8);
        if ds == paths::grids_peak(n) {
            t = Some(store.read_grid_static(gn, StaticField::PeakMag, info.volume_finest_level));
        }
        if ds == paths::grids_peak_level0(n) {
            t = Some(store.read_grid_static(gn, StaticField::PeakMag, 0));
        }
        for l in 0..4u8 {
            if ds == paths::grids_volume(n, l.into()) {
                t = Some(store.read_grid_frame(gn, l, frame()));
            }
            if ds == paths::grids_material_vs_code(n, l.into()) {
                t = Some(store.read_grid_static(gn, StaticField::Vs, l));
            }
        }
    }
    let Some(t) = t else {
        assert_eq!(ds, paths::SURFACE_PEAK, "unexpected dataset");
        return;
    };
    let t = t.unwrap();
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

/// `/context` against the sidecar's rows (places, every line kind, names).
fn check_context(store: &Hdf5Store, e: &Value) {
    let Some(ctx) = store.scene().context.as_deref() else {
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
        assert_eq!(p.xy_km.to_vec(), f64s(&q["xy_km"]));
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
            let v: Vec<f64> = l.vertices_km.iter().flatten().copied().collect();
            let wv: Vec<f64> = w["vertices_km"].as_array().unwrap().iter().flat_map(f64s).collect();
            assert_eq!(v, wv);
        }
    }
    assert!(!ctx.attribution.is_empty());
}

fn check_moment_rate(store: &Hdf5Store, e: &Value) {
    let Some(r) = store.scene().rupture.as_deref() else {
        assert!(e.is_null(), "the sidecar has a moment rate, the store no rupture");
        return;
    };
    assert_eq!(r.moment_rate.len(), u(&e["length"]));
    assert_eq!(r.moment_time_s.len(), r.moment_rate.len());
    let head = f64s(&e["rate_n_m_s"]);
    assert_eq!(r.moment_rate[..head.len()], head[..]);
    assert_eq!(r.moment_time_s[..head.len()], f64s(&e["time_s"])[..]);
    let peak = u(&e["peak_index"]);
    assert_eq!(r.moment_rate[peak], e["peak_rate_n_m_s"].as_f64().unwrap());
    assert_eq!(r.moment_time_s[peak], e["peak_time_s"].as_f64().unwrap());
    assert_eq!(r.m0_generator_nm, e["m0_generator_nm"].as_f64().unwrap());
    assert_eq!(r.m0_sw4_nm, e["m0_sw4_nm"].as_f64().unwrap());
}

/// Everything a sidecar records; returns the open store for fixture-specific checks.
fn sidecar_matches(name: &str) -> Hdf5Store {
    let exp = json(&root().join(format!("testdata/stores/{name}.expected.json")));
    let path = fixture(name);
    let store = Hdf5Store::open(&path).unwrap();
    let file = hdf5::File::open(&path).unwrap();
    let m = store.scene();
    assert_eq!(m.levels.len(), u(&exp["surface_levels"]));
    assert_eq!(usize::from(m.volume_finest_level), u(&exp["volume_finest_level"]));
    let comp = store.read_surface(0, 0, None).unwrap().buf.companding().unwrap();
    assert_eq!(comp.vref, exp["vref"].as_f64().unwrap());
    assert_eq!(comp.vclip, exp["vclip"].as_f64().unwrap());
    assert_eq!(comp.decades, exp["decades"].as_f64().unwrap());
    let n = u(&exp["grid_count"]);
    assert_eq!(m.grids.len(), n);
    let mut k_offset = 0;
    for (g, e) in m.grids.iter().zip(exp["grids"].as_array().unwrap()) {
        assert_eq!(g.h_m(), e["h_m"].as_f64().unwrap());
        assert_eq!(g.grid.shape.to_vec(), usizes(&e["shape"]));
        assert_eq!(g.grid.origin_m.to_vec(), f64s(&e["origin_m"]));
        assert_eq!(g.curvilinear, e["curvilinear"].as_bool().unwrap());
        assert_eq!(usize::from(g.volume_finest_level), u(&e["volume_finest_level"]));
        assert_eq!(g.levels.len(), u(&e["levels"]));
        assert_eq!(g.depth_top_m, e["depth_top_m"].as_f64().unwrap());
        assert_eq!(g.depth_bottom_m, e["depth_bottom_m"].as_f64().unwrap());
        let nk = g.grid.shape[2];
        let slab = if g.volume_finest_level == 0 { nk } else { u(&e["level0_nk"]) };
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
    for g in 0..n as u32 {
        let v = paths::grids_volume(g, 0);
        assert!(points.iter().any(|p| p["dataset"] == v.as_str()), "no point in grid {g}");
    }
    for s in exp["slab_points"].as_array().unwrap() {
        let g = s["grid"].as_u64().unwrap() as u8;
        let nk0 = u(&s["level0_nk"]);
        assert_eq!(m.grids[usize::from(g)].level0_nk, nk0);
        check_point(&store, &file, &s["level0_last"]);
        check_point(&store, &file, &s["finest_below"]);
        // Level 0 below the slab is absent, never coarser.
        let below = store.read_grid_plane(g, Axis::Z, nk0, 0, 0, None);
        assert!(matches!(below, Err(StoreError::Absent(_))), "{below:?}");
        assert_eq!(store.read_grid_plane(g, Axis::X, 0, 0, 0, None).unwrap().dims[2], nk0);
    }
    for ip in exp["interface_points"].as_array().unwrap() {
        check_point(&store, &file, &ip["upper_last_layer"]);
        check_point(&store, &file, &ip["lower_first_layer"]);
    }
    for d in exp["depth_to_grid"].as_array().unwrap() {
        let z = d["z_m"].as_f64().unwrap();
        let (g, k) = stack::locate_depth(&m.grids, z);
        assert_eq!((g, k), (u(&d["grid"]), u(&d["k"])), "z = {z}");
    }
    check_context(&store, &exp["context"]);
    check_moment_rate(&store, &exp["moment_rate"]);
    assert!(matches!(store.read_grid_frame(n as u8, 0, 0), Err(StoreError::Absent(_))));
    culling(&store, &file);
    store
}

#[test]
fn single_matches_its_sidecar() {
    let store = sidecar_matches("fake_single");
    let m = store.scene();
    assert_eq!((m.levels[0].factors, m.levels[1].factors), ([1, 1, 1], [2, 2, 1]));
    assert_eq!((m.nt(), m.grid.shape, m.grid.h_m), (60, [40, 36, 20], [200.0; 3]));
    assert_eq!(m.georef.azimuth_deg, 30.0);
    assert!(!m.curvilinear && m.topography.is_none() && m.vs_range_m_s.is_some());
    let r = m.rupture.as_deref().unwrap();
    assert_eq!((r.segments.len(), r.hypocentre_segment.as_str()), (2, "alpha"));
    // The slab: level 0 for the leading layers, the coarser level whole.
    assert_eq!(store.read_grid_plane(0, Axis::X, 3, 0, 0, None).unwrap().dims, [1, 36, 16]);
    assert_eq!(store.read_grid_static(0, StaticField::PeakMag, 1).unwrap().dims, [20, 18, 20]);
    assert_eq!(store.read_grid_static(0, StaticField::Vs, 0).unwrap().dims, [40, 36, 16]);
    assert_eq!(store.read_grid_static(0, StaticField::SurfaceVs, 0).unwrap().dims, [40, 36, 1]);
    let parts = stack::parts(&m.grids);
    assert_eq!((parts.len(), parts[0].k_range[1]), (2, 15.5));
    assert!(parts[0].slab && !parts[1].slab);
    // Requests out of range are errors, not panics.
    for r in [
        store.read_grid_frame(0, 2, 0),
        store.read_grid_frame(0, 1, 60),
        store.read_grid_plane(0, Axis::Y, 36, 0, 0, None),
        store.read_grid_plane(0, Axis::Y, 18, 0, 1, None),
        store.read_surface(60, 0, None),
        store.read_surface(0, 2, None),
        store.read_grid_static(0, StaticField::Vs, 2),
        store.read_grid_static(0, StaticField::PeakMag, 2),
    ] {
        assert!(matches!(r, Err(StoreError::Other(_))), "{r:?}");
    }
}

#[test]
fn multigrid_matches_its_sidecar() {
    let s = sidecar_matches("fake_multigrid");
    let m = s.scene();
    assert!(m.grids[0].has_slab());
    assert_eq!(s.read_grid_plane(0, Axis::Y, 5, 0, 0, None).unwrap().dims, [41, 1, 4]);
    assert_eq!(s.read_grid_plane(1, Axis::X, 3, 0, 0, None).unwrap().dims, [1, 19, 4]);
    let c0 = s.read_grid_frame(0, 1, 5).unwrap().buf.companding().unwrap();
    let c1 = s.read_grid_frame(1, 0, 5).unwrap().buf.companding().unwrap();
    let c2 = s.read_grid_frame(2, 0, 5).unwrap().buf.companding().unwrap();
    assert!(c0 == c1 && c1 == c2, "one companding");
    assert_eq!((m.grid.shape, m.parts().len()), ([41, 37, 14], 4));
    // The stacked scene: the relief remaps depth.
    let t = m.topography.as_deref().expect("stack relief");
    let lower = &m.grids[1];
    let p = t.displace_km(m.grid.node_world_km([0, 0, lower.k_offset + 1]));
    assert!((p.z + lower.layer_depth_m[1] / 1000.0).abs() < 1e-6, "{p}");
    // The relief grid, inflated in parallel from the map, is libhdf5's.
    let f = hdf5::File::open(fixture("fake_multigrid")).unwrap();
    let want = f.dataset(paths::GRID_SURFACE_ELEVATION_M).unwrap().read_raw::<f32>().unwrap();
    assert_eq!(t.levels[0].elevation_m, want);
}

/// A plane read decodes exactly the chunks the plane intersects, a frame read all of a
/// frame's. Every grid, every stored level.
fn culling(store: &Hdf5Store, file: &hdf5::File) {
    for (n, g) in store.scene().grids.iter().enumerate() {
        let gn = n as u8;
        for level in 0..g.levels.len() as u8 {
            let Ok(ds) = file.dataset(&paths::grids_volume(n as u32, level.into())) else {
                continue;
            };
            let (shape, chunk) = (&ds.shape()[1..], &ds.chunk().unwrap()[1..]);
            let grid: Vec<usize> = (0..3).map(|a| shape[a].div_ceil(chunk[a])).collect();
            let per_chunk: usize = chunk.iter().product();
            for a in 0..3 {
                let mut indices = vec![0, shape[a] / 2, shape[a] - 1];
                if shape[a] > chunk[a] {
                    indices.extend([chunk[a] - 1, chunk[a]]);
                }
                for index in indices {
                    store.reset_io_stats();
                    store.read_grid_plane(gn, axis_of(a), index, 3, level, None).unwrap();
                    let want = grid.iter().product::<usize>() / grid[a];
                    let stats = store.io_stats();
                    assert_eq!(stats.chunks as usize, want, "grid {n} L{level} axis {a} {index}");
                    assert_eq!(stats.values as usize, want * per_chunk);
                }
            }
            store.reset_io_stats();
            store.read_grid_frame(gn, level, 4).unwrap();
            assert_eq!(store.io_stats().chunks as usize, grid.iter().product::<usize>());
        }
    }
}

fn copy_fixture(tag: &str) -> PathBuf {
    let p = tmp_dir(tag).join("store.svs.h5");
    std::fs::copy(fixture("fake_single"), &p).unwrap();
    p
}

#[test]
fn corrupt_truncated() {
    let p = copy_fixture("trunc");
    let len = std::fs::metadata(&p).unwrap().len();
    for cut in [len / 2, len - 100, 1000] {
        std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(cut).unwrap();
        assert!(Hdf5Store::open(&p).is_err(), "opened cut at {cut}");
    }
}

/// A chunk-table row outside the file fails the read that needs it, not the open; other
/// frames still read.
#[test]
fn corrupt_row_out_of_bounds() {
    let p = copy_fixture("oob");
    let len = std::fs::metadata(&p).unwrap().len();
    {
        let f = hdf5::File::open_rw(&p).unwrap();
        let ds = f.dataset(&format!("/index{}", paths::grids_volume(0, 0))).unwrap();
        let mut t = ds.read_raw::<u64>().unwrap();
        let cpf = ds.shape()[1];
        t[2 * 7 * cpf] = len - 10; // frame 7, chunk 0: offset near the end, size past it
        ds.write_raw(&t).unwrap();
    }
    let store = Hdf5Store::open(&p).expect("rows are checked on use");
    let clean = Hdf5Store::open(&fixture("fake_single")).unwrap();
    let e = store.read_grid_frame(0, 0, 7).unwrap_err().to_string();
    assert!(e.contains("outside the file") && e.contains("frame 7, chunk 0"), "{e}");
    let frame6 = |s: &Hdf5Store| s.read_grid_frame(0, 0, 6).unwrap().buf;
    assert_eq!(frame6(&store), frame6(&clean));
}

/// Replaces a dataset of a store copy by `edit` of its contents (which may change its
/// length).
fn rewrite<T: hdf5::H5Type + Clone>(p: &Path, path: &str, edit: impl FnOnce(&mut Vec<T>)) {
    let f = hdf5::File::open_rw(p).unwrap();
    let mut v = f.dataset(path).unwrap().read_raw::<T>().unwrap();
    edit(&mut v);
    f.unlink(path).unwrap();
    f.new_dataset_builder().with_data(&v).create(path).unwrap();
}

/// A coded chunk whose bytes are not what its row promises (another length, or not
/// zstd) fails the read that needs it with an error, not a panic; other frames still
/// read.
#[test]
fn corrupt_chunk() {
    let table = format!("/index{}", paths::grids_volume(0, 0));
    let chunk = hdf5::File::open(fixture("fake_single"))
        .unwrap()
        .dataset(&paths::grids_volume(0, 0))
        .unwrap()
        .chunk()
        .unwrap();
    let len: usize = chunk[1..].iter().product();
    let short = zstd::bulk::compress(&vec![1u8; len - 1], 3).unwrap();
    let long = zstd::bulk::compress(&vec![1u8; len + 1], 3).unwrap();
    let clean = Hdf5Store::open(&fixture("fake_single")).unwrap();
    let frame6 = |s: &Hdf5Store| s.read_grid_frame(0, 0, 6).unwrap().buf;
    for (tag, frame, want) in [
        ("short", Some(&short), "bytes, expected"),
        ("long", Some(&long), "bytes, expected"),
        ("notzstd", None, "zstd"),
    ] {
        let p = copy_fixture(tag);
        let (offset, size) = {
            let f = hdf5::File::open_rw(&p).unwrap();
            let ds = f.dataset(&table).unwrap();
            let mut t = ds.read_raw::<u64>().unwrap();
            let row = 2 * 7 * ds.shape()[1]; // frame 7, chunk 0
            if let Some(frame) = frame {
                assert!(frame.len() as u64 <= t[row + 1], "{tag}: the frame fits in place");
                t[row + 1] = frame.len() as u64;
                ds.write_raw(&t).unwrap();
            }
            (t[row], t[row + 1])
        };
        let bytes = frame.cloned().unwrap_or_else(|| vec![0xa5; size as usize]);
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
            f.seek(SeekFrom::Start(offset)).unwrap();
            f.write_all(&bytes).unwrap();
        }
        let store = Hdf5Store::open(&p).unwrap();
        for r in [store.read_grid_frame(0, 0, 7), store.read_grid_plane(0, Axis::Z, 0, 7, 0, None)]
        {
            let e = r.unwrap_err();
            assert!(matches!(e, StoreError::Other(_)), "{tag}: {e:?}");
            assert!(e.to_string().contains(want), "{tag}: {e}");
        }
        assert_eq!(frame6(&store), frame6(&clean), "{tag}");
    }
}

/// A malformed `/context` (offsets that do not partition their data, a name that is not
/// UTF-8, per-line arrays of the wrong length) fails the open with an error naming it.
#[test]
fn corrupt_context() {
    const NAME_OFFSETS: &str = "/context/places/name_offsets";
    type Edit = Box<dyn Fn(&Path)>;
    let u32s = |path: &'static str, edit: fn(&mut Vec<u32>)| -> Edit {
        Box::new(move |p: &Path| rewrite::<u32>(p, path, edit))
    };
    let u8s = |path: &'static str, edit: fn(&mut Vec<u8>)| -> Edit {
        Box::new(move |p: &Path| rewrite::<u8>(p, path, edit))
    };
    let cases: [(&str, Edit, &str); 6] = [
        ("count", u32s(NAME_OFFSETS, |o| o.truncate(o.len() - 1)), "bad offsets"),
        ("first", u32s(NAME_OFFSETS, |o| o[0] = 1), "bad offsets"),
        ("decrease", u32s(NAME_OFFSETS, |o| o[1] = o[2] + 1), "bad offsets"),
        ("utf8", u8s("/context/places/name_utf8", |u| u[0] = 0xff), "not valid UTF-8"),
        (
            "vertices",
            u32s("/context/lines/coast/offsets", |o| *o.last_mut().unwrap() += 1),
            "bad offsets",
        ),
        ("closed", u8s("/context/lines/coast/closed", |c| c.push(0)), "entries for"),
    ];
    for (tag, edit, want) in cases {
        let p = copy_fixture(&format!("context-{tag}"));
        edit(&p);
        let e = Hdf5Store::open(&p).err().unwrap_or_else(|| panic!("{tag}: opened"));
        assert!(e.to_string().contains(want), "{tag}: {e}");
    }
}

/// A read on either fixture and a crop of it, as fractions mapped onto valid extents:
/// `[lo, hi)` per lateral axis with lo < the extent and hi up to 2 past it (clamped).
fn read_and_crop() -> impl Strategy<Value = (&'static str, [f64; 5], [[f64; 2]; 2])> {
    let frac = || 0.0..1.0f64;
    (
        prop::sample::select(vec!["fake_single", "fake_multigrid"]),
        [frac(), frac(), frac(), frac(), frac()],
        [[frac(), frac()], [frac(), frac()]],
    )
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// A cropped read is the crop's region of the uncropped read, for planes on every
    /// axis of every grid and level, and the surface.
    #[test]
    fn cropped_read_equals_whole((name, r, c) in read_and_crop()) {
        let store = Hdf5Store::open(&fixture(name)).unwrap();
        let m = store.scene();
        let pick = |f: f64, n: usize| ((f * n as f64) as usize).min(n - 1);
        let surface = r[0] < 0.25;
        let g = pick(r[1], m.grids.len());
        let levels = if surface { m.levels.len() } else { m.grids[g].levels.len() };
        let level = pick(r[2], levels) as u8;
        let frame = pick(r[3], m.nt());
        let axis = if surface { 2 } else { pick(r[4], 3) };
        let read = |crop| -> svs_store::Result<svs_store::TexFrame> {
            if surface {
                store.read_surface(frame, level, crop)
            } else {
                // The plane in the middle of the axis.
                let mid = store.read_grid_plane(g as u8, Axis::X, 0, frame, level, None)?.dims;
                let n = if axis == 0 { m.grids[g].levels[usize::from(level)].shape[0] } else { mid[axis] };
                store.read_grid_plane(g as u8, axis_of(axis), n / 2, frame, level, crop)
            }
        };
        let whole = match read(None) {
            Err(StoreError::Absent(_)) => return Ok(()),
            w => w.unwrap(),
        };
        let crop: svs_store::Crop = std::array::from_fn(|a| {
            let n = whole.dims[a];
            let lo = pick(c[a][0], n);
            let hi = lo + 1 + pick(c[a][1], n + 2 - lo);
            [lo as u32, hi as u32]
        });
        let cropped = read(Some(crop)).unwrap();
        let (codes, dims) = (whole.buf.codes().unwrap().0, whole.dims);
        let inside = |n: usize, a: usize| a == axis || a == 2 || (crop[a][0] as usize..crop[a][1] as usize).contains(&n);
        let mut want = Vec::new();
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    if inside(i, 0) && inside(j, 1) {
                        want.push(codes[(i * dims[1] + j) * dims[2] + k]);
                    }
                }
            }
        }
        let clamp = |a: usize| (crop[a][1] as usize).min(dims[a]) - crop[a][0] as usize;
        let want_dims = std::array::from_fn(|a| if a == axis || a == 2 { dims[a] } else { clamp(a) });
        prop_assert_eq!(cropped.dims, want_dims);
        prop_assert!(cropped.buf.codes().unwrap().0 == &want[..]);
    }
}

/// Opt-in (`SVS_PYTHON_EXPECT=local.svs.h5`, a store under `.scratch/stores`): every grid
/// of a real store against the Python reference reader (planes at every chunk boundary,
/// decoded values, peaks, layer depths, the depth-to-grid map, surfaces, Vs, rupture).
#[test]
fn real_store_equals_python_reader() {
    let Ok(name) = std::env::var("SVS_PYTHON_EXPECT") else {
        eprintln!("skipping: set SVS_PYTHON_EXPECT to a store under .scratch/stores");
        return;
    };
    let path = root().join(".scratch/stores").join(&name);
    let store = Hdf5Store::open(&path).unwrap();
    let m = store.scene();
    let frames = [0, m.nt() / 2];
    let out = tmp_dir("python").join("expect.json");
    let status = std::process::Command::new("uv")
        .current_dir(root())
        .args(["run", "--quiet", "python"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/python_expect.py"))
        .args([&path, &out])
        .arg(format!("{},{}", frames[0], frames[1]))
        .status()
        .expect("`uv` on PATH (run the tests inside `nix develop`)");
    assert!(status.success(), "python_expect.py failed for {}", path.display());
    let py = json(&out);

    let codes = |t: &svs_store::TexFrame| t.buf.codes().unwrap().0.to_vec();
    let u8s = |v: &Value| -> Vec<u8> { usizes(v).into_iter().map(|c| c as u8).collect() };
    for s in py["surfaces"].as_array().unwrap() {
        let t = store.read_surface(u(&s["frame"]), u(&s["level"]) as u8, None).unwrap();
        assert!(codes(&t) == u8s(&s["codes"]), "surface {}", s["level"]);
    }
    let pg = py["grids"].as_array().unwrap();
    assert_eq!(m.grids.len(), pg.len());
    for (g, e) in m.grids.iter().zip(pg) {
        let n = g.n;
        assert_eq!(g.grid.shape.to_vec(), usizes(&e["shape"]));
        assert_eq!(g.level0_nk, u(&e["level0_nk"]));
        assert_eq!(usize::from(g.volume_finest_level), u(&e["volume_finest_level"]));
        assert_eq!(
            (g.depth_top_m, g.depth_bottom_m),
            (e["depth_top_m"].as_f64().unwrap(), e["depth_bottom_m"].as_f64().unwrap())
        );
        for (k, d) in f64s(&e["layer_depth_m"]).into_iter().enumerate() {
            assert!((g.layer_depth_m[k] - d).abs() < 1e-3, "grid {n} k {k}");
        }
        for (l, s) in e["levels"].as_array().unwrap().iter().enumerate() {
            let r = store.read_grid_plane(n, Axis::X, 0, 0, l as u8, None);
            match usizes(s).as_slice() {
                [0, 0, 0] => assert!(matches!(r, Err(StoreError::Absent(_))), "grid {n} L{l}"),
                &[_, nj, nk] => assert_eq!(r.unwrap().dims, [1, nj, nk], "grid {n} L{l}"),
                _ => unreachable!(),
            }
        }
        for p in e["planes"].as_array().unwrap() {
            let (l, a, i) = (u(&p["level"]) as u8, u(&p["axis"]), u(&p["index"]));
            let t = store.read_grid_plane(n, axis_of(a), i, u(&p["frame"]), l, None).unwrap();
            assert!(codes(&t) == u8s(&p["codes"]), "grid {n} L{l} axis {a} index {i}");
        }
        for p in e["decoded"].as_array().unwrap() {
            let (l, a, i) = (u(&p["level"]) as u8, u(&p["axis"]), u(&p["index"]));
            let t = store.read_grid_plane(n, axis_of(a), i, u(&p["frame"]), l, None).unwrap();
            for (k, w) in f64s(&p["values"]).into_iter().enumerate() {
                let (got, w) = (t.buf.value(k), w as f32);
                let ulps = (got.to_bits() as i64).abs_diff(w.to_bits() as i64);
                assert!(ulps <= 1, "grid {n} L{l} axis {a} value {k}: {got:e} vs {w:e}");
            }
        }
        let peak = store.read_grid_static(n, StaticField::PeakMag, g.volume_finest_level).unwrap();
        for p in e["peak_planes"].as_array().unwrap() {
            let plane = slice_plane(&codes(&peak), peak.dims, u(&p["axis"]), u(&p["index"]));
            assert!(plane == u8s(&p["codes"]), "grid {n} peak {p}");
        }
    }
    for d in py["locate"].as_array().unwrap() {
        let z = d["z_m"].as_f64().unwrap();
        assert_eq!(stack::locate_depth(&m.grids, z), (u(&d["grid"]), u(&d["k"])), "z = {z}");
    }
    let f16_bits = |t: svs_store::TexFrame| -> Vec<usize> {
        let TexBuf::F16(v) = t.buf else { panic!("Vs is f16") };
        v.iter().map(|h| usize::from(h.to_bits())).collect()
    };
    match py["material"].as_array() {
        None => assert!(m.vs_range_m_s.is_none()),
        Some(planes) => {
            for p in planes {
                let (l, a, i) = (u(&p["level"]) as u8, u(&p["axis"]), u(&p["index"]));
                let t = store.read_grid_static(0, StaticField::Vs, l).unwrap();
                let dims = t.dims;
                assert!(
                    slice_plane(&f16_bits(t), dims, a, i) == usizes(&p["f16_bits"]),
                    "Vs L{l} axis {a}"
                );
            }
            let s = store.read_grid_static(0, StaticField::SurfaceVs, 0).unwrap();
            assert!(f16_bits(s) == usizes(&py["surface_vs_f16_bits"]), "surface Vs");
        }
    }
    compare_rupture(&store, &py["rupture"]);
}

fn compare_rupture(store: &Hdf5Store, py: &Value) {
    let Some(r) = store.scene().rupture.as_deref() else {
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
    let u32s = |v: &Value| -> Vec<u32> { usizes(v).into_iter().map(|x| x as u32).collect() };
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
