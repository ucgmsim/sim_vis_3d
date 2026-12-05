//! WP-MG2: `Hdf5Store` and `SyntheticStore` on slab and multi-grid stores (DESIGN.md §32):
//! the fixtures' sidecars (`fake_v2_slab`, `fake_v3_multigrid`: attributes, points on both
//! sides of each interface, the depth-to-grid map, chunk rows), the Python reference reader
//! on `.scratch/stores/allgrids_topo.svs.h5` (skipped when absent), and the absent-level
//! rule (level 0 below a slab is `Absent`, never coarser).
#![cfg(feature = "hdf5")]

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use svs_core::{Axis, stack};
use svs_schema::{Field, paths};
use svs_store::{Hdf5Store, SceneStore, StaticField, StoreError, SyntheticStore, TexFrame};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> PathBuf {
    root().join(format!("testdata/stores/{name}.svs.h5"))
}

fn sidecar(name: &str) -> Value {
    let p = root().join(format!("testdata/stores/{name}.expected.json"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

fn codes(t: &TexFrame) -> &[u8] {
    match &t.buf {
        svs_store::TexBuf::Codes { data, .. } => data,
        _ => panic!("codes expected"),
    }
}

/// What a coded dataset path is: (grid, Some(level) for a volume, None for a peak, whether
/// it is the slab peak).
fn resolve(ds: &str, grids: u32) -> (u8, Option<u8>, bool) {
    for g in 0..grids.max(1) {
        for l in 0..4u32 {
            let v = if grids > 1 {
                paths::grids_volume(g, l, Field::Mag)
            } else {
                paths::volume(l, Field::Mag)
            };
            if ds == v {
                return (g as u8, Some(l as u8), false);
            }
        }
        let (p, p0) = if grids > 1 {
            (paths::grids_peak(g, Field::Mag), paths::grids_peak_level0(g, Field::Mag))
        } else {
            (paths::peak(Field::Mag), paths::peak_level0(Field::Mag))
        };
        if ds == p {
            return (g as u8, None, false);
        }
        if ds == p0 {
            return (g as u8, None, true);
        }
    }
    panic!("unexpected dataset {ds}")
}

/// Every point of a sidecar (volume and peak datasets of every grid; surfaces skipped).
fn check_point(store: &Hdf5Store, p: &Value, grids: u32) {
    let ds = p["dataset"].as_str().unwrap();
    if ds.contains("surface") {
        return;
    }
    let (g, level, slab_peak) = resolve(ds, grids);
    let finest = store.meta().grids[usize::from(g)].volume_finest_level;
    let t = match level {
        Some(l) => store.read_grid_frame(g, l, p["frame"].as_u64().unwrap() as usize).unwrap(),
        None if slab_peak => store.read_grid_static(g, StaticField::PeakMag, 0).unwrap(),
        None => store.read_grid_static(g, StaticField::PeakMag, finest).unwrap(),
    };
    let ijk = usizes(&p["index"]);
    let [_, nj, nk] = t.dims;
    let code = codes(&t)[(ijk[0] * nj + ijk[1]) * nk + ijk[2]];
    assert_eq!(u64::from(code), p["code"].as_u64().unwrap(), "{p}");
    let value = t.buf.companding().unwrap().decode_f64(code);
    let want = p["value_m_s"].as_f64().unwrap();
    assert!((value - want).abs() <= 1e-12 * want.abs(), "{p}: {value}");
}

fn check_chunk_rows(store: &Hdf5Store, exp: &Value) {
    for r in exp["chunk_rows"].as_array().unwrap() {
        let ds = r["dataset"].as_str().unwrap();
        let frame = r["frame"].as_u64().unwrap() as usize;
        let chunk = usizes(&r["chunks"][0]);
        let (grid, cshape) = store.chunk_layout_of(ds).unwrap();
        assert_eq!(cshape.to_vec(), chunk[1..].to_vec(), "{ds}");
        for row in r["rows"].as_array().unwrap() {
            let c = usizes(&row["chunk"]);
            let lin = (c[1] * grid[1] + c[2]) * grid[2] + c[3];
            let got = store.chunk_table_row(ds, frame, lin).unwrap();
            assert_eq!(got, [row["offset"].as_u64().unwrap(), row["size"].as_u64().unwrap()]);
        }
    }
}

#[test]
fn slab_fixture_matches_its_sidecar() {
    let exp = sidecar("fake_v2_slab");
    let store = Hdf5Store::open(&fixture("fake_v2_slab")).unwrap();
    let m = store.meta();
    let nk0 = exp["level0_nk"].as_u64().unwrap() as usize;
    assert_eq!(m.volume_finest_level, 1);
    assert_eq!(m.grids.len(), 1);
    assert_eq!(m.grids[0].level0_nk, nk0);
    assert!(m.grids[0].has_slab());
    for (l, s) in exp["level_shapes"].as_array().unwrap().iter().enumerate() {
        assert_eq!(store.level_shape(l as u8).to_vec(), usizes(s), "level {l}");
    }
    for p in exp["points"].as_array().unwrap() {
        check_point(&store, p, 1);
    }
    check_chunk_rows(&store, &exp);
    // Level 0 below the slab is absent, never coarser; above it, a plane of nk0 layers.
    let below = store.read_plane(Axis::Z, nk0, 0, 0);
    assert!(matches!(below, Err(StoreError::Absent(_))), "{below:?}");
    assert!(store.read_plane(Axis::Z, nk0 - 1, 0, 0).is_ok());
    assert_eq!(store.read_plane(Axis::X, 3, 0, 0).unwrap().dims, [1, 36, nk0]);
    assert_eq!(store.read_static(StaticField::Vs, 0).unwrap().dims, [40, 36, nk0]);
    assert_eq!(store.read_static(StaticField::PeakMag, 0).unwrap().dims, [40, 36, nk0]);
    // The parts: slab over the rest, meeting half-way below the last slab layer.
    let parts = stack::parts(&m.grids);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].k_range[1], nk0 as f64 - 0.5);
    assert!(parts[0].slab && !parts[1].slab);
}

#[test]
fn multigrid_fixture_matches_its_sidecar() {
    let exp = sidecar("fake_v3_multigrid");
    let store = Hdf5Store::open(&fixture("fake_v3_multigrid")).unwrap();
    let m = store.meta();
    assert_eq!(m.format_version, 3);
    let n = exp["grid_count"].as_u64().unwrap() as usize;
    assert_eq!(m.grids.len(), n);
    let mut k_offset = 0;
    for (g, e) in m.grids.iter().zip(exp["grids"].as_array().unwrap()) {
        assert_eq!(g.h_m(), e["h_m"].as_f64().unwrap());
        assert_eq!(g.grid.shape.to_vec(), usizes(&e["shape"]));
        let o: Vec<f64> =
            e["origin_m"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!(g.grid.origin_m.to_vec(), o);
        assert_eq!(g.curvilinear, e["curvilinear"].as_bool().unwrap());
        assert_eq!(u64::from(g.volume_finest_level), e["volume_finest_level"].as_u64().unwrap());
        assert_eq!(g.levels.len(), e["levels"].as_u64().unwrap() as usize);
        assert_eq!(g.depth_top_m, e["depth_top_m"].as_f64().unwrap());
        assert_eq!(g.depth_bottom_m, e["depth_bottom_m"].as_f64().unwrap());
        let slab = e["level0_nk"]
            .as_u64()
            .map_or(if g.volume_finest_level == 0 { g.grid.shape[2] } else { 0 }, |v| v as usize);
        assert_eq!(g.level0_nk, slab, "grid {}", g.n);
        if let Some(z0) = e["z_first_m"].as_f64() {
            assert_eq!(g.layer_depth_m[0], z0);
            assert_eq!(*g.layer_depth_m.last().unwrap(), e["z_last_m"].as_f64().unwrap());
        }
        assert_eq!(g.k_offset, k_offset);
        k_offset += g.grid.shape[2];
    }
    for p in exp["points"].as_array().unwrap() {
        check_point(&store, p, n as u32);
    }
    for ip in exp["interface_points"].as_array().unwrap() {
        check_point(&store, &ip["upper_last_layer"], n as u32);
        check_point(&store, &ip["lower_first_layer"], n as u32);
    }
    // The depth-to-grid map.
    for d in exp["depth_to_grid"].as_array().unwrap() {
        let z = d["z_m"].as_f64().unwrap();
        let (g, k) = stack::locate_depth(&m.grids, z);
        assert_eq!(
            (g as u64, k as u64),
            (d["grid"].as_u64().unwrap(), d["k"].as_u64().unwrap()),
            "z = {z}"
        );
    }
    check_chunk_rows(&store, &exp);
    // Grid 0's slab: level 0 below it is absent.
    let nk0 = m.grids[0].level0_nk;
    assert!(matches!(store.read_grid_plane(0, Axis::Z, nk0, 0, 0), Err(StoreError::Absent(_))));
    assert!(matches!(store.read_grid_frame(3, 0, 0), Err(StoreError::Absent(_))));
    // The scene: a stacked grid of every layer, the relief remapping depth.
    let scene = svs_store::scene_info(&store);
    assert_eq!(scene.grid.shape[2], k_offset);
    let t = scene.topography.as_deref().expect("stack relief");
    let lower = &m.grids[1];
    let p = t.displace_km(scene.grid.node_world_km([0, 0, lower.k_offset + 1]));
    assert!((p.z + lower.layer_depth_m[1] / 1000.0).abs() < 1e-6, "{p}");
}

#[test]
fn synthetic_stacked_store() {
    let s = SyntheticStore::stacked();
    let m = s.meta();
    assert_eq!(m.grids.len(), 2);
    assert!(m.grids[0].has_slab());
    assert_eq!(s.level_shape(0), [40, 36, 12]);
    assert!(matches!(s.read_plane(Axis::Z, 12, 0, 0), Err(StoreError::Absent(_))));
    assert_eq!(s.read_plane(Axis::Y, 5, 0, 0).unwrap().dims, [40, 1, 12]);
    assert_eq!(s.read_grid_plane(1, Axis::X, 3, 0, 0).unwrap().dims, [1, 19, 8]);
    assert!(matches!(s.read_grid_plane(2, Axis::X, 3, 0, 0), Err(StoreError::Absent(_))));
    let c0 = s.read_frame(1, 5).unwrap().buf.companding().unwrap();
    let c1 = s.read_grid_frame(1, 0, 5).unwrap().buf.companding().unwrap();
    assert_eq!(c0, c1, "one companding");
    let scene = svs_store::scene_info(&s);
    assert_eq!(scene.grid.shape, [40, 36, 28]);
    assert_eq!(scene.parts().len(), 3);
}

#[test]
fn allgrids_topo_equals_python_reader() {
    let store_path = root().join(".scratch/stores/allgrids_topo.svs.h5");
    if !store_path.exists() {
        eprintln!("skipping: {} absent", store_path.display());
        return;
    }
    let dir = std::env::temp_dir().join(format!("svs-mg2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("grids.json");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/python_expect_grids.py");
    let frame = 1usize;
    let status = Command::new("uv")
        .current_dir(root())
        .args(["run", "--quiet", "python"])
        .arg(&script)
        .arg(&store_path)
        .arg(&out)
        .arg(frame.to_string())
        .status()
        .expect("`uv` on PATH");
    assert!(status.success());
    let py: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    std::fs::remove_file(&out).ok();
    let store = Hdf5Store::open(&store_path).unwrap();
    let m = store.meta();
    let pg = py["grids"].as_array().unwrap();
    assert_eq!(m.grids.len(), pg.len());
    let mut planes = 0;
    for (g, e) in m.grids.iter().zip(pg) {
        let n = g.n;
        assert_eq!(g.grid.shape.to_vec(), usizes(&e["shape"]));
        assert_eq!(g.level0_nk, e["level0_nk"].as_u64().unwrap() as usize);
        assert_eq!(g.depth_top_m, e["depth_top_m"].as_f64().unwrap());
        assert_eq!(g.depth_bottom_m, e["depth_bottom_m"].as_f64().unwrap());
        for (k, d) in e["layer_depth_m"].as_array().unwrap().iter().enumerate() {
            assert!((g.layer_depth_m[k] - d.as_f64().unwrap()).abs() < 1e-3, "grid {n} k {k}");
        }
        for (l, s) in e["levels"].as_array().unwrap().iter().enumerate() {
            assert_eq!(store.grid_level_shape(n, l as u8).to_vec(), usizes(s), "grid {n} L{l}");
        }
        for p in e["planes"].as_array().unwrap() {
            let (l, a, i) = (
                p["level"].as_u64().unwrap() as u8,
                p["axis"].as_u64().unwrap() as usize,
                p["index"].as_u64().unwrap() as usize,
            );
            let axis = [Axis::X, Axis::Y, Axis::Z][a];
            let t = store.read_grid_plane(n, axis, i, frame, l).unwrap();
            let want: Vec<u8> = usizes(&p["codes"]).into_iter().map(|c| c as u8).collect();
            assert!(codes(&t) == want.as_slice(), "grid {n} L{l} axis {a} index {i}");
            planes += 1;
        }
        let peak = store.read_grid_static(n, StaticField::PeakMag, g.volume_finest_level).unwrap();
        let want: Vec<u8> = usizes(&e["peak_codes"]).into_iter().map(|c| c as u8).collect();
        assert!(codes(&peak) == want.as_slice(), "grid {n} peak");
    }
    assert!(planes >= 27);
    for d in py["locate"].as_array().unwrap() {
        let z = d["z_m"].as_f64().unwrap();
        let (g, k) = stack::locate_depth(&m.grids, z);
        assert_eq!(
            (g as u64, k as u64),
            (d["grid"].as_u64().unwrap(), d["k"].as_u64().unwrap()),
            "z = {z}"
        );
    }
}

/// WP-MG3 (real data, `--ignored`): on the Fiordland parent-stack store, the drawn
/// positions of the top grid's last layer and of every layer of the 400 m curvilinear grid
/// below it match SW4's own z (sampled from the `.ssi` into
/// `.scratch/mg3/interface_samples.json` by `.scratch/mg3/interface_check.py`). Prints the
/// largest mismatches; fails above 1 m.
#[test]
#[ignore = "needs .scratch/stores/rch_parent.svs.h5 and the sample file"]
fn real_parent_stack_interface_matches_sw4() {
    let store_path = root().join(".scratch/stores/rch_parent.svs.h5");
    let samples = root().join(".scratch/mg3/interface_samples.json");
    let s: Value = serde_json::from_str(&std::fs::read_to_string(samples).unwrap()).unwrap();
    let store = Hdf5Store::open(&store_path).unwrap();
    let scene = svs_store::scene_info(&store);
    let topo = scene.topography.clone().expect("stack relief");
    let grids = &scene.grids;
    let g0 = &grids[0];
    let g1 = &grids[1];
    let nk0 = g0.grid.shape[2];
    let (ti, tj) = (usizes(&s["top_i"]), usizes(&s["top_j"]));
    let (mut top_err, mut upper_side, mut lower_err) = (0.0f64, 0.0f64, 0.0f64);
    let mut lower_side = 0.0f64;
    for (n, (&i, &j)) in ti.iter().zip(&tj).enumerate() {
        let z_top: Vec<f64> =
            s["z_top"][n].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let z_low: Vec<f64> =
            s["z_lower"][n].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let drawn = |k: usize| -topo.displace_km(scene.grid.node_world_km([i, j, k])).z * 1000.0;
        // The top grid's layers.
        for (k, &z) in z_top.iter().enumerate() {
            top_err = top_err.max((drawn(k) - z).abs());
        }
        // The interface, drawn as the top grid's last layer, against both grids' copies.
        upper_side = upper_side.max((drawn(nk0 - 1) - z_top[nk0 - 1]).abs());
        lower_side = lower_side.max((drawn(nk0 - 1) - z_low[0]).abs());
        // The lower grid's stored layers (its source layers 1.. after the dropped one), at
        // the same column (every second top node is a lower-grid node).
        let f1 = g1.flat(&scene.grid);
        let (i1, j1) = (i / 2, j / 2);
        for k in 0..g1.grid.shape[2] {
            let p = topo.displace_km(f1.node_world_km([i1, j1, k]));
            lower_err = lower_err.max((-p.z * 1000.0 - z_low[k + 1]).abs());
        }
    }
    eprintln!(
        "max |drawn - SW4| (m): top grid layers {top_err:.3}; interface vs top grid's z \
         {upper_side:.3}, vs lower grid's z {lower_side:.3}; lower grid layers {lower_err:.3}"
    );
    assert!(top_err < 1.0 && upper_side < 1.0 && lower_side < 1.0 && lower_err < 1.0);
}
