//! `Hdf5Store` and `SyntheticStore` on multi-grid stores (DESIGN.md §32): every grid of
//! `fake_multigrid` and of the real `.scratch/stores/rch_allgrids.svs.h5` (skipped when
//! absent) against the Python reference reader, and the synthetic stack.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use svs_core::{Axis, stack};
use svs_store::{Hdf5Store, SceneStore, StaticField, StoreError, SyntheticStore, TexFrame};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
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

#[test]
fn synthetic_stacked_store() {
    let s = SyntheticStore::stacked();
    let m = s.meta();
    assert_eq!(m.grids.len(), 2);
    assert!(m.grids[0].has_slab());
    assert_eq!(s.grid_level_shape(0, 0), [40, 36, 12]);
    assert!(matches!(s.read_grid_plane(0, Axis::Z, 12, 0, 0), Err(StoreError::Absent(_))));
    assert_eq!(s.read_grid_plane(0, Axis::Y, 5, 0, 0).unwrap().dims, [40, 1, 12]);
    assert_eq!(s.read_grid_plane(1, Axis::X, 3, 0, 0).unwrap().dims, [1, 19, 8]);
    assert!(matches!(s.read_grid_plane(2, Axis::X, 3, 0, 0), Err(StoreError::Absent(_))));
    let c0 = s.read_grid_frame(0, 1, 5).unwrap().buf.companding().unwrap();
    let c1 = s.read_grid_frame(1, 0, 5).unwrap().buf.companding().unwrap();
    assert_eq!(c0, c1, "one companding");
    let scene = svs_store::scene_info(&s);
    assert_eq!(scene.grid.shape, [40, 36, 28]);
    assert_eq!(scene.parts().len(), 3);
}

#[test]
fn multigrid_fixture_equals_python_reader() {
    let path = root().join("testdata/stores/fake_multigrid.svs.h5");
    equals_python_grids(&path, 1, 27);
}

#[test]
fn single_fixture_equals_python_grids() {
    let path = root().join("testdata/stores/fake_single.svs.h5");
    equals_python_grids(&path, 1, 9);
}

#[test]
fn rch_allgrids_equals_python_reader() {
    let path = root().join(".scratch/stores/rch_allgrids.svs.h5");
    if !path.exists() {
        eprintln!("skipping: {} absent", path.display());
        return;
    }
    equals_python_grids(&path, 1, 27);
}

/// Every grid of a store against `python_expect_grids.py` (planes, peaks, layer depths,
/// the depth-to-grid map).
fn equals_python_grids(store_path: &Path, frame: usize, min_planes: usize) {
    let tag = store_path.file_name().unwrap().to_string_lossy().into_owned();
    let dir = std::env::temp_dir().join(format!("svs-mg-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("grids.json");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/python_expect_grids.py");
    let status = Command::new("uv")
        .current_dir(root())
        .args(["run", "--quiet", "python"])
        .arg(&script)
        .arg(store_path)
        .arg(&out)
        .arg(frame.to_string())
        .status()
        .expect("`uv` on PATH");
    assert!(status.success());
    let py: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    std::fs::remove_file(&out).ok();
    let store = Hdf5Store::open(store_path).unwrap();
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
    assert!(planes >= min_planes);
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

/// On the Fiordland parent-stack store, the drawn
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
