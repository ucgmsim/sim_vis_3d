//! `Hdf5Store` on multi-grid stores: every grid of `fake_multigrid` and of the real
//! `.scratch/stores/rch_allgrids.svs.h5` (skipped when absent) against the Python
//! reference reader, and the fixture's stack.

mod common;

use common::*;
use serde_json::Value;
use std::path::Path;
use svs_store::{Axis, stack};
use svs_store::{Hdf5Store, SceneStore, StaticField, StoreError};

#[test]
fn multigrid_fixture_stack() {
    let s = Hdf5Store::open(&fixture("fake_multigrid")).unwrap();
    let m = s.meta();
    assert_eq!(m.grids.len(), 3);
    assert!(m.grids[0].has_slab());
    assert_eq!(s.grid_level_shape(0, 0), [41, 37, 4]);
    assert!(matches!(s.read_grid_plane(0, Axis::Z, 4, 0, 0, None), Err(StoreError::Absent(_))));
    assert_eq!(s.read_grid_plane(0, Axis::Y, 5, 0, 0, None).unwrap().dims, [41, 1, 4]);
    assert_eq!(s.read_grid_plane(1, Axis::X, 3, 0, 0, None).unwrap().dims, [1, 19, 4]);
    assert!(s.read_grid_plane(3, Axis::X, 3, 0, 0, None).is_err());
    let c0 = s.read_grid_frame(0, 1, 5).unwrap().buf.companding().unwrap();
    let c1 = s.read_grid_frame(1, 0, 5).unwrap().buf.companding().unwrap();
    let c2 = s.read_grid_frame(2, 0, 5).unwrap().buf.companding().unwrap();
    assert!(c0 == c1 && c1 == c2, "one companding");
    let scene = svs_store::scene_info(&s);
    assert_eq!(scene.grid.shape, [41, 37, 14]);
    assert_eq!(scene.parts().len(), 4);
}

#[test]
fn multigrid_fixture_equals_python_reader() {
    let path = fixture("fake_multigrid");
    equals_python_grids(&path, 1, 27);
}

#[test]
fn single_fixture_equals_python_grids() {
    let path = fixture("fake_single");
    equals_python_grids(&path, 1, 9);
}

#[test]
fn rch_allgrids_equals_python_reader() {
    let Some(path) = scratch("rch_allgrids.svs.h5") else { return };
    equals_python_grids(&path, 1, 27);
}

/// Every grid of a store against `python_expect_grids.py` (planes, peaks, layer depths,
/// the depth-to-grid map).
fn equals_python_grids(store_path: &Path, frame: usize, min_planes: usize) {
    let tag = store_path.file_name().unwrap().to_string_lossy().into_owned();
    let py = python("python_expect_grids.py", store_path, &frame.to_string(), &tag);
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
            let t = store.read_grid_plane(n, axis, i, frame, l, None).unwrap();
            let want: Vec<u8> = usizes(&p["codes"]).into_iter().map(|c| c as u8).collect();
            assert!(
                t.buf.codes().unwrap().0 == want.as_slice(),
                "grid {n} L{l} axis {a} index {i}"
            );
            planes += 1;
        }
        let peak = store.read_grid_static(n, StaticField::PeakMag, g.volume_finest_level).unwrap();
        let want: Vec<u8> = usizes(&e["peak_codes"]).into_iter().map(|c| c as u8).collect();
        assert!(peak.buf.codes().unwrap().0 == want.as_slice(), "grid {n} peak");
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
