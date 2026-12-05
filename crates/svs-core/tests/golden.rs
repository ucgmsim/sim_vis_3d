//! Golden vectors from the Python reference (DESIGN.md §18.1): `testdata/golden/
//! {geometry,colour,luts}.json`, every case checked. `*_bits` fields are authoritative
//! and compared bit for bit (NaNs with `is_nan`, since the files canonicalise them).
//!
//! The CRS transforms of `geometry.json` are not ported and are ignored.

use serde_json::Value;
use std::path::PathBuf;
use svs_core::colour::{
    DEFAULT_DECADES, LUT_SIZE, Lut, Luts, MASKED_RGB, Normaliser, Scale, display_spec, lut_index,
    lut_index_f64, normaliser_for, slip_normaliser, to_rgb, vs_normaliser,
};
use svs_core::{Axis, CoreError, DisplayKind, LutName, NodeGrid, SliceKind};

// ---------------------------------------------------------------------------------------
// Loading and decoding
// ---------------------------------------------------------------------------------------

fn load(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/golden").join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// A float field: a JSON number, or "NaN" / "Infinity" / "-Infinity".
fn f(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().expect("f64"),
        Value::String(s) => match s.as_str() {
            "NaN" => f64::NAN,
            "Infinity" => f64::INFINITY,
            "-Infinity" => f64::NEG_INFINITY,
            other => panic!("not a float: {other:?}"),
        },
        other => panic!("not a float: {other}"),
    }
}

/// A binary64 `*_bits` field.
fn b64(v: &Value) -> f64 {
    let s = v.as_str().expect("bits string");
    assert!(s.starts_with("0x") && s.len() == 18, "{s}");
    f64::from_bits(u64::from_str_radix(&s[2..], 16).expect("hex"))
}

/// A binary32 `*_bits` field.
fn b32(v: &Value) -> f32 {
    let s = v.as_str().expect("bits string");
    assert!(s.starts_with("0x") && s.len() == 10, "{s}");
    f32::from_bits(u32::from_str_radix(&s[2..], 16).expect("hex"))
}

fn u(v: &Value) -> usize {
    v.as_u64().expect("non-negative integer") as usize
}

fn arr<const N: usize>(v: &Value, g: impl Fn(&Value) -> f64) -> [f64; N] {
    let a = v.as_array().expect("array");
    assert_eq!(a.len(), N);
    std::array::from_fn(|i| g(&a[i]))
}

fn uarr<const N: usize>(v: &Value) -> [usize; N] {
    let a = v.as_array().expect("array");
    assert_eq!(a.len(), N);
    std::array::from_fn(|i| u(&a[i]))
}

fn rgb(v: &Value) -> [u8; 3] {
    let a = uarr::<3>(v);
    [a[0] as u8, a[1] as u8, a[2] as u8]
}

/// Bit-equal f64 (any NaN equals any NaN: the files canonicalise NaNs).
#[track_caller]
fn same64(got: f64, want: f64, ctx: &dyn std::fmt::Display) {
    if want.is_nan() {
        assert!(got.is_nan(), "{ctx}: got {got:e}, want NaN");
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{ctx}: got {got:e} ({:#018x}), want {want:e} ({:#018x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

#[track_caller]
fn same32(got: f32, want: f32, ctx: &dyn std::fmt::Display) {
    if want.is_nan() {
        assert!(got.is_nan(), "{ctx}: got {got:e}, want NaN");
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{ctx}: got {got:e} ({:#010x}), want {want:e} ({:#010x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

#[track_caller]
fn same_vec(got: [f64; 3], want: [f64; 3], ctx: &dyn std::fmt::Display) {
    for n in 0..3 {
        same64(got[n], want[n], &format_args!("{ctx}[{n}]"));
    }
}

fn axis(v: &Value) -> Axis {
    serde_json::from_value(v.clone()).expect("axis")
}

fn kind(v: &Value) -> SliceKind {
    serde_json::from_value(v.clone()).expect("slice kind")
}

fn grid(v: &Value) -> NodeGrid {
    NodeGrid::isotropic(f(&v["h_m"]), arr::<3>(&v["origin_m"], f), uarr::<3>(&v["shape"]))
}

fn is_error(case: &Value) -> bool {
    !case["error"].is_null()
}

// ---------------------------------------------------------------------------------------
// geometry.json
// ---------------------------------------------------------------------------------------

#[test]
fn geometry_grids() {
    let doc = load("geometry.json");
    let grids = doc["grids"].as_array().unwrap();
    assert_eq!(grids.len(), 3);
    let mut counts = [0usize; 9];
    for gv in grids {
        let name = gv["name"].as_str().unwrap();
        let g0 = grid(&gv["grid"]);
        let levels = gv["levels"].as_array().unwrap();
        assert_eq!(levels.len(), 4, "{name}");
        for lv in levels {
            let level = u(&lv["level"]) as u8;
            let ctx = format!("{name} L{level}");
            // Python's `level=L` is the per-axis factor triple [2^L; 3] (§27.1).
            let gl = g0.level_grid([1u32 << level; 3]);

            // NodeGrid.level
            let want = grid(&lv["grid"]);
            for a in 0..3 {
                same64(gl.h_m[a], want.h_m[a], &format_args!("{ctx} h_m"));
            }
            same_vec(gl.origin_m, want.origin_m, &format_args!("{ctx} origin_m"));
            assert_eq!(gl.shape, want.shape, "{ctx} shape");
            counts[0] += 1;

            // node_world_km
            for c in lv["node_world_km"].as_array().unwrap() {
                let ijk = uarr::<3>(&c["ijk"]);
                let got = gl.node_world_km(ijk).to_array();
                same_vec(got, arr::<3>(&c["world_km"], f), &format_args!("{ctx} node {ijk:?}"));
                counts[1] += 1;
            }

            // plane_pose
            for c in lv["plane_poses"].as_array().unwrap() {
                let ax = axis(&c["axis"]);
                let index = u(&c["index"]);
                let ctx = format!("{ctx} pose {ax:?} {index}");
                let p = gl.plane_pose(ax, index);
                assert_eq!(p.size, [u(&c["width"]), u(&c["height"])], "{ctx} size");
                assert_eq!(
                    gl.plane_shape(ax),
                    (u(&c["height"]), u(&c["width"])),
                    "{ctx} plane_shape"
                );
                same64(p.cell_km[0], f(&c["cell_km"]), &format_args!("{ctx} cell_km"));
                same64(p.cell_km[1], f(&c["cell_km"]), &format_args!("{ctx} cell_km"));
                same_vec(
                    p.origin_km.to_array(),
                    arr(&c["origin_km"], f),
                    &format_args!("{ctx} origin"),
                );
                same_vec(
                    p.corner_km.to_array(),
                    arr(&c["corner_km"], f),
                    &format_args!("{ctx} corner"),
                );
                same_vec(
                    p.normal.to_array(),
                    arr(&c["normal_km"], f),
                    &format_args!("{ctx} normal"),
                );
                let q = arr::<4>(&c["quaternion_xyzw"], f);
                let got_q = p.rotation.to_array();
                for n in 0..4 {
                    same64(got_q[n], q[n], &format_args!("{ctx} quaternion[{n}]"));
                }
                counts[2] += 1;
            }

            // pixel_to_node / node_to_pixel
            for c in lv["pixels"].as_array().unwrap() {
                let ax = axis(&c["axis"]);
                let (index, row, col) = (u(&c["index"]), u(&c["row"]), u(&c["col"]));
                let node = uarr::<3>(&c["node"]);
                assert_eq!(gl.pixel_to_node(ax, index, row, col), Ok(node), "{ctx} {c}");
                assert_eq!(gl.node_to_pixel(ax, node), Ok((row, col)), "{ctx} {c}");
                assert_eq!(node[ax.index()], index, "{ctx} {c}");
                counts[3] += 1;
            }

            // Errors of pixel_to_node / node_to_pixel. Negative arguments cannot be
            // expressed with usize; the rest must be OutOfRange.
            for c in lv["pixel_errors"].as_array().unwrap() {
                assert_eq!(c["error"], "IndexError", "{ctx} {c}");
                let args: Vec<i64> =
                    c["args"].as_array().unwrap().iter().map(|a| a.as_i64().unwrap()).collect();
                if args.iter().any(|&a| a < 0) {
                    counts[4] += 1; // unrepresentable: the type rules it out
                    continue;
                }
                let a: Vec<usize> = args.iter().map(|&a| a as usize).collect();
                let ax = axis(&c["axis"]);
                let got = match c["function"].as_str().unwrap() {
                    "pixel_to_node" => gl.pixel_to_node(ax, a[0], a[1], a[2]).map(|_| ()),
                    "node_to_pixel" => gl.node_to_pixel(ax, [a[0], a[1], a[2]]).map(|_| ()),
                    other => panic!("{other}"),
                };
                assert!(matches!(got, Err(CoreError::OutOfRange(_))), "{ctx} {c}: {got:?}");
                counts[5] += 1;
            }

            // plane_index
            for c in lv["plane_index"].as_array().unwrap() {
                let ax = axis(&c["axis"]);
                let bits = c["world_km_bits"].as_array().unwrap();
                let w = [b64(&bits[0]), b64(&bits[1]), b64(&bits[2])];
                // The decimal and the bits agree.
                same_vec(arr(&c["world_km"], f), w, &format_args!("{ctx} decimal vs bits"));
                let got = gl.plane_index(ax, w);
                if is_error(c) {
                    assert_eq!(c["error"], "ValueError");
                    assert!(matches!(got, Err(CoreError::NonFinite(_))), "{ctx} {c}: {got:?}");
                    assert!(!gl.fractional_index(ax, w).is_finite(), "{ctx} {c}");
                } else {
                    assert_eq!(got, Ok(u(&c["index"])), "{ctx} {c}");
                    same64(gl.fractional_index(ax, w), f(&c["u"]), &format_args!("{ctx} u {c}"));
                }
                counts[6] += 1;
            }

            // user_position_km
            for c in lv["user_positions"].as_array().unwrap() {
                let ax = axis(&c["axis"]);
                assert_eq!(ax.kind(), kind(&c["kind"]));
                let got = gl.user_position_km(ax, u(&c["index"]));
                same64(got, f(&c["position_km"]), &format_args!("{ctx} user {c}"));
                assert_eq!(gl.try_user_position_km(ax, u(&c["index"])), Ok(got));
                let n = gl.shape[ax.index()];
                assert!(matches!(gl.try_user_position_km(ax, n), Err(CoreError::OutOfRange(_))));
                counts[7] += 1;
            }

            // index_from_user
            for c in lv["index_from_user"].as_array().unwrap() {
                let k = kind(&c["kind"]);
                assert_eq!(k.axis(), axis(&c["axis"]));
                let p = b64(&c["position_km_bits"]);
                same64(f(&c["position_km"]), p, &format_args!("{ctx} decimal vs bits"));
                let got = gl.index_from_user(k, p);
                if is_error(c) {
                    assert_eq!(c["error"], "ValueError");
                    assert!(matches!(got, Err(CoreError::NonFinite(_))), "{ctx} {c}: {got:?}");
                } else {
                    assert_eq!(got, Ok(u(&c["index"])), "{ctx} {c}");
                }
                counts[8] += 1;
            }
        }
    }
    // Every section was exercised (sizes from the generator: 3 grids x 4 levels).
    eprintln!(
        "geometry: levels {} nodes {} poses {} pixels {} pixel_errors {} (+{} negative) \
         plane_index {} user {} index_from_user {}",
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        counts[5],
        counts[4],
        counts[6],
        counts[7],
        counts[8]
    );
    assert_eq!(counts[0], 12);
    assert!(counts[1..].iter().all(|&n| n > 0), "{counts:?}");
    assert_eq!(counts[6], 2409, "plane_index cases");
}

#[test]
fn geometry_plane_index_cases_cover_the_rules() {
    // The golden cases include each kind the description lists.
    let doc = load("geometry.json");
    let mut tags = std::collections::BTreeSet::new();
    for gv in doc["grids"].as_array().unwrap() {
        for lv in gv["levels"].as_array().unwrap() {
            for c in lv["plane_index"].as_array().unwrap() {
                tags.insert(c["case"].as_str().unwrap().to_owned());
            }
        }
    }
    for t in [
        "halfway",
        "halfway_below",
        "halfway_above",
        "node",
        "out_of_range",
        "random",
        "overflow",
        "non_finite",
    ] {
        assert!(tags.contains(t), "missing case {t}");
    }
}

// ---------------------------------------------------------------------------------------
// colour.json
// ---------------------------------------------------------------------------------------

fn display_kind(v: &Value) -> DisplayKind {
    serde_json::from_value(v.clone()).expect("display kind")
}

fn scale(v: &Value) -> Scale {
    serde_json::from_value(v.clone()).expect("scale")
}

fn lut_name(v: &Value) -> LutName {
    serde_json::from_value(v.clone()).expect("lut name")
}

fn golden_luts() -> Luts {
    let doc = load("luts.json");
    let table = |name: &str| {
        Lut::new(doc["luts"][name].as_array().unwrap().iter().map(rgb).collect()).unwrap()
    };
    Luts { magnitude: table("magnitude"), vs: table("vs"), slip: table("slip") }
}

/// The normaliser block's parameters, checked against the Rust normaliser's.
#[track_caller]
fn check_params(n: &Normaliser, v: &Value, ctx: &str) {
    assert_eq!(n.scale, scale(&v["scale"]), "{ctx}");
    same64(n.vmax, f(&v["vmax"]), &format_args!("{ctx} vmax"));
    same64(n.decades, f(&v["decades"]), &format_args!("{ctx} decades"));
    same64(n.vmin(), f(&v["vmin"]), &format_args!("{ctx} vmin"));
}

/// Every case of a normaliser: s64, s, index, rgb.
fn check_cases(n: &Normaliser, cases: &Value, lut: &Lut, ctx: &str) -> usize {
    let mut count = 0;
    for c in cases.as_array().unwrap() {
        let v = b64(&c["v_bits"]);
        same64(f(&c["v"]), v, &format_args!("{ctx} decimal vs bits {c}"));
        let ctx = format!("{ctx} {} v={v:e}", c["tag"]);
        same64(n.apply_f64(v), f(&c["s64"]), &format_args!("{ctx} s64"));
        let s = n.apply(v);
        same32(s, b32(&c["s_bits"]), &format_args!("{ctx} s"));
        let want_index = u(&c["index"]);
        match lut_index(s) {
            Some(i) => assert_eq!(usize::from(i), want_index, "{ctx} index"),
            None => {
                // Python's lut_index maps NaN to 0 and to_rgb masks it; Rust says None.
                assert!(s.is_nan() && want_index == 0, "{ctx} index");
            }
        }
        assert_eq!(to_rgb(f64::from(s), lut, false), rgb(&c["rgb"]), "{ctx} rgb");
        count += 1;
    }
    count
}

#[test]
fn colour_constants_and_specs() {
    let doc = load("colour.json");
    let k = &doc["constants"];
    assert_eq!(u(&k["lut_size"]), LUT_SIZE);
    assert_eq!(rgb(&k["masked_rgb"]), MASKED_RGB);
    same64(f(&k["default_decades"]), DEFAULT_DECADES, &"default_decades");
    let specs = k["display_specs"].as_object().unwrap();
    assert_eq!(specs.len(), DisplayKind::ALL.len());
    for (name, sv) in specs {
        let kind = display_kind(&Value::String(name.clone()));
        let spec = display_spec(kind);
        assert_eq!(spec.scale, scale(&sv["scale"]), "{name}");
        assert_eq!(spec.lut, lut_name(&sv["lut"]), "{name}");
        assert_eq!(spec.label, sv["label"].as_str().unwrap(), "{name}");
    }
    let peak = display_spec(DisplayKind::PeakMag);
    assert_eq!((peak.scale, peak.lut), (Scale::Log, LutName::Magnitude));
}

#[test]
fn colour_normaliser_for() {
    let doc = load("colour.json");
    let attrs = &doc["display_attrs"];
    let mut n_cases = 0;
    for c in doc["normaliser_for"].as_array().unwrap() {
        let kind = display_kind(&c["kind"]);
        let surface = c["surface"].as_bool().unwrap();
        let key = if surface {
            format!("surface_{}_vmax", kind.as_str())
        } else {
            format!("{}_vmax", kind.as_str())
        };
        let n = normaliser_for(kind, f(&attrs[&key]), None, None).unwrap();
        check_params(&n, c, &format!("normaliser_for {c}"));
        n_cases += 1;
    }
    assert!(n_cases >= 2);
}

#[test]
fn colour_normalisers() {
    // Every block (the normaliser does not depend on the kind's name), built with
    // `Normaliser::new`.
    let doc = load("colour.json");
    let luts = golden_luts();
    let attrs = &doc["display_attrs"];
    let mut total = 0;
    let blocks = doc["normalisers"].as_array().unwrap();
    assert!(!blocks.is_empty());
    let mut used = 0;
    for blk in blocks {
        let p = &blk["normaliser"];
        let name = blk["kind"].as_str().unwrap();
        let sc = scale(&p["scale"]);
        let lut = lut_name(&blk["lut"]);
        assert_eq!(lut, LutName::Magnitude);
        let vmax = f(&attrs[&format!("{name}_vmax")]);
        let n = Normaliser::new(sc, vmax, DEFAULT_DECADES).unwrap();
        let kind = display_kind(&blk["kind"]);
        assert_eq!(normaliser_for(kind, vmax, Some(sc), None).unwrap(), n);
        assert_eq!(blk["default_scale"].as_bool().unwrap(), sc == display_spec(kind).scale);
        let ctx = format!("{name} {sc:?}");
        check_params(&n, p, &ctx);
        total += check_cases(&n, &blk["cases"], luts.get(lut), &ctx);
        used += 1;
    }
    assert_eq!(used, blocks.len());
    assert_eq!(total, used * 500);
}

#[test]
fn colour_vs_and_slip() {
    let doc = load("colour.json");
    let luts = golden_luts();
    let mut total = 0;
    for blk in doc["vs"].as_array().unwrap() {
        let n = vs_normaliser(f(&blk["p1"]), f(&blk["p99"])).unwrap();
        check_params(&n, &blk["normaliser"], "vs");
        assert_eq!(lut_name(&blk["lut"]), LutName::Vs);
        total += check_cases(&n, &blk["cases"], &luts.vs, &format!("vs {}", blk["p1"]));
    }
    let blk = &doc["slip"];
    let n = slip_normaliser(f(&blk["slip_max_m"])).unwrap();
    check_params(&n, &blk["normaliser"], "slip");
    total += check_cases(&n, &blk["cases"], &luts.slip, "slip");
    assert!(total > 0);
}

#[test]
fn colour_lut_index() {
    let doc = load("colour.json");
    let mut n = 0;
    for c in doc["lut_index"].as_array().unwrap() {
        let s = b64(&c["s_bits"]);
        let tag = c["tag"].as_str().unwrap();
        let want = u(&c["index"]);
        match lut_index_f64(s) {
            Some(i) => assert_eq!(usize::from(i), want, "{c}"),
            None => assert!(s.is_nan() && want == 0, "{c}"),
        }
        // f32 inputs (as the shader and the pipeline see them) through the f32 entry point.
        if tag.ends_with("_f32") {
            let s32 = s as f32;
            assert_eq!(f64::from(s32).to_bits(), s.to_bits(), "{c}: not an f32 value");
            assert_eq!(lut_index(s32).map(usize::from), Some(want), "{c}");
        }
        n += 1;
    }
    assert_eq!(n, 58);
}

#[test]
fn colour_masking() {
    let doc = load("colour.json");
    let luts = golden_luts();
    for c in doc["masking"].as_array().unwrap() {
        let lut = luts.get(lut_name(&c["lut"]));
        let got = to_rgb(f(&c["s"]), lut, c["mask"].as_bool().unwrap());
        assert_eq!(got, rgb(&c["rgb"]), "{c}");
    }
}

#[test]
fn luts_reference_equals_golden() {
    let doc = load("luts.json");
    assert_eq!(u(&doc["lut_size"]), LUT_SIZE);
    assert_eq!(rgb(&doc["masked_rgb"]), MASKED_RGB);
    let golden = golden_luts();
    let reference = Luts::reference();
    for name in LutName::ALL {
        let (g, r) = (golden.get(*name), reference.get(*name));
        assert_eq!(g.rgb.len(), LUT_SIZE);
        for i in 0..LUT_SIZE {
            assert_eq!(r.rgb[i], g.rgb[i], "{} entry {i}", name.as_str());
        }
    }
    assert_eq!(doc["luts"].as_object().unwrap().len(), LutName::ALL.len());
}
