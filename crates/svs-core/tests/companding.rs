//! `Companding` against `testdata/golden/companding.json` (`format.compand`/`expand`,
//! RESULTS.md §0.1; R9).
//!
//! Tolerances, as the golden file's description states: codes exact, except values with a
//! `boundary_n` (just below or above a rounding boundary, where another libm may round
//! either way) within one code; `lo` and `span` within 1 binary64 ulp; decoded values
//! within 1 ulp in binary64 and in binary32 (libm `pow` vs NumPy's `power`).

use serde_json::Value;
use std::path::PathBuf;
use svs_core::Companding;

fn golden() -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/golden/companding.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn hex(v: &Value) -> u64 {
    u64::from_str_radix(v.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
}

fn f64_bits(v: &Value) -> f64 {
    f64::from_bits(hex(v))
}

fn ulps64(a: f64, b: f64) -> u64 {
    (a.to_bits() as i64).abs_diff(b.to_bits() as i64)
}

/// Checks one set (floor, span, every compand and expand vector); returns
/// (exact, boundary cases, boundary cases one code off).
fn check_set(set: &Value, decades: f64, bits: u32) -> (usize, usize, usize) {
    let (mut exact, mut boundary_ok, mut boundary_off) = (0usize, 0usize, 0usize);
    let c =
        Companding::new(f64_bits(&set["vref_bits"]), f64_bits(&set["vclip_bits"]), decades, bits)
            .unwrap();
    assert!(ulps64(c.log_floor(), f64_bits(&set["lo_bits"])) <= 1, "{c:?} lo");
    assert!(ulps64(c.span(), f64_bits(&set["span_bits"])) <= 1, "{c:?} span");
    for e in set["compand"].as_array().unwrap() {
        let v = f64_bits(&e["value_bits"]);
        let want = e["code"].as_u64().unwrap() as u8;
        let got = c.encode_f64(v);
        if got == want {
            exact += 1;
        } else if e.get("boundary_n").is_some() && got.abs_diff(want) <= 1 {
            boundary_off += 1;
        } else {
            panic!("{c:?} encode {v:e} ({}): {got} vs {want}", e["value_bits"]);
        }
        if e.get("boundary_n").is_some() {
            boundary_ok += 1;
        }
    }
    for d in set["expand"].as_array().unwrap() {
        let q = d["code"].as_u64().unwrap() as u8;
        let want64 = f64_bits(&d["value_bits"]);
        let want32 = f32::from_bits(hex(&d["value_f32_bits"]) as u32);
        let (got64, got32) = (c.decode_f64(q), c.decode(q));
        assert!(ulps64(got64, want64) <= 1, "{c:?} decode {q}: {got64:e} vs {want64:e}");
        let u32s = (got32.to_bits() as i64).abs_diff(want32.to_bits() as i64);
        assert!(u32s <= 1, "{c:?} decode {q} (f32): {got32:e} vs {want32:e}");
    }
    (exact, boundary_ok, boundary_off)
}

#[test]
fn encode_and_decode_match_the_golden_vectors() {
    let doc = golden();
    let decades = doc["constants"]["decades"].as_f64().unwrap();
    let bits = doc["constants"]["bits"].as_u64().unwrap() as u32;
    let (mut exact, mut boundary_ok, mut boundary_off) = (0usize, 0usize, 0usize);
    for set in doc["sets"].as_array().unwrap() {
        let (a, b, c) = check_set(set, decades, bits);
        (exact, boundary_ok, boundary_off) = (exact + a, boundary_ok + b, boundary_off + c);
    }
    eprintln!(
        "compand: {exact} exact; {boundary_ok} boundary cases, {boundary_off} of them one code off"
    );
    assert!(exact > 1500, "{exact} vectors");
}

/// Non-integer decades (the noise-aware floor, §30.3): each set carries its own.
#[test]
fn non_integer_decades_match_the_golden_vectors() {
    let doc = golden();
    let bits = doc["constants"]["bits"].as_u64().unwrap() as u32;
    let sets = doc["decades_sets"].as_array().expect("decades_sets");
    assert!(!sets.is_empty());
    let mut exact = 0;
    let mut fractional = 0;
    for set in sets {
        let decades = f64_bits(&set["decades_bits"]);
        assert_eq!(decades, set["decades"].as_f64().unwrap());
        fractional += usize::from(decades.fract() != 0.0);
        exact += check_set(set, decades, bits).0;
    }
    assert!(fractional > 0, "no non-integer decades in decades_sets");
    assert!(exact > 100, "{exact} vectors");
}
