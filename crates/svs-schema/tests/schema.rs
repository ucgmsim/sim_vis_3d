//! WP-R1 acceptance for svs-schema (DESIGN.md §4.4, §19): the crate was generated from
//! the real `schema/svs-format.json` (not the hand-written fallback), and the generated
//! tables agree with that JSON.

use serde_json::Value;
use std::path::PathBuf;
use svs_schema::*;

fn schema() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../schema/svs-format.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (WP-S writes it)", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect()
}

#[test]
#[allow(clippy::assertions_on_constants)] // a failing test, not a failing build
fn schema_is_not_the_fallback() {
    assert!(
        !SCHEMA_IS_FALLBACK,
        "svs-schema was generated from fallback/svs-format.json: schema/svs-format.json is missing"
    );
}

#[test]
fn versions_match_the_json() {
    let s = schema();
    assert_eq!(u64::from(SCHEMA_VERSION), s["schema_version"].as_u64().unwrap());
    assert_eq!(u64::from(FORMAT_VERSION), s["format_version"].as_u64().unwrap());
    let accept: Vec<u64> =
        s["readers_accept"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(FORMAT_VERSIONS.iter().map(|&v| u64::from(v)).collect::<Vec<_>>(), accept);
}

#[test]
fn typed_enums_match_the_json() {
    let s = schema();
    let e = &s["enums"];
    fn names<T: Copy + std::fmt::Display>(all: &[T]) -> Vec<String> {
        all.iter().map(|v| v.to_string()).collect()
    }
    assert_eq!(names(Field::ALL), strings(&e["fields"]));
    assert_eq!(names(DisplayKind::ALL), strings(&e["display_kinds"]));
    assert_eq!(names(LutName::ALL), strings(&e["lut_names"]));
    assert_eq!(names(MomentCurve::ALL), strings(&e["moment_rate_curves"]));
    // Parsing round-trips and rejects unknown names.
    for k in DisplayKind::ALL {
        assert_eq!(k.to_string().parse::<DisplayKind>().unwrap(), *k);
    }
    assert!("nope".parse::<DisplayKind>().is_err());
}

#[test]
fn string_enums_and_keys_match_the_json() {
    let s = schema();
    let e = &s["enums"];
    // Every enum list is generated as strings (whatever the Python side adds).
    let pairs: &[(&str, &[&str])] = &[
        ("stats_measures", enums::STATS_MEASURES),
        ("stats_statistics", enums::STATS_STATISTICS),
        ("material_names", enums::MATERIAL_NAMES),
        ("display_kinds", enums::DISPLAY_KINDS),
        ("fields", enums::FIELDS),
    ];
    for (key, got) in pairs {
        assert_eq!(got.to_vec(), strings(&e[*key]), "{key}");
    }
    assert_eq!(keys::DISPLAY.template, s["keys"]["display"].as_str().unwrap());
    assert_eq!(keys::STATS.template, s["keys"]["stats"].as_str().unwrap());
    assert_eq!(keys::display(DisplayKind::PeakMag), "peak_mag_vmax");
    assert_eq!(keys::surface_stats("mag", "p99.9"), "surface_mag_p99.9");
}

#[test]
fn every_dataset_is_generated() {
    let s = schema();
    let json = s["datasets"].as_array().unwrap();
    assert_eq!(DATASETS.len(), json.len());
    for d in json {
        let template = d["template"].as_str().unwrap();
        let spec = DATASETS
            .iter()
            .find(|g| g.template == template)
            .unwrap_or_else(|| panic!("{template} not generated"));
        assert_eq!(spec.dtype, d["dtype"].as_str().unwrap(), "{template}");
        assert_eq!(spec.units, d["units"].as_str().unwrap_or(""), "{template}");
        let codec = d.get("codec").and_then(|c| c.as_str()).unwrap_or("");
        assert_eq!(spec.codec, codec, "{template}");
    }
}
