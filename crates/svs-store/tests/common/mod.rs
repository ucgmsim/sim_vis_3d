//! Helpers shared by the store tests: paths, scratch stores, the Python reference
//! readers and JSON conversions.

#![allow(dead_code)]

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn fixture(name: &str) -> PathBuf {
    root().join(format!("testdata/stores/{name}.svs.h5"))
}

/// A real store under `.scratch/stores`, or `None` (with a note) when absent.
pub fn scratch(name: &str) -> Option<PathBuf> {
    let p = root().join(".scratch/stores").join(name);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("skipping: {} absent", p.display());
        None
    }
}

pub fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("svs-store-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The JSON a Python reference script (`tests/{script}`) writes for `store`, given its
/// last argument `arg`.
pub fn python(script: &str, store: &Path, arg: &str, tag: &str) -> Value {
    let out = tmp_dir(tag).join("expect.json");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(script);
    let status = Command::new("uv")
        .current_dir(root())
        .args(["run", "--quiet", "python"])
        .arg(&script)
        .arg(store)
        .arg(&out)
        .arg(arg)
        .status()
        .expect("`uv` on PATH (run the tests inside `nix develop`)");
    assert!(status.success(), "{} failed for {}", script.display(), store.display());
    let v = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    std::fs::remove_file(&out).ok();
    v
}

pub fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

pub fn u8s(v: &Value) -> Vec<u8> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect()
}

pub fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}
