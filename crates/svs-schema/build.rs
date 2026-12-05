//! Generates `schema_gen.rs` from `schema/svs-format.json` (DESIGN.md §4.4).
//!
//! The generator emits whatever `enums`, `keys`, attributes and `datasets` the JSON has,
//! and hard-fails only on what Rust code uses: `format_version`, `readers_accept`, the
//! typed enums marked required in [`TYPED_ENUMS`] and the keys in [`REQUIRED_KEYS`].
//! Optional typed enums are generated when present; other keys are carried through or
//! ignored. A missing JSON is a build error.

use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Enums of the JSON that become Rust enums (JSON key, Rust type name, doc, required:
/// Rust code uses the type, so a JSON without it is refused).
const TYPED_ENUMS: &[(&str, &str, &str, bool)] = &[
    ("fields", "Field", "A stored wavefield field (§26.1: `mag`).", false),
    ("display_kinds", "DisplayKind", "A display kind (DESIGN.md §7, §26.3).", true),
    ("lut_names", "LutName", "A colour lookup table stored under `/display/lut`.", true),
];

/// Attribute-name templates (`keys`) Rust code fills.
const REQUIRED_KEYS: &[&str] = &["stats", "surface_stats"];

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed=build.rs");
    let path = manifest.join("../../schema/svs-format.json");
    println!("cargo:rerun-if-changed={}", path.display());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "svs-schema: cannot read {} ({e}); generate it with the Python package's schema \
             export",
            path.display()
        )
    });
    let json: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("svs-schema: {} is not JSON: {e}", path.display()));
    let code = generate(&json, &path);
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("schema_gen.rs");
    std::fs::write(&out, code).unwrap();
}

fn obj<'a>(v: &'a Value, key: &str) -> Option<&'a Map<String, Value>> {
    v.get(key).and_then(Value::as_object)
}

fn str_list(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .map(|x| match x {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

fn camel(s: &str) -> String {
    let mut out = String::new();
    let mut up = true;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            if up {
                out.push(c.to_ascii_uppercase());
            } else {
                out.push(c);
            }
            up = false;
        } else {
            up = true;
        }
    }
    if out.chars().next().is_none_or(|c| c.is_ascii_digit()) {
        out.insert(0, 'V');
    }
    out
}

fn upper_ident(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' })
        .collect();
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() || out.chars().next().unwrap().is_ascii_digit() {
        format!("T_{out}")
    } else {
        out
    }
}

/// `{name}` placeholders of a template, in order of appearance.
fn placeholders(template: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        let Some(len) = rest[start..].find('}') else { break };
        let name = &rest[start + 1..start + len];
        if !out.iter().any(|n| n == name) {
            out.push(name.to_string());
        }
        rest = &rest[start + len + 1..];
    }
    out
}

/// A `format!` string for a template: placeholders become `{name}` captures of the params.
fn format_string(template: &str) -> String {
    template.replace('"', "\\\"")
}

/// Rust parameter type for a template field; `generated` lists the typed enums emitted.
fn param_type(name: &str, field: Option<&Value>, generated: &[&'static str]) -> &'static str {
    let typed = |key: &str| {
        TYPED_ENUMS
            .iter()
            .find(|(k, ty, _, _)| *k == key && generated.contains(ty))
            .map(|(_, ty, _, _)| *ty)
    };
    if let Some(f) = field {
        return match f.get("kind").and_then(Value::as_str) {
            Some("enum") => {
                typed(f.get("enum").and_then(Value::as_str).unwrap_or("")).unwrap_or("&str")
            }
            Some("range") => "u32",
            _ => "&str",
        };
    }
    // No field description (keys, or an abridged JSON): infer from the name.
    match name {
        "field" => typed("fields").unwrap_or("&str"),
        "kind" => typed("display_kinds").unwrap_or("&str"),
        "level" => "u32",
        _ => "&str",
    }
}

fn lit(s: &str) -> String {
    format!("{s:?}")
}

fn generate(json: &Value, path: &Path) -> String {
    let mut c = String::new();
    let u32_of = |k: &str| {
        json.get(k)
            .and_then(Value::as_u64)
            .unwrap_or_else(|| panic!("svs-schema: {k} missing in {}", path.display()))
    };
    writeln!(
        c,
        "// @generated by crates/svs-schema/build.rs from {}. Do not edit.",
        path.display()
    )
    .unwrap();
    writeln!(c, "/// Path of the schema JSON this was generated from.").unwrap();
    writeln!(c, "pub const SCHEMA_SOURCE: &str = {};", lit(&path.display().to_string())).unwrap();
    writeln!(c, "/// `schema_version` of the JSON.").unwrap();
    writeln!(c, "pub const SCHEMA_VERSION: u32 = {};", u32_of("schema_version")).unwrap();
    writeln!(c, "/// The format version `prepare` writes (`format_version`).").unwrap();
    writeln!(c, "pub const FORMAT_VERSION: u32 = {};", u32_of("format_version")).unwrap();
    let accept: Vec<String> = json
        .get("readers_accept")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_u64).map(|v| v.to_string()).collect())
        .unwrap_or_default();
    assert!(
        !accept.is_empty(),
        "svs-schema: readers_accept missing or empty in {}",
        path.display()
    );
    writeln!(
        c,
        "/// Format versions a reader must accept (`readers_accept`); all others are refused."
    )
    .unwrap();
    writeln!(c, "pub const FORMAT_VERSIONS: &[u32] = &[{}];", accept.join(", ")).unwrap();

    let file = json.get("file").cloned().unwrap_or(Value::Null);
    let fs = |k: &str, d: &str| file.get(k).and_then(Value::as_str).unwrap_or(d).to_string();
    writeln!(c, "/// File name suffix of a store.").unwrap();
    writeln!(c, "pub const FILE_SUFFIX: &str = {};", lit(&fs("suffix", ".svs.h5"))).unwrap();
    writeln!(c, "/// The world frame string (root attribute `world_frame`).").unwrap();
    writeln!(c, "pub const WORLD_FRAME: &str = {};", lit(&fs("world_frame", ""))).unwrap();
    writeln!(c, "/// Name of the units attribute every dataset carries.").unwrap();
    writeln!(c, "pub const UNITS_ATTR: &str = {};", lit(&fs("units_attr", "units"))).unwrap();

    // Enums.
    let enums = obj(json, "enums").cloned().unwrap_or_default();
    let mut generated = Vec::new();
    for (key, ty, doc, required) in TYPED_ENUMS {
        let values = enums.get(*key).map(str_list).unwrap_or_default();
        if values.is_empty() {
            assert!(!required, "svs-schema: enums.{key} missing or empty in {}", path.display());
            println!("cargo:warning=svs-schema: enums.{key} absent; no {ty} type generated");
            continue;
        }
        generated.push(*ty);
        writeln!(c, "\n/// {doc}").unwrap();
        writeln!(c, "///\n/// Generated from `enums.{key}`; serialises as the store's own string.")
            .unwrap();
        writeln!(c, "#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]").unwrap();
        writeln!(c, "pub enum {ty} {{").unwrap();
        for v in &values {
            writeln!(c, "    /// `{v}`").unwrap();
            writeln!(c, "    #[serde(rename = {})]", lit(v)).unwrap();
            writeln!(c, "    {},", camel(v)).unwrap();
        }
        writeln!(c, "}}").unwrap();
        writeln!(c, "impl {ty} {{").unwrap();
        writeln!(c, "    /// Every value, in schema order.").unwrap();
        let all: Vec<String> = values.iter().map(|v| format!("Self::{}", camel(v))).collect();
        writeln!(c, "    pub const ALL: &'static [Self] = &[{}];", all.join(", ")).unwrap();
        writeln!(c, "    /// The store's string for this value.").unwrap();
        writeln!(c, "    pub const fn as_str(self) -> &'static str {{\n        match self {{")
            .unwrap();
        for v in &values {
            writeln!(c, "            Self::{} => {},", camel(v), lit(v)).unwrap();
        }
        writeln!(c, "        }}\n    }}\n}}").unwrap();
        writeln!(c, "impl core::fmt::Display for {ty} {{\n    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {{\n        f.write_str(self.as_str())\n    }}\n}}").unwrap();
        writeln!(c, "impl core::str::FromStr for {ty} {{\n    type Err = UnknownName;\n    fn from_str(s: &str) -> Result<Self, UnknownName> {{\n        match s {{").unwrap();
        for v in &values {
            writeln!(c, "            {} => Ok(Self::{}),", lit(v), camel(v)).unwrap();
        }
        writeln!(c, "            _ => Err(UnknownName {{ kind: {}, name: s.to_string() }}),\n        }}\n    }}\n}}", lit(ty)).unwrap();
    }
    // All enums, also as string lists.
    writeln!(c, "\n/// Every `enums` list of the schema as strings (including the typed ones).")
        .unwrap();
    writeln!(c, "pub mod enums {{").unwrap();
    for (key, values) in &enums {
        let vs: Vec<String> = str_list(values).iter().map(|v| lit(v)).collect();
        writeln!(c, "    /// `enums.{key}`.").unwrap();
        writeln!(c, "    pub const {}: &[&str] = &[{}];", upper_ident(key), vs.join(", ")).unwrap();
    }
    writeln!(c, "}}").unwrap();

    // Attribute key templates.
    writeln!(c, "\n/// Attribute-name templates (`keys`) with typed fill functions.").unwrap();
    writeln!(c, "pub mod keys {{\n    #[allow(unused_imports)]\n    use super::*;").unwrap();
    let keys = obj(json, "keys").cloned().unwrap_or_default();
    for k in REQUIRED_KEYS {
        assert!(
            keys.get(*k).and_then(Value::as_str).is_some(),
            "svs-schema: keys.{k} missing in {}",
            path.display()
        );
    }
    for (name, tpl) in &keys {
        if let Some(tpl) = tpl.as_str() {
            emit_template(&mut c, name, tpl, None, "KeyTemplate", &generated);
        }
    }
    writeln!(c, "}}").unwrap();

    // Attributes.
    let attr_entry = |a: &Value| -> String {
        let name = a.get("name").and_then(Value::as_str).unwrap_or_default();
        let ty = a.get("type").and_then(Value::as_str).unwrap_or("str");
        let req = a.get("required").and_then(Value::as_bool).unwrap_or(true);
        format!("AttrSpec {{ name: {}, ty: {}, required: {req} }}", lit(name), lit(ty))
    };
    let root: Vec<String> = json
        .get("root_attrs")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(attr_entry).collect())
        .unwrap_or_default();
    writeln!(c, "\n/// Root attributes (`root_attrs`).").unwrap();
    writeln!(c, "pub const ROOT_ATTRS: &[AttrSpec] = &[\n    {}\n];", root.join(",\n    "))
        .unwrap();
    let mut groups = BTreeMap::new();
    if let Some(g) = obj(json, "group_attrs") {
        for (group, v) in g {
            // Either a list of attrs or an object with an `attrs` list.
            let list = v.as_array().or_else(|| v.get("attrs").and_then(Value::as_array));
            let items: Vec<String> =
                list.map(|a| a.iter().map(attr_entry).collect()).unwrap_or_default();
            groups.insert(group.clone(), items);
        }
    }
    writeln!(c, "/// Group attributes (`group_attrs`), keyed by group path template.").unwrap();
    writeln!(c, "pub const GROUP_ATTRS: &[(&str, &[AttrSpec])] = &[").unwrap();
    for (g, items) in &groups {
        writeln!(c, "    ({}, &[{}]),", lit(g), items.join(", ")).unwrap();
    }
    writeln!(c, "];").unwrap();

    // Datasets.
    let datasets = json.get("datasets").and_then(Value::as_array).cloned().unwrap_or_default();
    writeln!(c, "\n/// Every dataset of the store (`datasets`).").unwrap();
    writeln!(c, "pub const DATASETS: &[DatasetSpec] = &[").unwrap();
    let mut named = Vec::new();
    for d in &datasets {
        let Some(template) = d.get("template").and_then(Value::as_str) else {
            println!("cargo:warning=svs-schema: a dataset without a template skipped");
            continue;
        };
        let constant = d
            .get("constant")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| upper_ident(template));
        // A string, or an object with a `name` (tolerating a richer codec description).
        let s = |k: &str| {
            d.get(k)
                .and_then(|v| v.as_str().or_else(|| v.get("name").and_then(Value::as_str)))
                .unwrap_or_default()
                .to_string()
        };
        let shape: Vec<String> =
            d.get("shape").map(str_list).unwrap_or_default().iter().map(|v| lit(v)).collect();
        let attrs: Vec<String> = d
            .get("attrs")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|x| match x {
                        Value::String(s) => s.clone(),
                        o => o.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
                    })
                    .map(|n| lit(&n))
                    .collect()
            })
            .unwrap_or_default();
        writeln!(
            c,
            "    DatasetSpec {{ constant: {}, template: {}, dtype: {}, units: {}, class: {}, codec: {}, shape: &[{}], attrs: &[{}] }},",
            lit(&constant),
            lit(template),
            lit(&s("dtype")),
            lit(&s("units")),
            lit(&s("class")),
            lit(&s("codec")),
            shape.join(", "),
            attrs.join(", ")
        )
        .unwrap();
        named.push((constant, template.to_string(), d.get("fields").cloned()));
    }
    writeln!(c, "];").unwrap();
    writeln!(
        c,
        "\n/// Dataset path templates, one constant and one typed fill function per dataset."
    )
    .unwrap();
    writeln!(c, "pub mod paths {{\n    #[allow(unused_imports)]\n    use super::*;").unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for (constant, template, fields) in &named {
        if seen.insert(constant.clone()) {
            emit_template(
                &mut c,
                &constant.to_lowercase(),
                template,
                fields.as_ref(),
                "PathTemplate",
                &generated,
            );
        }
    }
    writeln!(c, "}}").unwrap();

    // The layout object, verbatim, parsed at run time by svs-store.
    let layout = json.get("layout").cloned().unwrap_or(Value::Null);
    writeln!(c, "\n/// The `layout` object of the schema, as JSON text.").unwrap();
    writeln!(c, "pub const LAYOUT_JSON: &str = {};", lit(&layout.to_string())).unwrap();
    c
}

fn emit_template(
    c: &mut String,
    name: &str,
    template: &str,
    fields: Option<&Value>,
    kind: &str,
    generated: &[&'static str],
) {
    let params = placeholders(template);
    let cname = upper_ident(name);
    let fname = name.to_lowercase().replace(|ch: char| !ch.is_ascii_alphanumeric(), "_");
    let plist: Vec<String> = params.iter().map(|p| lit(p)).collect();
    writeln!(c, "    /// `{template}`").unwrap();
    writeln!(
        c,
        "    pub const {cname}: {kind} = {kind} {{ template: {}, params: &[{}] }};",
        lit(template),
        plist.join(", ")
    )
    .unwrap();
    let args: Vec<String> = params
        .iter()
        .map(|p| format!("{}: {}", p, param_type(p, fields.and_then(|f| f.get(p)), generated)))
        .collect();
    writeln!(c, "    /// Fills `{template}`.").unwrap();
    writeln!(c, "    pub fn {fname}({}) -> String {{", args.join(", ")).unwrap();
    if params.is_empty() {
        writeln!(c, "        {}.to_string()\n    }}", lit(template)).unwrap();
    } else {
        writeln!(c, "        format!(\"{}\")\n    }}", format_string(template)).unwrap();
    }
}
