//! Store-format constants generated from `schema/svs-format.json` (DESIGN.md §4.4).
//!
//! `format.py` is the single human-edited source of the store contract; WP-S turns it into
//! the schema JSON and `build.rs` turns that into this crate: the accepted format versions,
//! the enums ([`Field`], [`DisplayKind`], [`LutName`], [`MomentCurve`]),
//! attribute tables, and every dataset path template as a constant plus a typed fill
//! function in [`paths`]. `svs-store` must use only these (no hand-written `"/..."` paths).
//!
//! Owner: WP-R1. R0 wrote the generator; see `build.rs` for which JSON keys it relies on.

use core::fmt;

/// A name that is not in the schema's list for its enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownName {
    /// The Rust enum the name was parsed as.
    pub kind: &'static str,
    /// The name given.
    pub name: String,
}

impl fmt::Display for UnknownName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown {} {:?}", self.kind, self.name)
    }
}

impl std::error::Error for UnknownName {}

/// An attribute of the store (root or group).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttrSpec {
    /// Name, or name template such as `{kind}_vmax`.
    pub name: &'static str,
    /// Type: `int`, `float`, `bool`, `str`, `json`, `int[N]` or `float[N]`.
    pub ty: &'static str,
    /// Whether every store has it.
    pub required: bool,
}

/// A dataset of the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetSpec {
    /// format.py constant name, e.g. `WAVEFIELD`.
    pub constant: &'static str,
    /// Path template, e.g. `/vol{level}/{field}`.
    pub template: &'static str,
    /// NumPy dtype string, e.g. `<f4`.
    pub dtype: &'static str,
    /// Value of the units attribute (`{name}` means the unit per field value).
    pub units: &'static str,
    /// Dataset class (`wavefield`, `time`, ...); empty if the JSON has none.
    pub class: &'static str,
    /// Codec name (`zstd`, `gzip`); empty if the JSON has none.
    pub codec: &'static str,
    /// Symbolic shape, e.g. `["nt", "ni_L", "nj_L", "nkv_L"]`.
    pub shape: &'static [&'static str],
    /// Names of the dataset's attributes.
    pub attrs: &'static [&'static str],
}

/// A path template with `{name}` placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathTemplate {
    /// The template text.
    pub template: &'static str,
    /// Placeholder names in order of appearance.
    pub params: &'static [&'static str],
}

/// An attribute-name template with `{name}` placeholders (the schema's `keys`).
pub type KeyTemplate = PathTemplate;

impl PathTemplate {
    /// Fills the placeholders by name; `None` if one is missing.
    ///
    /// The generated functions in [`paths`] and [`keys`] are the typed way; this is for
    /// generic code such as a store validator.
    pub fn fill_with(&self, value: impl Fn(&str) -> Option<String>) -> Option<String> {
        let mut out = String::with_capacity(self.template.len() + 16);
        let mut rest = self.template;
        while let Some(start) = rest.find('{') {
            let end = start + rest[start..].find('}')?;
            out.push_str(&rest[..start]);
            out.push_str(&value(&rest[start + 1..end])?);
            rest = &rest[end + 1..];
        }
        out.push_str(rest);
        Some(out)
    }
}

include!(concat!(env!("OUT_DIR"), "/schema_gen.rs"));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_tables_are_consistent() {
        assert!(FORMAT_VERSIONS.contains(&FORMAT_VERSION));
        assert_eq!("peak_mag".parse::<DisplayKind>().unwrap(), DisplayKind::PeakMag);
        assert_eq!(MomentCurve::Sw4MuPrefiltered.to_string(), "sw4_mu_prefiltered");
        assert_eq!(paths::volume(2, Field::Mag), "/vol2/mag");
        assert_eq!(paths::time_frame_s(), "/time/frame_s");
        let filled = paths::VOLUME.fill_with(|p| Some(p.to_uppercase())).unwrap();
        assert_eq!(filled, "/volLEVEL/FIELD");
        assert!(DATASETS.iter().any(|d| d.constant == "VOLUME" && d.dtype == "|u1"));
    }
}
