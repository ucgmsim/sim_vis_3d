//! Store-format constants generated from `schema/svs-format.json` (DESIGN.md §4).
//!
//! `format.py` is the single human-edited source of the store contract; the Python package
//! turns it into the schema JSON and `build.rs` turns that into this module: the accepted
//! format versions, the enums ([`DisplayKind`], [`LutName`]), every dataset path template
//! as a constant plus a typed fill function in [`paths`], the attribute names in [`attrs`]
//! and the layout values in [`layout`]. The reader uses only these (no hand-written
//! `"/..."` paths or attribute names).

/// A path or attribute-name template with `{name}` placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathTemplate {
    /// The template text.
    pub template: &'static str,
    /// Placeholder names in order of appearance.
    pub params: &'static [&'static str],
}

include!(concat!(env!("OUT_DIR"), "/schema_gen.rs"));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_tables_are_consistent() {
        assert!(FORMAT_VERSIONS.contains(&FORMAT_VERSION));
        assert_eq!(DisplayKind::PeakMag.as_str(), "peak_mag");
        assert_eq!(paths::grids_volume(1, 2), "/grids/1/vol2/mag");
        assert_eq!(paths::GRIDS_VOLUME.params, ["grid", "level"]);
        assert_eq!(paths::time_frame_s(), "/time/frame_s");
        assert_eq!(keys::display(DisplayKind::PeakMag), "peak_mag_vmax");
        assert_eq!(keys::surface_stats("mag", "p99.9"), "surface_mag_p99.9");
        assert_eq!((attrs::FORMAT_VERSION, attrs::P1), ("format_version", "p1"));
        assert_eq!((layout::CHUNK_TABLE_PREFIX, layout::ZSTD_FILTER_ID), ("/index", 32015));
    }
}
