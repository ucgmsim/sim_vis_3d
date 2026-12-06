//! The store-format constants the reader uses (DESIGN.md §4), by hand.
//!
//! `format.py` is the single human-edited source of the store contract. This module holds
//! the few pieces the Rust reader needs: the accepted format versions, the enums
//! ([`DisplayKind`], [`LutName`]), the dataset paths in [`paths`], the group paths in
//! [`groups`], the attribute names in [`attrs`] and the layout values in [`layout`]. The
//! test below checks every one of them against the committed fixture stores
//! (`testdata/stores/`, written by the Python package), so a change to `format.py` that
//! this module does not follow fails a test once the fixtures are regenerated.

/// Format versions a reader accepts (`readers_accept`); all others are refused.
pub(crate) const FORMAT_VERSIONS: &[u32] = &[3];

/// A display kind (`enums.display_kinds`); serialises as the store's own string.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DisplayKind {
    /// `mag`
    Mag,
    /// `peak_mag`
    PeakMag,
}

impl DisplayKind {
    /// Every value, in schema order.
    pub const ALL: &'static [Self] = &[Self::Mag, Self::PeakMag];

    /// The store's string for this value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Mag => "mag",
            Self::PeakMag => "peak_mag",
        }
    }
}

impl std::fmt::Display for DisplayKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A colour lookup table stored under `/display/lut` (`enums.lut_names`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LutName {
    /// `magnitude`
    Magnitude,
    /// `vs`
    Vs,
    /// `slip`
    Slip,
}

impl LutName {
    /// Every value, in schema order.
    #[cfg(test)]
    pub(crate) const ALL: &'static [Self] = &[Self::Magnitude, Self::Vs, Self::Slip];

    /// The store's string for this value.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Magnitude => "magnitude",
            Self::Vs => "vs",
            Self::Slip => "slip",
        }
    }
}

/// Group paths (`groups`).
pub mod groups {
    /// `/display`
    pub(crate) const DISPLAY: &str = "/display";
    /// `/rupture`
    pub(crate) const RUPTURE: &str = "/rupture";
    /// `/rupture/segments`
    pub(crate) const RUPTURE_SEGMENTS: &str = "/rupture/segments";
    /// `/context`
    pub(crate) const CONTEXT: &str = "/context";
    /// `/context/lines`
    pub(crate) const CONTEXT_LINES: &str = "/context/lines";

    /// `/grids/{grid}`
    pub(crate) fn grid(grid: u32) -> String {
        format!("/grids/{grid}")
    }
}

/// Attribute-name templates (`keys`).
pub mod keys {
    use super::DisplayKind;

    /// `{kind}_vmax`
    pub(crate) fn display(kind: DisplayKind) -> String {
        format!("{kind}_vmax")
    }

    /// `surface_{kind}_vmax`
    pub(crate) fn surface_display(kind: DisplayKind) -> String {
        format!("surface_{kind}_vmax")
    }
}

/// Dataset paths (`datasets[].template`), filled.
pub mod paths {
    use super::LutName;

    /// `/time/frame_s`
    pub(crate) const TIME_FRAME_S: &str = "/time/frame_s";
    /// `/peak/surface_mag`
    pub const SURFACE_PEAK: &str = "/peak/surface_mag";
    /// `/material/surface_vs_code`
    pub const MATERIAL_VS_SURFACE_CODE: &str = "/material/surface_vs_code";
    /// `/grid/surface_elevation_m`
    pub const GRID_SURFACE_ELEVATION_M: &str = "/grid/surface_elevation_m";
    /// `/grid/layer_depth_m`
    pub(crate) const GRID_LAYER_DEPTH_M: &str = "/grid/layer_depth_m";
    /// `/grid/layer_weight`
    pub(crate) const GRID_LAYER_WEIGHT: &str = "/grid/layer_weight";
    /// `/rupture/slip_time_s`
    pub(crate) const RUPTURE_SLIP_TIME_S: &str = "/rupture/slip_time_s";
    /// `/rupture/moment_rate/time_s`
    pub(crate) const MOMENT_RATE_TIME_S: &str = "/rupture/moment_rate/time_s";
    /// `/rupture/moment_rate/sw4_mu_prefiltered`
    pub(crate) const MOMENT_RATE: &str = "/rupture/moment_rate/sw4_mu_prefiltered";
    /// `/context/places/xy_km`
    pub(crate) const PLACE_XY_KM: &str = "/context/places/xy_km";
    /// `/context/places/elevation_m`
    pub(crate) const PLACE_ELEVATION_M: &str = "/context/places/elevation_m";
    /// `/context/places/kind`
    pub(crate) const PLACE_KIND: &str = "/context/places/kind";
    /// `/context/places/rank`
    pub(crate) const PLACE_RANK: &str = "/context/places/rank";
    /// `/context/places/source`
    pub(crate) const PLACE_SOURCE: &str = "/context/places/source";
    /// `/context/places/name_offsets`
    pub(crate) const PLACE_NAME_OFFSETS: &str = "/context/places/name_offsets";
    /// `/context/places/name_utf8`
    pub(crate) const PLACE_NAME_UTF8: &str = "/context/places/name_utf8";

    /// `/surface{level}/mag`
    pub fn surface(level: u32) -> String {
        format!("/surface{level}/mag")
    }
    /// `/grids/{grid}/vol{level}/mag`
    pub fn grids_volume(grid: u32, level: u32) -> String {
        format!("/grids/{grid}/vol{level}/mag")
    }
    /// `/grids/{grid}/peak/mag`
    pub fn grids_peak(grid: u32) -> String {
        format!("/grids/{grid}/peak/mag")
    }
    /// `/grids/{grid}/peak/mag_level0`
    pub fn grids_peak_level0(grid: u32) -> String {
        format!("/grids/{grid}/peak/mag_level0")
    }
    /// `/grids/{grid}/material/vol{level}/vs_code`
    pub fn grids_material_vs_code(grid: u32, level: u32) -> String {
        format!("/grids/{grid}/material/vol{level}/vs_code")
    }
    /// `/grids/{grid}/grid/layer_depth_m`
    pub(crate) fn grids_layer_depth_m(grid: u32) -> String {
        format!("/grids/{grid}/grid/layer_depth_m")
    }
    /// `/grids/{grid}/grid/layer_weight`
    pub(crate) fn grids_layer_weight(grid: u32) -> String {
        format!("/grids/{grid}/grid/layer_weight")
    }
    /// `/grids/{grid}/grid/surface_elevation_m`
    pub(crate) fn grids_surface_elevation_m(grid: u32) -> String {
        format!("/grids/{grid}/grid/surface_elevation_m")
    }
    /// `/display/lut/{name}`
    pub(crate) fn lut(name: LutName) -> String {
        format!("/display/lut/{}", name.as_str())
    }
    /// `/rupture/segments/{segment}/quad_vertices_km`
    pub(crate) fn segment_quad_vertices_km(segment: &str) -> String {
        format!("/rupture/segments/{segment}/quad_vertices_km")
    }
    /// `/rupture/segments/{segment}/triangles`
    pub(crate) fn segment_triangles(segment: &str) -> String {
        format!("/rupture/segments/{segment}/triangles")
    }
    /// `/rupture/segments/{segment}/cell_ij`
    pub(crate) fn segment_cell_ij(segment: &str) -> String {
        format!("/rupture/segments/{segment}/cell_ij")
    }
    /// `/rupture/segments/{segment}/slip_m`
    pub(crate) fn segment_slip_m(segment: &str) -> String {
        format!("/rupture/segments/{segment}/slip_m")
    }
    /// `/rupture/segments/{segment}/final_slip_m`
    pub(crate) fn segment_final_slip_m(segment: &str) -> String {
        format!("/rupture/segments/{segment}/final_slip_m")
    }
    /// `/rupture/segments/{segment}/onset_s`
    pub(crate) fn segment_onset_s(segment: &str) -> String {
        format!("/rupture/segments/{segment}/onset_s")
    }
    /// `/rupture/isochrones/{segment}/level_s`
    pub(crate) fn isochrone_level_s(segment: &str) -> String {
        format!("/rupture/isochrones/{segment}/level_s")
    }
    /// `/rupture/isochrones/{segment}/polylines`
    pub(crate) fn isochrone_polylines(segment: &str) -> String {
        format!("/rupture/isochrones/{segment}/polylines")
    }
    /// `/rupture/isochrones/{segment}/offsets`
    pub(crate) fn isochrone_offsets(segment: &str) -> String {
        format!("/rupture/isochrones/{segment}/offsets")
    }
    /// `/context/lines/{line_kind}/vertices_km`
    pub(crate) fn line_vertices_km(line_kind: &str) -> String {
        format!("/context/lines/{line_kind}/vertices_km")
    }
    /// `/context/lines/{line_kind}/offsets`
    pub(crate) fn line_offsets(line_kind: &str) -> String {
        format!("/context/lines/{line_kind}/offsets")
    }
    /// `/context/lines/{line_kind}/closed`
    pub(crate) fn line_closed(line_kind: &str) -> String {
        format!("/context/lines/{line_kind}/closed")
    }
    /// `/context/lines/{line_kind}/source`
    pub(crate) fn line_source(line_kind: &str) -> String {
        format!("/context/lines/{line_kind}/source")
    }
    /// `/context/lines/{line_kind}/name_offsets`
    pub(crate) fn line_name_offsets(line_kind: &str) -> String {
        format!("/context/lines/{line_kind}/name_offsets")
    }
    /// `/context/lines/{line_kind}/name_utf8`
    pub(crate) fn line_name_utf8(line_kind: &str) -> String {
        format!("/context/lines/{line_kind}/name_utf8")
    }
}

/// The attribute names the reader uses (root, group and dataset attributes).
pub(crate) mod attrs {
    pub(crate) const AZIMUTH_DEG: &str = "azimuth_deg";
    pub(crate) const CODEC: &str = "codec";
    pub(crate) const CODE_STEP: &str = "code_step";
    pub(crate) const CONTEXT_ATTRIBUTION: &str = "attribution";
    pub(crate) const CONTEXT_SOURCES: &str = "sources";
    pub(crate) const CRS_WKT: &str = "crs_wkt";
    pub(crate) const CURVILINEAR: &str = "curvilinear";
    pub(crate) const DECADES: &str = "decades";
    pub(crate) const DEPTH_BOTTOM_M: &str = "depth_bottom_m";
    pub(crate) const DEPTH_TOP_M: &str = "depth_top_m";
    pub(crate) const FACTORS: &str = "factors";
    pub(crate) const FORMAT_VERSION: &str = "format_version";
    pub(crate) const GRID_COUNT: &str = "grid_count";
    pub(crate) const HYPOCENTRE_SEGMENT: &str = "hypocentre_segment";
    pub(crate) const HYPOCENTRE_WORLD_KM: &str = "hypocentre_world_km";
    pub(crate) const H_M: &str = "h_m";
    pub(crate) const LEVEL0_NK: &str = "level0_nk";
    pub(crate) const LEVELS: &str = "levels";
    pub(crate) const LON_LAT_ORIGIN: &str = "lon_lat_origin";
    pub(crate) const M0_GENERATOR_NM: &str = "m0_generator_nm";
    pub(crate) const M0_SW4_NM: &str = "m0_sw4_nm";
    pub(crate) const MAX: &str = "max";
    pub(crate) const MIN: &str = "min";
    pub(crate) const ORIGIN_M: &str = "origin_m";
    pub(crate) const P1: &str = "p1";
    pub(crate) const P99: &str = "p99";
    pub(crate) const PROJECTION: &str = "projection";
    pub(crate) const PULSE_DT_S: &str = "pulse_dt_s";
    pub(crate) const SHAPE: &str = "shape";
    pub(crate) const SLIP_MAX_M: &str = "slip_max_m";
    pub(crate) const TIME_AGGREGATE: &str = "time_aggregate";
    pub(crate) const VCLIP: &str = "vclip";
    pub(crate) const VOLUME_FINEST_LEVEL: &str = "volume_finest_level";
    pub(crate) const VREF: &str = "vref";
    pub(crate) const Z_FIRST_M: &str = "z_first_m";

    /// Every name above (the schema test).
    #[cfg(test)]
    pub(crate) const ALL: &[&str] = &[
        AZIMUTH_DEG,
        CODEC,
        CODE_STEP,
        CONTEXT_ATTRIBUTION,
        CONTEXT_SOURCES,
        CRS_WKT,
        CURVILINEAR,
        DECADES,
        DEPTH_BOTTOM_M,
        DEPTH_TOP_M,
        FACTORS,
        FORMAT_VERSION,
        GRID_COUNT,
        HYPOCENTRE_SEGMENT,
        HYPOCENTRE_WORLD_KM,
        H_M,
        LEVEL0_NK,
        LEVELS,
        LON_LAT_ORIGIN,
        M0_GENERATOR_NM,
        M0_SW4_NM,
        MAX,
        MIN,
        ORIGIN_M,
        P1,
        P99,
        PROJECTION,
        PULSE_DT_S,
        SHAPE,
        SLIP_MAX_M,
        TIME_AGGREGATE,
        VCLIP,
        VOLUME_FINEST_LEVEL,
        VREF,
        Z_FIRST_M,
    ];
}

/// The layout values the reader needs.
pub mod layout {
    /// Prefix of the chunk tables (`layout.chunk_table.prefix`).
    pub(crate) const CHUNK_TABLE_PREFIX: &str = "/index";
    /// The `time_aggregate` of an envelope store.
    pub(crate) const TIME_AGGREGATE_MAX: &str = "max";
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    /// A fixture store's objects: path → (is a dataset, attribute names).
    type Objects = BTreeMap<String, (bool, BTreeSet<String>)>;

    fn walk(file: &hdf5::File, path: &str, out: &mut Objects) {
        let names = |loc: &hdf5::Location| loc.attr_names().unwrap().into_iter().collect();
        match file.group(path) {
            Ok(g) => {
                out.insert(path.to_owned(), (false, names(&g)));
                for m in g.member_names().unwrap() {
                    walk(file, &format!("{}/{m}", path.trim_end_matches('/')), out);
                }
            }
            Err(_) => {
                let ds = file.dataset(path).unwrap();
                out.insert(path.to_owned(), (true, names(&ds)));
            }
        }
    }

    fn members<'a>(o: &'a Objects, group: &str) -> impl Iterator<Item = &'a str> {
        let prefix = format!("{group}/");
        o.keys().filter_map(move |k| k.strip_prefix(&prefix).filter(|r| !r.contains('/')))
    }

    /// Every constant here exists in the committed fixture stores: each dataset path (the
    /// templates filled for every grid, level, segment and line kind the store has), group
    /// and attribute name the reader uses, and the enum and layout values match what the
    /// stores record. Lower curvilinear grids (`grids_layer_weight`,
    /// `grids_surface_elevation_m` for n > 0) and envelope stores (`TIME_AGGREGATE_MAX`)
    /// have no fixture and are not checked.
    #[test]
    fn every_constant_is_in_the_fixture_stores() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/stores/");
        let mut union = Objects::new();
        let mut wanted: Vec<String> = Vec::new();
        for name in ["fake_multigrid.svs.h5", "fake_single.svs.h5"] {
            let file = hdf5::File::open(format!("{dir}{name}")).unwrap();
            let mut o = Objects::new();
            walk(&file, "/", &mut o);
            let int =
                |loc: &hdf5::Location, a: &str| loc.attr(a).unwrap().read_scalar::<i64>().unwrap();

            let version = int(&file, attrs::FORMAT_VERSION);
            assert!(FORMAT_VERSIONS.contains(&(version as u32)), "{name}: format {version}");
            assert!(o["/"].1.contains(attrs::TIME_AGGREGATE));

            let mut w: Vec<String> = Vec::new();
            for g in 0..int(&file, attrs::GRID_COUNT) as u32 {
                let grp = file.group(&groups::grid(g)).unwrap();
                let (levels, finest) =
                    (int(&grp, attrs::LEVELS) as u32, int(&grp, attrs::VOLUME_FINEST_LEVEL) as u32);
                w.push(groups::grid(g));
                for l in 0..levels {
                    if g == 0 {
                        w.push(paths::surface(l));
                    }
                    if l >= finest {
                        w.extend([paths::grids_volume(g, l), paths::grids_material_vs_code(g, l)]);
                    }
                }
                w.push(paths::grids_peak(g));
                if finest > 0 && o.contains_key(&paths::grids_volume(g, 0)) {
                    w.push(paths::grids_peak_level0(g));
                }
                if g == 0 && grp.attr(attrs::CURVILINEAR).unwrap().read_scalar::<bool>().unwrap() {
                    w.push(paths::grids_layer_depth_m(g));
                }
            }
            for s in members(&o, groups::RUPTURE_SEGMENTS) {
                w.extend([
                    paths::segment_quad_vertices_km(s),
                    paths::segment_triangles(s),
                    paths::segment_cell_ij(s),
                    paths::segment_slip_m(s),
                    paths::segment_final_slip_m(s),
                    paths::segment_onset_s(s),
                    paths::isochrone_level_s(s),
                    paths::isochrone_polylines(s),
                    paths::isochrone_offsets(s),
                ]);
            }
            for k in members(&o, groups::CONTEXT_LINES) {
                assert!(crate::LineKind::ALL.iter().any(|lk| lk.name() == k), "line kind {k}");
                w.extend([
                    paths::line_vertices_km(k),
                    paths::line_offsets(k),
                    paths::line_closed(k),
                    paths::line_source(k),
                    paths::line_name_offsets(k),
                    paths::line_name_utf8(k),
                ]);
            }
            w.extend(LutName::ALL.iter().map(|&n| paths::lut(n)));
            let luts: BTreeSet<&str> = members(&o, "/display/lut").collect();
            assert_eq!(luts, LutName::ALL.iter().map(|n| n.as_str()).collect());
            let vmax: BTreeSet<String> =
                o[groups::DISPLAY].1.iter().filter(|a| a.ends_with("_vmax")).cloned().collect();
            let ours =
                DisplayKind::ALL.iter().flat_map(|&k| [keys::display(k), keys::surface_display(k)]);
            assert_eq!(vmax, ours.collect());

            // Every coded dataset's codec parses and its chunk table is where the reader looks.
            for (path, (is_ds, a)) in &o {
                if *is_ds
                    && a.contains(attrs::CODEC)
                    && !path.starts_with(layout::CHUNK_TABLE_PREFIX)
                {
                    let codec = file.dataset(path).unwrap().attr(attrs::CODEC).unwrap();
                    let codec = codec.read_scalar::<hdf5::types::VarLenUnicode>().unwrap();
                    if a.contains(attrs::CODE_STEP) {
                        crate::codec::Codec::parse(codec.as_str()).unwrap();
                        w.push(format!("{}{path}", layout::CHUNK_TABLE_PREFIX));
                    }
                }
            }
            for p in &w {
                assert!(o.contains_key(p), "{name}: {p} is missing");
            }
            wanted.extend(w);
            union.extend(o);
        }

        let fixed = [
            paths::TIME_FRAME_S,
            paths::SURFACE_PEAK,
            paths::MATERIAL_VS_SURFACE_CODE,
            paths::GRID_SURFACE_ELEVATION_M,
            paths::GRID_LAYER_DEPTH_M,
            paths::GRID_LAYER_WEIGHT,
            paths::RUPTURE_SLIP_TIME_S,
            paths::MOMENT_RATE_TIME_S,
            paths::MOMENT_RATE,
            paths::PLACE_XY_KM,
            paths::PLACE_ELEVATION_M,
            paths::PLACE_KIND,
            paths::PLACE_RANK,
            paths::PLACE_SOURCE,
            paths::PLACE_NAME_OFFSETS,
            paths::PLACE_NAME_UTF8,
            groups::DISPLAY,
            groups::RUPTURE,
            groups::RUPTURE_SEGMENTS,
            groups::CONTEXT,
            groups::CONTEXT_LINES,
            layout::CHUNK_TABLE_PREFIX,
        ];
        for p in fixed {
            assert!(union.contains_key(p), "{p} is in no fixture");
        }
        // Each template was filled at least once.
        for t in [
            "/vol",
            "/material/vol",
            "/peak/mag_level0",
            "/grid/layer_depth_m",
            "/surface1",
            "/segments/",
            "/isochrones/",
            "/lines/",
        ] {
            assert!(wanted.iter().any(|p| p.contains(t)), "no fixture fills {t}");
        }
        let names: BTreeSet<&String> = union.values().flat_map(|(_, a)| a).collect();
        for a in attrs::ALL {
            assert!(names.contains(&(*a).to_owned()), "attribute {a} is in no fixture");
        }
    }
}
