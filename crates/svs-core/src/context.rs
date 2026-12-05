//! WP-CTX2: geographic context (towns, seismic stations, coast, lakes, rivers, roads and
//! named basin outlines) in world km, as the converter writes it under the store's
//! `/context` group (`sim_vis_3d.store.format`, `CONTEXT*`). Read once at open; drawn
//! draped on the relief and labelled in the overlay pass. Display only.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Kind of a place (`/context/places/kind`: 0 town, 1 station).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum PlaceKind {
    /// A town or locality.
    Town,
    /// A seismic station.
    Station,
}

impl PlaceKind {
    /// From the stored code.
    pub fn from_code(c: u8) -> Option<PlaceKind> {
        match c {
            0 => Some(PlaceKind::Town),
            1 => Some(PlaceKind::Station),
            _ => None,
        }
    }

    /// Lower-case name ("town", "station").
    pub fn name(self) -> &'static str {
        match self {
            PlaceKind::Town => "town",
            PlaceKind::Station => "station",
        }
    }
}

/// Kind of a context polyline (`/context/lines/{kind}`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum LineKind {
    /// Coastline.
    Coast,
    /// Lake outline.
    Lake,
    /// River.
    River,
    /// Road.
    Road,
    /// Sedimentary basin outline (named).
    Basin,
}

impl LineKind {
    /// Every kind, in storage order.
    pub const ALL: [LineKind; 5] =
        [LineKind::Coast, LineKind::Lake, LineKind::River, LineKind::Road, LineKind::Basin];

    /// The group name under `/context/lines`.
    pub fn name(self) -> &'static str {
        match self {
            LineKind::Coast => "coast",
            LineKind::Lake => "lake",
            LineKind::River => "river",
            LineKind::Road => "road",
            LineKind::Basin => "basin",
        }
    }

    /// Index into [`Context::lines`].
    pub fn index(self) -> usize {
        self as usize
    }
}

/// One labelled place.
#[derive(Debug, Clone, PartialEq)]
pub struct Place {
    /// World (X, Y) km.
    pub xy_km: [f64; 2],
    /// Ground elevation (m, up) from the source data.
    pub elevation_m: f64,
    /// Town or station.
    pub kind: PlaceKind,
    /// 0 = most prominent within its kind.
    pub rank: u32,
    /// Index into the sources list.
    pub source: u8,
    /// Name (UTF-8).
    pub name: String,
}

/// One polyline (or ring) of a line kind.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextLine {
    /// World (X, Y) km.
    pub vertices_km: Vec<[f64; 2]>,
    /// Whether the last vertex joins the first.
    pub closed: bool,
    /// Index into the sources list.
    pub source: u8,
    /// Name ("" when the kind has none).
    pub name: String,
}

/// The whole `/context` group.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Context {
    /// Towns and stations.
    pub places: Vec<Place>,
    /// Polylines per [`LineKind`] (indexed by [`LineKind::index`]).
    pub lines: [Vec<ContextLine>; 5],
    /// The `sources` attribute (JSON text, as stored).
    pub sources_json: String,
    /// The `attribution` attribute: one line to show whenever context is visible.
    pub attribution: String,
}

/// A malformed `/context` group.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ContextError {
    /// An offsets array that does not partition its data.
    #[error("{what}: bad offsets: {reason}")]
    Offsets {
        /// Dataset.
        what: String,
        /// What is wrong.
        reason: String,
    },
    /// A name that is not valid UTF-8.
    #[error("{what}: name {index} is not valid UTF-8")]
    Utf8 {
        /// Dataset.
        what: String,
        /// Entry.
        index: usize,
    },
    /// Datasets of one group whose lengths disagree, or a bad code.
    #[error("{what}: {reason}")]
    Shape {
        /// Dataset.
        what: String,
        /// What is wrong.
        reason: String,
    },
}

/// Checks that `offsets` (n + 1 entries, starting at 0, non-decreasing) partitions `len`
/// items into `n` pieces.
pub fn check_offsets(
    what: &str,
    offsets: &[u32],
    n: usize,
    len: usize,
) -> Result<(), ContextError> {
    let bad = |reason: String| Err(ContextError::Offsets { what: what.to_owned(), reason });
    if offsets.len() != n + 1 {
        return bad(format!("{} entries for {n} items (expected {})", offsets.len(), n + 1));
    }
    if offsets[0] != 0 {
        return bad(format!("first offset {} is not 0", offsets[0]));
    }
    if let Some(k) = offsets.windows(2).position(|w| w[1] < w[0]) {
        return bad(format!("offsets decrease at entry {}", k + 1));
    }
    let last = offsets[n] as usize;
    if last != len {
        return bad(format!("last offset {last} but {len} items"));
    }
    Ok(())
}

/// Splits concatenated UTF-8 names (`name_offsets` (n + 1), `name_utf8`).
pub fn split_names(
    what: &str,
    offsets: &[u32],
    utf8: &[u8],
    n: usize,
) -> Result<Vec<String>, ContextError> {
    check_offsets(what, offsets, n, utf8.len())?;
    offsets
        .windows(2)
        .enumerate()
        .map(|(k, w)| {
            std::str::from_utf8(&utf8[w[0] as usize..w[1] as usize])
                .map(str::to_owned)
                .map_err(|_| ContextError::Utf8 { what: what.to_owned(), index: k })
        })
        .collect()
}

/// Builds the places from their datasets (all of length n; names already split).
pub fn places_from(
    xy_km: &[[f32; 2]],
    elevation_m: &[f32],
    kind: &[u8],
    rank: &[u32],
    source: &[u8],
    names: Vec<String>,
) -> Result<Vec<Place>, ContextError> {
    let n = xy_km.len();
    for (what, len) in [
        ("elevation_m", elevation_m.len()),
        ("kind", kind.len()),
        ("rank", rank.len()),
        ("source", source.len()),
        ("names", names.len()),
    ] {
        if len != n {
            return Err(ContextError::Shape {
                what: format!("/context/places/{what}"),
                reason: format!("{len} entries for {n} places"),
            });
        }
    }
    names
        .into_iter()
        .enumerate()
        .map(|(k, name)| {
            let kind = PlaceKind::from_code(kind[k]).ok_or_else(|| ContextError::Shape {
                what: "/context/places/kind".into(),
                reason: format!("unknown kind code {} at {k}", kind[k]),
            })?;
            Ok(Place {
                xy_km: xy_km[k].map(f64::from),
                elevation_m: f64::from(elevation_m[k]),
                kind,
                rank: rank[k],
                source: source[k],
                name,
            })
        })
        .collect()
}

/// Builds the polylines of one kind from its datasets. `names` may be empty (no names).
pub fn lines_from(
    what: &str,
    vertices_km: &[[f32; 2]],
    offsets: &[u32],
    closed: &[u8],
    source: &[u8],
    names: Vec<String>,
) -> Result<Vec<ContextLine>, ContextError> {
    let nf = offsets.len().saturating_sub(1);
    check_offsets(&format!("{what}/offsets"), offsets, nf, vertices_km.len())?;
    for (field, len) in [("closed", closed.len()), ("source", source.len())] {
        if len != nf {
            return Err(ContextError::Shape {
                what: format!("{what}/{field}"),
                reason: format!("{len} entries for {nf} lines"),
            });
        }
    }
    if !names.is_empty() && names.len() != nf {
        return Err(ContextError::Shape {
            what: format!("{what}/name_offsets"),
            reason: format!("{} names for {nf} lines", names.len()),
        });
    }
    let mut names = names.into_iter();
    Ok(offsets
        .windows(2)
        .enumerate()
        .map(|(k, w)| ContextLine {
            vertices_km: vertices_km[w[0] as usize..w[1] as usize]
                .iter()
                .map(|v| v.map(f64::from))
                .collect(),
            closed: closed[k] != 0,
            source: source[k],
            name: names.next().unwrap_or_default(),
        })
        .collect())
}

/// What `/info` reports about the context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContextSummary {
    /// Number of towns.
    pub towns: u32,
    /// Number of stations.
    pub stations: u32,
    /// Polylines per line kind present (`"lake": 22`, ...).
    pub lines: BTreeMap<String, u32>,
    /// Distinct basin names.
    pub basin_names: Vec<String>,
    /// The attribution line (shown whenever a context layer is visible).
    pub attribution: String,
}

impl Context {
    /// Polylines of `kind`.
    pub fn lines_of(&self, kind: LineKind) -> &[ContextLine] {
        &self.lines[kind.index()]
    }

    /// Counts and attribution for `/info`.
    pub fn summary(&self) -> ContextSummary {
        let count = |k: PlaceKind| self.places.iter().filter(|p| p.kind == k).count() as u32;
        let mut basin_names: Vec<String> = Vec::new();
        for l in self.lines_of(LineKind::Basin) {
            if !l.name.is_empty() && !basin_names.contains(&l.name) {
                basin_names.push(l.name.clone());
            }
        }
        ContextSummary {
            towns: count(PlaceKind::Town),
            stations: count(PlaceKind::Station),
            lines: LineKind::ALL
                .iter()
                .filter(|k| !self.lines_of(**k).is_empty())
                .map(|k| (k.name().to_owned(), self.lines_of(*k).len() as u32))
                .collect(),
            basin_names,
            attribution: self.attribution.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_offsets_are_checked() {
        let n = split_names("x", &[0, 2, 5], b"abWan", 2).unwrap();
        assert_eq!(n, ["ab", "Wan"]);
        assert!(matches!(split_names("x", &[0, 2], b"abc", 1), Err(ContextError::Offsets { .. })));
        assert!(matches!(
            split_names("x", &[0, 3, 2], b"abc", 2),
            Err(ContextError::Offsets { .. })
        ));
        assert!(matches!(split_names("x", &[1, 3], b"abc", 1), Err(ContextError::Offsets { .. })));
        assert!(matches!(
            split_names("x", &[0, 1, 2], &[b'a', 0xff], 2),
            Err(ContextError::Utf8 { index: 1, .. })
        ));
        let l = lines_from("l", &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], &[0, 3], &[1], &[2], vec![])
            .unwrap();
        assert_eq!(l.len(), 1);
        assert!(l[0].closed && l[0].name.is_empty() && l[0].vertices_km.len() == 3);
        assert!(lines_from("l", &[[0.0, 0.0]], &[0, 2], &[0], &[0], vec![]).is_err());
        assert!(
            lines_from("l", &[[0.0, 0.0], [1.0, 1.0]], &[0, 2], &[0, 0], &[0], vec![]).is_err()
        );
    }
}
