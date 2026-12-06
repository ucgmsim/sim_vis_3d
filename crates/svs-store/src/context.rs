//! Geographic context (towns, seismic stations, coast, lakes, rivers, roads and
//! named basin outlines) in world km, as the converter writes it under the store's
//! `/context` group (`sim_vis_3d.store.format`, `CONTEXT*`). Read once at open; drawn
//! draped on the relief and labelled in the overlay pass. Display only.

use crate::StoreError;
use serde::{Deserialize, Serialize};

/// Kind of a place (`/context/places/kind`: 0 town, 1 station).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaceKind {
    /// A town or locality.
    Town,
    /// A seismic station.
    Station,
}

impl PlaceKind {
    /// From the stored code.
    pub(crate) fn from_code(c: u8) -> Option<PlaceKind> {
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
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
    pub(crate) fn index(self) -> usize {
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

/// Checks that `offsets` (n + 1 entries, starting at 0, non-decreasing) partitions `len`
/// items into `n` pieces.
pub(crate) fn check_offsets(
    what: &str,
    offsets: &[u32],
    n: usize,
    len: usize,
) -> crate::Result<()> {
    let bad = |reason: String| Err(StoreError::other(format!("{what}: bad offsets: {reason}")));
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
pub(crate) fn split_names(
    what: &str,
    offsets: &[u32],
    utf8: &[u8],
    n: usize,
) -> crate::Result<Vec<String>> {
    check_offsets(what, offsets, n, utf8.len())?;
    offsets
        .windows(2)
        .enumerate()
        .map(|(k, w)| {
            std::str::from_utf8(&utf8[w[0] as usize..w[1] as usize])
                .map(str::to_owned)
                .map_err(|_| StoreError::other(format!("{what}: name {k} is not valid UTF-8")))
        })
        .collect()
}

/// Builds the places from their datasets (all of length n; names already split).
pub(crate) fn places_from(
    xy_km: &[[f32; 2]],
    elevation_m: &[f32],
    kind: &[u8],
    rank: &[u32],
    source: &[u8],
    names: Vec<String>,
) -> crate::Result<Vec<Place>> {
    let n = xy_km.len();
    for (what, len) in [
        ("elevation_m", elevation_m.len()),
        ("kind", kind.len()),
        ("rank", rank.len()),
        ("source", source.len()),
        ("names", names.len()),
    ] {
        if len != n {
            return Err(StoreError::other(format!(
                "/context/places/{what}: {len} entries for {n} places"
            )));
        }
    }
    names
        .into_iter()
        .enumerate()
        .map(|(k, name)| {
            let kind = PlaceKind::from_code(kind[k]).ok_or_else(|| {
                StoreError::other(format!(
                    "/context/places/kind: unknown kind code {} at {k}",
                    kind[k]
                ))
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
pub(crate) fn lines_from(
    what: &str,
    vertices_km: &[[f32; 2]],
    offsets: &[u32],
    closed: &[u8],
    source: &[u8],
    names: Vec<String>,
) -> crate::Result<Vec<ContextLine>> {
    let nf = offsets.len().saturating_sub(1);
    check_offsets(&format!("{what}/offsets"), offsets, nf, vertices_km.len())?;
    for (field, len) in [("closed", closed.len()), ("source", source.len())] {
        if len != nf {
            return Err(StoreError::other(format!("{what}/{field}: {len} entries for {nf} lines")));
        }
    }
    if !names.is_empty() && names.len() != nf {
        return Err(StoreError::other(format!(
            "{what}/name_offsets: {} names for {nf} lines",
            names.len()
        )));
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

impl Context {
    /// Polylines of `kind`.
    pub fn lines_of(&self, kind: LineKind) -> &[ContextLine] {
        &self.lines[kind.index()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_offsets_are_checked() {
        let n = split_names("x", &[0, 2, 5], b"abWan", 2).unwrap();
        assert_eq!(n, ["ab", "Wan"]);
        assert!(split_names("x", &[0, 2], b"abc", 1).is_err());
        assert!(split_names("x", &[0, 3, 2], b"abc", 2).is_err());
        assert!(split_names("x", &[1, 3], b"abc", 1).is_err());
        assert!(matches!(
            split_names("x", &[0, 1, 2], &[b'a', 0xff], 2),
            Err(StoreError::Other(m)) if m.contains("name 1")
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
