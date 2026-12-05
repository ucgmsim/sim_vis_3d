//! What a view needs from the store (DESIGN.md §27.3–§27.8): the visible planes (block
//! faces and free slices, culled), each at its level, and the store requests that follow.
//! Pure: no store, clock or GPU.

use crate::faces::{self, Face};
use crate::lod;
use glam::DVec3;
use svs_core::{Axis, DisplayKind, SceneInfo};
use svs_render::{geom, upload::plane_index_at_level};
use svs_session::{Orientation, SliceLayer, ViewState};
use svs_store::{Crop, StaticField};

/// Where a texture comes from in the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    /// The whole volume of a level (`read_frame`).
    Volume,
    /// An axis plane at a level index (`read_plane`).
    Plane {
        /// Normal axis.
        axis: Axis,
        /// Index at the key's level.
        index: u32,
        /// WP-L2: the chunk-aligned lateral part read (`None`: the whole plane).
        crop: Option<Crop>,
    },
    /// The free surface (`read_surface`).
    Surface {
        /// WP-L2: the chunk-aligned part read (`None`: the whole surface).
        crop: Option<Crop>,
    },
    /// A static field (`read_static`; frame is 0).
    Static(StaticField),
}

/// A store request: (plane, level, frame) (§27.5), of one grid (WP-MG2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DataKey {
    /// WP-MG2: the grid (0 for the top grid and single-grid stores).
    pub grid: u8,
    /// What.
    pub source: Source,
    /// Pyramid level.
    pub level: u8,
    /// Frame (0 for statics).
    pub frame: u32,
}

/// Where a planned plane is in the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlaneKind {
    /// A block face.
    Face(Face),
    /// A free slice (its id).
    Slice(u32),
}

/// A visible plane (or, WP-MG2, one piece of it: the part of a face or slice inside one
/// part of the scene, `svs_core::stack`) at its selected level.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedPlane {
    /// Face or slice.
    pub kind: PlaneKind,
    /// The id it is drawn under (faces: [`faces::FACE_ID_BASE`] + n).
    pub render_id: u32,
    /// Orientation (faces: the axis slice at the face's index).
    pub orientation: Orientation,
    /// Layer drawn.
    pub layer: SliceLayer,
    /// Draw clip (faces: the block box).
    pub clip: Option<[[f64; 3]; 2]>,
    /// Whether this is the top face drawn from the surface dataset.
    pub surface: bool,
    /// Selected level (§27.4).
    pub level: u8,
    /// The texture it needs; `None` = sampled from the coarsest volume, which is resident
    /// anyway (oblique slices, and axis planes whose level is the coarsest).
    pub source: Option<Source>,
    /// WP-MG2: the grid the piece samples.
    pub grid: u8,
    /// WP-MG2: the piece's scene-k range (`None`: the whole plane, a single-part scene).
    pub k_range: Option<[f64; 2]>,
    /// WP-L2: the world (x, y) box (km, flat) of the piece's part inside the view frustum
    /// (`None`: unknown, read whole), from which [`crate::crop`] derives its crop.
    pub view_xy: Option<[[f64; 2]; 2]>,
}

impl PlannedPlane {
    /// `face:{name}` or `slice:{id}`.
    pub fn label(&self) -> String {
        match self.kind {
            PlaneKind::Face(f) => format!("face:{}", f.name()),
            PlaneKind::Slice(id) => format!("slice:{id}"),
        }
    }
}

/// What a view needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Visible planes (pieces), faces first.
    pub planes: Vec<PlannedPlane>,
    /// The coarsest level of grid 0 (whole volume always resident, §27.3).
    pub coarse: u8,
    /// Static fields a layer needs (at the coarsest level).
    pub statics: Vec<StaticField>,
    /// WP-MG2: the grids below the top that a piece samples, with their coarsest level
    /// (their whole coarsest volume is resident while they are shown).
    pub lower: Vec<(u8, u8)>,
}

impl Plan {
    /// The requests of one frame, most urgent first: the coarsest volume of grid 0, the
    /// coarsest volumes of the shown lower grids, then the planes, then statics
    /// (deduplicated).
    pub fn keys(&self, frame: u32) -> Vec<DataKey> {
        let mut out = vec![DataKey { grid: 0, source: Source::Volume, level: self.coarse, frame }];
        for &(grid, level) in &self.lower {
            out.push(DataKey { grid, source: Source::Volume, level, frame });
        }
        for p in &self.planes {
            if let Some(source) = p.source {
                let k = DataKey { grid: p.grid, source, level: p.level, frame };
                if !out.contains(&k) {
                    out.push(k);
                }
            }
        }
        for &s in &self.statics {
            out.push(DataKey { grid: 0, source: Source::Static(s), level: self.coarse, frame: 0 });
            if s == StaticField::SurfaceVs {
                continue;
            }
            for &(grid, level) in &self.lower {
                out.push(DataKey { grid, source: Source::Static(s), level, frame: 0 });
            }
        }
        out
    }

    /// Each plane one level coarser (§27.4 decode budget), within what its part allows.
    pub fn coarsened(&self, scene: &SceneInfo) -> Plan {
        let mut p = self.clone();
        let grids = scene.grid_list();
        let parts = scene.parts();
        for pl in &mut p.planes {
            let g = &grids[usize::from(pl.grid)];
            let coarse = g.levels.len().saturating_sub(1) as u8;
            let mut level = lod::coarser(pl.level, g.levels.len());
            // A piece never goes to a level its part lacks (a slab's level 0 → level N).
            if !pl.surface
                && let Some(part) = part_of_piece(&parts, pl)
            {
                level = part.level_for(g, level);
            }
            pl.level = level;
            if !pl.surface && pl.source.is_some() {
                pl.source = source_for(scene, pl, coarse);
            }
        }
        p
    }
}

/// The part a piece lies in (by its grid and the middle of its k range).
fn part_of_piece(parts: &[svs_core::Part], pl: &PlannedPlane) -> Option<svs_core::Part> {
    let mid = pl.k_range.map(|[a, b]| {
        let (a, b) = (a.max(-1e9), b.min(1e9));
        0.5 * (a + b)
    });
    parts
        .iter()
        .find(|p| {
            p.grid == pl.grid
                && mid.is_none_or(|m| m >= p.k_range[0] - 1e-9 && m <= p.k_range[1] + 1e-9)
        })
        .copied()
}

/// Values a request returns (from the level shapes of its grid).
pub fn values_of(scene: &SceneInfo, key: &DataKey) -> u64 {
    let grids = scene.grid_list();
    let Some(g) = grids.get(usize::from(key.grid)) else { return 0 };
    let Some(l) = g.levels.get(usize::from(key.level)) else { return 0 };
    let [ni, nj, nk] = l.shape.map(|n| n as u64);
    // WP-L2: a crop's lateral extents.
    let lateral = |crop: &Option<Crop>, n: u64, a: usize| {
        crop.map_or(n, |c| u64::from(c[a][1].saturating_sub(c[a][0])).min(n))
    };
    match key.source {
        Source::Volume | Source::Static(_) => ni * nj * nk,
        Source::Plane { axis, crop, .. } => match axis {
            Axis::X => lateral(&crop, nj, 1) * nk,
            Axis::Y => lateral(&crop, ni, 0) * nk,
            Axis::Z => lateral(&crop, ni, 0) * lateral(&crop, nj, 1),
        },
        Source::Surface { crop } => lateral(&crop, ni, 0) * lateral(&crop, nj, 1),
    }
}

/// The plane request of a piece: its axis plane in its grid at its level (WP-MG2: the
/// grid's plane nearest the scene plane, in the flat scene space); `None` at the grid's
/// coarsest level (sampled from the resident volume) and for oblique slices.
fn source_for(scene: &SceneInfo, p: &PlannedPlane, coarse: u8) -> Option<Source> {
    if p.surface {
        return Some(Source::Surface { crop: None });
    }
    let (axis, index0) = geom::axis_of(&p.orientation)?;
    if p.level >= coarse {
        return None;
    }
    let grids = scene.grid_list();
    let g = &grids[usize::from(p.grid)];
    let lg = g.flat_level(&scene.grid, p.level);
    let index = plane_index_at_level(&scene.grid, &lg, axis, index0) as u32;
    Some(Source::Plane { axis, index, crop: None })
}

fn axis_orientation(axis: Axis, index: u32) -> Orientation {
    match axis {
        Axis::X => Orientation::EastWest { i: index },
        Axis::Y => Orientation::NorthSouth { j: index },
        Axis::Z => Orientation::Depth { k: index },
    }
}

/// A plane split into the scene's parts (WP-MG2): one piece per part its scene-k extent
/// `[k_lo, k_hi]` crosses, each with its level chosen on the piece's own corners and
/// clamped to what the part stores; adjacent pieces of one grid at the same level merge. A
/// single-part scene gives one piece with `k_range: None` and exactly the old choice.
#[allow(clippy::too_many_arguments)]
fn pieces(
    scene: &SceneInfo,
    camera: &svs_core::Camera,
    viewport: [u32; 2],
    corners: &[DVec3],
    axis: Option<Axis>,
    k_lo: f64,
    k_hi: f64,
    template: &PlannedPlane,
    min_level: u8,
) -> Vec<PlannedPlane> {
    let grids = scene.grid_list();
    let parts = scene.parts();
    let topo = scene.topography.as_deref();
    let g0 = &grids[0];
    if parts.len() == 1 {
        let Some(level) =
            lod::select_level_shown(camera, viewport, corners, axis, &g0.levels, topo)
        else {
            return Vec::new();
        };
        let mut p = template.clone();
        p.level = level.max(min_level);
        p.view_xy = crate::crop::visible_xy(camera, viewport, corners, topo);
        return vec![p];
    }
    let z = |k: f64| -(scene.grid.origin_m[2] + k * scene.grid.h_m[2]) / 1000.0;
    let mut out: Vec<PlannedPlane> = Vec::new();
    for part in &parts {
        let (a, b) = (part.k_range[0].max(k_lo), part.k_range[1].min(k_hi));
        // A horizontal plane (k_lo == k_hi) lies in exactly one part: [top, bottom).
        let inside = if k_lo == k_hi {
            k_lo > part.k_range[0] - 1e-9 && k_lo <= part.k_range[1] + 1e-9
        } else {
            a < b
        };
        if !inside {
            continue;
        }
        if k_lo == k_hi && !out.is_empty() {
            break;
        }
        let g = &grids[usize::from(part.grid)];
        let (zt, zb) = (z(a), z(b));
        let piece_corners: Vec<DVec3> = corners
            .iter()
            .map(|c| DVec3::new(c.x, c.y, c.z.clamp(zb.min(zt), zb.max(zt))))
            .collect();
        let Some(level) =
            lod::select_level_shown(camera, viewport, &piece_corners, axis, &g.levels, topo)
        else {
            continue;
        };
        // The top face's surface dataset has every level; volume pieces only what their
        // part stores.
        let level = if template.surface {
            level
        } else {
            part.level_for(g, level.max(if part.grid == 0 { min_level } else { 0 }))
        };
        let coarse = g.levels.len().saturating_sub(1) as u8;
        let mut p = template.clone();
        p.grid = part.grid;
        p.level = level;
        p.k_range = Some([a, b]);
        p.view_xy = crate::crop::visible_xy(camera, viewport, &piece_corners, topo);
        p.source = if template.source.is_some() || matches!(template.kind, PlaneKind::Slice(_)) {
            source_for(scene, &p, coarse)
        } else {
            None
        };
        if matches!(template.layer, SliceLayer::Relief) {
            p.source = None;
        }
        if let Some(last) = out.last_mut()
            && last.grid == p.grid
            && last.level == p.level
            && last.source == p.source
            && last.render_id == p.render_id
        {
            last.k_range = Some([last.k_range.unwrap()[0], b]);
            last.view_xy = crate::crop::union_xy(last.view_xy, p.view_xy);
            continue;
        }
        out.push(p);
    }
    out
}

/// The plan of a view at a viewport (physical px): visible faces of the cut block (§27.8)
/// and visible free slices, culled to the frustum (§27.6) and not hidden inside the block,
/// each at the §27.4 level. Hidden slices (`visible: false`) are skipped. WP-MG2: every
/// plane is split into one piece per part of the scene it crosses.
pub fn plan(scene: &SceneInfo, state: &ViewState, viewport: [u32; 2]) -> Plan {
    let grid = &scene.grid;
    let levels = &scene.levels;
    let coarse = levels.len().saturating_sub(1) as u8;
    // §31: volume planes never go finer than the finest stored volume level; only the
    // top face's surface dataset starts at level 0. WP-MG2: a slab part allows level 0.
    let finest = scene.volume_finest_level.min(coarse);
    let multi_part = scene.parts().len() > 1;
    let camera = &state.camera;
    let mut planes = Vec::new();
    let cuts = state.block.clamped(grid.shape);
    let (k_lo, k_hi) = (f64::from(cuts[2][0]), f64::from(cuts[2][1]));

    for f in faces::visible_faces(grid, &state.block, camera) {
        let axis = f.face.axis();
        let layer = state.display.face_layer;
        // R6: a face showing Vs (or the wave over Vs) samples the volume at k = 0, since the
        // surface dataset has no Vs.
        let surface =
            f.face == Face::Top && cuts[2][0] == 0 && state.layers.surface && layer.is_wave();
        let template = PlannedPlane {
            kind: PlaneKind::Face(f.face),
            render_id: f.face.render_id(),
            orientation: axis_orientation(axis, f.index0),
            layer,
            clip: Some(f.clip),
            surface,
            level: 0,
            source: (!matches!(layer, SliceLayer::Relief)).then_some(Source::Volume),
            grid: 0,
            k_range: None,
            view_xy: None,
        };
        let (a, b) =
            if axis == Axis::Z { (f64::from(f.index0), f64::from(f.index0)) } else { (k_lo, k_hi) };
        let min_level = if surface || multi_part { 0 } else { finest };
        for mut p in
            pieces(scene, camera, viewport, &f.corners, Some(axis), a, b, &template, min_level)
        {
            if !multi_part {
                p.level = if surface { p.level } else { p.level.max(finest) };
            }
            if surface {
                // The top face's surface dataset (grid 0) starts at level 0.
                p.grid = 0;
                p.source = Some(Source::Surface { crop: None });
            } else if multi_part {
                // p.source was computed per piece.
            } else if !matches!(layer, SliceLayer::Relief) {
                p.source = source_for(scene, &p, coarse);
            } else {
                p.source = None;
            }
            planes.push(p);
        }
    }

    for s in state.slices.iter().filter(|s| s.visible) {
        if faces::slice_hidden_by_block(grid, &state.block, camera, &s.orientation) {
            continue;
        }
        let (corners, axis): (Vec<DVec3>, Option<Axis>) = match geom::axis_of(&s.orientation) {
            Some((axis, index)) => {
                (geom::axis_quad(grid, axis, index).corners().to_vec(), Some(axis))
            }
            None => {
                let Some(plane) = geom::oblique_of(&s.orientation) else { continue };
                let Some((poly, _)) = geom::oblique_polygon(grid, &plane) else { continue };
                (poly, None)
            }
        };
        let template = PlannedPlane {
            kind: PlaneKind::Slice(s.id),
            render_id: s.id,
            orientation: s.orientation,
            layer: s.layer,
            clip: None,
            surface: false,
            level: 0,
            source: None,
            grid: 0,
            k_range: None,
            view_xy: None,
        };
        let nk = grid.shape[2].saturating_sub(1) as f64;
        let (a, b) = match geom::axis_of(&s.orientation) {
            Some((Axis::Z, k)) => (k as f64, k as f64),
            _ => (0.0, nk),
        };
        for mut p in pieces(scene, camera, viewport, &corners, axis, a, b, &template, 0) {
            let g = &scene.grid_list()[usize::from(p.grid)];
            let gc = g.levels.len().saturating_sub(1) as u8;
            if axis.is_none() {
                // Oblique slices sample each grid's coarsest volume (§15.2).
                p.level = gc;
                p.source = None;
            } else if !multi_part {
                p.level = p.level.max(finest);
                p.source = source_for(scene, &p, coarse);
            }
            planes.push(p);
        }
    }

    let mut lower: Vec<(u8, u8)> = Vec::new();
    for p in &planes {
        if p.grid > 0 && !lower.iter().any(|l| l.0 == p.grid) {
            let g = &scene.grid_list()[usize::from(p.grid)];
            lower.push((p.grid, g.levels.len().saturating_sub(1) as u8));
        }
    }
    lower.sort();

    let mut statics = Vec::new();
    let vs_layer =
        |p: &&PlannedPlane| matches!(p.layer, SliceLayer::Vs | SliceLayer::WaveOverVs { .. });
    if planes.iter().any(|p| vs_layer(&p)) {
        statics.push(StaticField::Vs);
    }
    // WP-L1: a top face showing Vs (the uncut top of grid 0) draws the stored
    // full-resolution surface Vs.
    let top = |p: &&PlannedPlane| {
        p.grid == 0
            && (p.surface
                || matches!(p.kind, PlaneKind::Face(Face::Top))
                    && p.orientation == Orientation::Depth { k: 0 })
    };
    if planes.iter().filter(vs_layer).any(|p| top(&p)) {
        statics.push(StaticField::SurfaceVs);
    }
    if state.display.kind == DisplayKind::PeakMag {
        statics.push(StaticField::PeakMag);
    }
    Plan { planes, coarse, statics, lower }
}
