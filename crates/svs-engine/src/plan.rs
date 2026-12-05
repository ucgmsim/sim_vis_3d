//! What a view needs from the store (DESIGN.md §27.3–§27.8): the visible planes (block
//! faces and free slices, culled), each at its level, and the store requests that follow.
//! Pure: no store, clock or GPU.

use crate::faces::{self, Face};
use crate::lod;
use glam::DVec3;
use svs_core::{Axis, DisplayKind, SceneInfo};
use svs_render::{geom, upload::plane_index_at_level};
use svs_session::{Orientation, SliceLayer, ViewState};
use svs_store::StaticField;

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
    },
    /// The free surface (`read_surface`).
    Surface,
    /// A static field (`read_static`; frame is 0).
    Static(StaticField),
}

/// A store request: (plane, level, frame) (§27.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DataKey {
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

/// A visible plane at its selected level.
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
    /// Visible planes, faces first.
    pub planes: Vec<PlannedPlane>,
    /// The coarsest level (whole volume always resident, §27.3).
    pub coarse: u8,
    /// Static fields a layer needs (at the coarsest level).
    pub statics: Vec<StaticField>,
}

impl Plan {
    /// The requests of one frame, most urgent first: the coarsest volume, then the planes,
    /// then statics (deduplicated).
    pub fn keys(&self, frame: u32) -> Vec<DataKey> {
        let mut out = vec![DataKey { source: Source::Volume, level: self.coarse, frame }];
        for p in &self.planes {
            if let Some(source) = p.source {
                let k = DataKey { source, level: p.level, frame };
                if !out.contains(&k) {
                    out.push(k);
                }
            }
        }
        for &s in &self.statics {
            out.push(DataKey { source: Source::Static(s), level: self.coarse, frame: 0 });
        }
        out
    }

    /// Each plane one level coarser (§27.4 decode budget).
    pub fn coarsened(&self, scene: &SceneInfo) -> Plan {
        let mut p = self.clone();
        for pl in &mut p.planes {
            pl.level = lod::coarser(pl.level, scene.levels.len());
            pl.source = source_for(scene, pl, self.coarse);
        }
        p
    }
}

/// Values a request returns (from the level shapes).
pub fn values_of(scene: &SceneInfo, key: &DataKey) -> u64 {
    let Some(l) = scene.levels.get(usize::from(key.level)) else { return 0 };
    let [ni, nj, nk] = l.shape.map(|n| n as u64);
    match key.source {
        Source::Volume | Source::Static(_) => ni * nj * nk,
        Source::Plane { axis, .. } => match axis {
            Axis::X => nj * nk,
            Axis::Y => ni * nk,
            Axis::Z => ni * nj,
        },
        Source::Surface => ni * nj,
    }
}

fn source_for(scene: &SceneInfo, p: &PlannedPlane, coarse: u8) -> Option<Source> {
    if p.surface {
        return Some(Source::Surface);
    }
    let (axis, index0) = geom::axis_of(&p.orientation)?;
    if p.level >= coarse {
        return None;
    }
    let lg = scene.grid.level_grid(scene.levels[usize::from(p.level)].factors);
    let index = plane_index_at_level(&scene.grid, &lg, axis, index0) as u32;
    Some(Source::Plane { axis, index })
}

fn axis_orientation(axis: Axis, index: u32) -> Orientation {
    match axis {
        Axis::X => Orientation::EastWest { i: index },
        Axis::Y => Orientation::NorthSouth { j: index },
        Axis::Z => Orientation::Depth { k: index },
    }
}

/// The plan of a view at a viewport (physical px): visible faces of the cut block (§27.8)
/// and visible free slices, culled to the frustum (§27.6) and not hidden inside the block,
/// each at the §27.4 level. Hidden slices (`visible: false`) are skipped.
pub fn plan(scene: &SceneInfo, state: &ViewState, viewport: [u32; 2]) -> Plan {
    let grid = &scene.grid;
    let levels = &scene.levels;
    let coarse = levels.len().saturating_sub(1) as u8;
    // §31: volume planes never go finer than the finest stored volume level; only the
    // top face's surface dataset starts at level 0.
    let finest = scene.volume_finest_level.min(coarse);
    let camera = &state.camera;
    let mut planes = Vec::new();
    let topo = scene.topography.as_deref();
    let cuts = state.block.clamped(grid.shape);

    for f in faces::visible_faces(grid, &state.block, camera) {
        let axis = f.face.axis();
        let Some(level) =
            lod::select_level_shown(camera, viewport, &f.corners, Some(axis), levels, topo)
        else {
            continue;
        };
        let layer = state.display.face_layer;
        // R6: a face showing Vs (or the wave over Vs) samples the volume at k = 0, since the
        // surface dataset has no Vs.
        let surface =
            f.face == Face::Top && cuts[2][0] == 0 && state.layers.surface && layer.is_wave();
        let level = if surface { level } else { level.max(finest) };
        let mut p = PlannedPlane {
            kind: PlaneKind::Face(f.face),
            render_id: f.face.render_id(),
            orientation: axis_orientation(axis, f.index0),
            layer,
            clip: Some(f.clip),
            surface,
            level,
            source: None,
        };
        // WP-TOPO: bare relief faces need no data.
        if !matches!(layer, SliceLayer::Relief) {
            p.source = source_for(scene, &p, coarse);
        }
        planes.push(p);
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
        let Some(level) = lod::select_level_shown(camera, viewport, &corners, axis, levels, topo)
        else {
            continue;
        };
        let mut p = PlannedPlane {
            kind: PlaneKind::Slice(s.id),
            render_id: s.id,
            orientation: s.orientation,
            layer: s.layer,
            clip: None,
            surface: false,
            // Oblique slices sample the coarsest volume (§15.2), so that is their level.
            level: if axis.is_some() { level.max(finest) } else { coarse },
            source: None,
        };
        p.source = source_for(scene, &p, coarse);
        planes.push(p);
    }

    let mut statics = Vec::new();
    if planes.iter().any(|p| matches!(p.layer, SliceLayer::Vs | SliceLayer::WaveOverVs { .. })) {
        statics.push(StaticField::Vs);
    }
    if state.display.kind == DisplayKind::PeakMag {
        statics.push(StaticField::PeakMag);
    }
    Plan { planes, coarse, statics }
}
