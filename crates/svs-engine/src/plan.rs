//! What a view needs from the store: the visible planes (block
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
        /// The chunk-aligned lateral part read (`None`: the whole plane).
        crop: Option<Crop>,
    },
    /// The free surface (`read_surface`).
    Surface {
        /// The chunk-aligned part read (`None`: the whole surface).
        crop: Option<Crop>,
    },
    /// A static field (`read_static`; frame is 0).
    Static(StaticField),
}

/// A store request: (plane, level, frame), of one grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DataKey {
    /// The grid (0 for the top grid and single-grid stores).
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

/// A visible plane (or one piece of it: the part of a face or slice inside one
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
    /// Selected level.
    pub level: u8,
    /// The texture it needs; `None` = sampled from the coarsest volume, which is resident
    /// anyway (oblique slices, and axis planes whose level is the coarsest).
    pub source: Option<Source>,
    /// The grid the piece samples.
    pub grid: u8,
    /// The piece's scene-k range (±∞ at the stack's ends).
    pub k_range: [f64; 2],
    /// The world (x, y) box (km, flat) of the piece's part inside the view frustum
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
    /// Static fields a layer needs (at each grid's coarsest level).
    pub statics: Vec<StaticField>,
    /// `(grid, coarsest level)` of grid 0 (always resident) and of each lower grid a
    /// piece samples (whole coarsest volume resident while shown), grid 0 first.
    pub volumes: Vec<(u8, u8)>,
}

impl Plan {
    /// The requests of one frame, most urgent first: the coarsest volumes, then the
    /// planes, then statics (deduplicated).
    pub fn keys(&self, frame: u32) -> Vec<DataKey> {
        let mut out: Vec<DataKey> = (self.volumes.iter())
            .map(|&(grid, level)| DataKey { grid, source: Source::Volume, level, frame })
            .collect();
        for p in &self.planes {
            if let Some(source) = p.source {
                let k = DataKey { grid: p.grid, source, level: p.level, frame };
                if !out.contains(&k) {
                    out.push(k);
                }
            }
        }
        for &s in &self.statics {
            for &(grid, level) in &self.volumes {
                if grid == 0 || s != StaticField::SurfaceVs {
                    out.push(DataKey { grid, source: Source::Static(s), level, frame: 0 });
                }
            }
        }
        out
    }

    /// Each plane one level coarser (decode budget), within what its part allows.
    pub(crate) fn coarsened(&self, scene: &SceneInfo) -> Plan {
        let mut p = self.clone();
        let grids = &scene.grids;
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
    let [a, b] = pl.k_range;
    let mid = 0.5 * (a.max(-1e9) + b.min(1e9));
    parts
        .iter()
        .find(|p| p.grid == pl.grid && mid >= p.k_range[0] - 1e-9 && mid <= p.k_range[1] + 1e-9)
        .copied()
}

/// Values a request returns (from the level shapes of its grid).
pub fn values_of(scene: &SceneInfo, key: &DataKey) -> u64 {
    let grids = &scene.grids;
    let Some(g) = grids.get(usize::from(key.grid)) else { return 0 };
    let Some(l) = g.levels.get(usize::from(key.level)) else { return 0 };
    let [ni, nj, nk] = l.shape.map(|n| n as u64);
    // A crop's lateral extents.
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

/// The plane request of a piece: its axis plane in its grid at its level (the
/// grid's plane nearest the scene plane, in the flat scene space); `None` at the grid's
/// coarsest level (sampled from the resident volume).
fn source_for(scene: &SceneInfo, p: &PlannedPlane, coarse: u8) -> Option<Source> {
    if p.surface {
        return Some(Source::Surface { crop: None });
    }
    let (axis, index0) = p.orientation.axis_index();
    if p.level >= coarse {
        return None;
    }
    let grids = &scene.grids;
    let g = &grids[usize::from(p.grid)];
    let lg = g.flat_level(&scene.grid, p.level);
    let index = plane_index_at_level(&scene.grid, &lg, axis, index0 as usize) as u32;
    Some(Source::Plane { axis, index, crop: None })
}

/// A plane split into the scene's parts: one piece per part its scene-k extent
/// `[k_lo, k_hi]` crosses, each with its level chosen on the piece's own corners and
/// clamped to what the part stores; adjacent pieces of one grid at the same level merge.
fn pieces(
    scene: &SceneInfo,
    camera: &svs_core::Camera,
    viewport: [u32; 2],
    corners: &[DVec3],
    axis: Axis,
    [k_lo, k_hi]: [f64; 2],
    template: &PlannedPlane,
) -> Vec<PlannedPlane> {
    let grids = &scene.grids;
    let parts = scene.parts();
    let topo = scene.topography.as_deref();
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
        let level = if template.surface { level } else { part.level_for(g, level) };
        let coarse = g.levels.len().saturating_sub(1) as u8;
        let mut p = template.clone();
        p.grid = part.grid;
        p.level = level;
        p.k_range = [a, b];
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
            last.k_range[1] = b;
            last.view_xy = crate::crop::union_xy(last.view_xy, p.view_xy);
            continue;
        }
        out.push(p);
    }
    out
}

/// The plan of a view at a viewport (physical px): visible faces of the cut block
/// and visible free slices, culled to the frustum and not hidden inside the block,
/// each at its selected level. Hidden slices (`visible: false`) are skipped. Every
/// plane is split into one piece per part of the scene it crosses.
pub fn plan(scene: &SceneInfo, state: &ViewState, viewport: [u32; 2]) -> Plan {
    let grid = &scene.grid;
    let camera = &state.camera;
    let mut planes = Vec::new();
    let cuts = state.block.clamped(grid.shape);
    let (k_lo, k_hi) = (f64::from(cuts[2][0]), f64::from(cuts[2][1]));

    for f in faces::visible_faces(grid, &state.block, camera) {
        let axis = f.face.axis();
        let layer = state.display.face_layer;
        // A face showing Vs (or the wave over Vs) samples the volume at k = 0, since the
        // surface dataset has no Vs.
        let surface =
            f.face == Face::Top && cuts[2][0] == 0 && state.layers.surface && layer.is_wave();
        let template = PlannedPlane {
            kind: PlaneKind::Face(f.face),
            render_id: f.face.render_id(),
            orientation: Orientation::at(axis, f.index0),
            layer,
            clip: Some(f.clip),
            surface,
            level: 0,
            source: (!matches!(layer, SliceLayer::Relief)).then_some(Source::Volume),
            grid: 0,
            k_range: [f64::NEG_INFINITY, f64::INFINITY],
            view_xy: None,
        };
        let (a, b) =
            if axis == Axis::Z { (f64::from(f.index0), f64::from(f.index0)) } else { (k_lo, k_hi) };
        for mut p in pieces(scene, camera, viewport, &f.corners, axis, [a, b], &template) {
            if surface {
                // The top face's surface dataset (grid 0) starts at level 0.
                p.grid = 0;
                p.source = Some(Source::Surface { crop: None });
            }
            planes.push(p);
        }
    }

    for s in state.slices.iter().filter(|s| s.visible) {
        if faces::slice_hidden_by_block(grid, &state.block, camera, &s.orientation) {
            continue;
        }
        let (axis, index) = s.orientation.axis_index();
        let corners = geom::axis_quad(grid, axis, index as usize).corners().to_vec();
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
            k_range: [f64::NEG_INFINITY, f64::INFINITY],
            view_xy: None,
        };
        let nk = grid.shape[2].saturating_sub(1) as f64;
        let (a, b) = if axis == Axis::Z { (index as f64, index as f64) } else { (0.0, nk) };
        planes.extend(pieces(scene, camera, viewport, &corners, axis, [a, b], &template));
    }

    let coarsest = |g: u8| scene.grids[usize::from(g)].levels.len().saturating_sub(1) as u8;
    let mut volumes = vec![(0, coarsest(0))];
    for p in &planes {
        if !volumes.iter().any(|l| l.0 == p.grid) {
            volumes.push((p.grid, coarsest(p.grid)));
        }
    }
    volumes.sort();

    let mut statics = Vec::new();
    let vs_layer =
        |p: &&PlannedPlane| matches!(p.layer, SliceLayer::Vs | SliceLayer::WaveOverVs { .. });
    if planes.iter().any(|p| vs_layer(&p)) {
        statics.push(StaticField::Vs);
    }
    // A top face showing Vs (the uncut top of grid 0) draws the stored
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
    Plan { planes, statics, volumes }
}

/// The piece model (restructure Step 3a): the plan is the draw list. Built beside the
/// planner above, which still drives the engine; `tests/pieces.rs` proves that the draws
/// made from [`piece::Plan::resolve`] equal today's `slice_draws` byte for byte.
pub mod piece {
    use super::{DataKey, Source};
    use crate::crop::{self, Chunks};
    use crate::faces::{self, Face};
    use crate::lod;
    use glam::DVec3;
    use std::collections::HashMap;
    use svs_core::{Axis, DisplayKind, NodeGrid, Part, SceneInfo};
    use svs_render::geom::{self, Quad};
    use svs_render::upload::plane_index_at_level;
    use svs_render::{DrawPiece, TexPlace};
    use svs_session::{SliceLayer, ViewState};
    use svs_store::{Crop, StaticField};

    /// A box in world (x, y) km, `[[x0, x1], [y0, y1]]`.
    pub type Xy = [[f64; 2]; 2];

    /// What a plane belongs to.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Owner {
        /// A block face.
        Face(Face),
        /// A free slice (its index in `ViewState::slices`).
        Slice(usize),
    }

    /// Stage 1: a plane's geometry only (also the input of hit-testing).
    #[derive(Debug, Clone, PartialEq)]
    pub struct Plane {
        /// Face or slice.
        pub owner: Owner,
        /// Normal axis.
        pub axis: Axis,
        /// Scene level-0 index along the normal (Z: scene k).
        pub index0: u32,
        /// Corners (flat km); faces clipped to the block.
        pub outline: [DVec3; 4],
        /// A free slice inside the closed block (not drawn, still draggable).
        pub hidden: bool,
    }

    /// Which statics (group 0) a piece samples.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Statics {
        /// Grid `g`'s Vs and peak.
        Grid(u8),
        /// The stored full-resolution surface Vs (a depth plane at k = 0 of grid 0).
        SurfaceVs,
    }

    /// The slab-bottom blend of a vertical piece of a grid with a slab.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Blend {
        /// The other piece's texture (resolved: the one sampled).
        pub partner: DataKey,
        /// Flat z (km) of the slab's last layer and one coarse cell lower, for the level
        /// of the rest part's texture as planned (resolved: as sampled).
        pub z_km: [f64; 2],
        /// The same for the rest part on its grid's coarsest volume.
        pub z_fallback_km: [f64; 2],
        /// Whether this piece's own texture is the slab's level 0.
        pub primary_is_l0: bool,
        /// The crop box of `partner` (`None`: uncropped).
        pub partner_xy: Option<Xy>,
    }

    /// Stage 2: one per (plane, part); after [`Plan::resolve`], one per draw.
    #[derive(Debug, Clone, PartialEq)]
    pub struct Piece {
        /// Face or slice.
        pub owner: Owner,
        /// Normal axis.
        pub axis: Axis,
        /// Scene level-0 index along the normal.
        pub index0: u32,
        /// The part of the scene the piece lies in (the only place parts apply).
        pub part: Part,
        /// Flat km, clipped to the block and to the part's z range.
        pub quad: Quad,
        /// Layer drawn.
        pub layer: SliceLayer,
        /// The top face drawn from the surface pyramid.
        pub surface: bool,
        /// Selected level, already `Part::level_for`'d (0 for culled pieces).
        pub level: u8,
        /// Outside the view: kept only by [`plan_with`]`(.., keep_culled = true)`.
        pub culled: bool,
        /// The store request of this piece's own level (`None`: none, sampled from the
        /// coarsest volume).
        pub request: Option<DataKey>,
        /// The texture drawn: the finest request among the pieces of this plane and grid
        /// whose level this part allows (what the old renderer's resident-plane search
        /// found); `None`: the coarsest volume. Resolved: the texture sampled.
        pub tex: Option<DataKey>,
        /// The crop box of `tex` (`None`: uncropped).
        pub tex_xy: Option<Xy>,
        /// The grid's coarsest volume.
        pub fallback: DataKey,
        /// Group 0 choice.
        pub statics: Statics,
        /// Slab-bottom blend.
        pub blend: Option<Blend>,
        /// The plane's outline, on its first piece.
        pub outline: Option<[DVec3; 4]>,
        /// Visible world (x, y) box of the piece (crops).
        pub view_xy: Option<Xy>,
    }

    impl Piece {
        /// The renderer's view of a resolved piece.
        pub fn draw_piece(&self) -> DrawPiece<DataKey> {
            DrawPiece {
                axis: self.axis,
                quad: self.quad,
                layer: self.layer,
                surface: self.surface,
                grid: if self.surface { 0 } else { self.part.grid },
                surface_vs: self.statics == Statics::SurfaceVs,
                tex: self.tex,
                blend: self.blend.map(|b| (b.partner, b.z_km, b.primary_is_l0)),
                outline: self.outline,
            }
        }
    }

    /// Where a store request's texture sits (`None` for statics).
    pub fn tex_place(key: &DataKey) -> Option<TexPlace> {
        let (grid, level) = (key.grid, key.level);
        Some(match key.source {
            Source::Volume => TexPlace::Volume { grid, level },
            Source::Plane { axis, index, crop } => TexPlace::Plane {
                grid,
                level,
                axis,
                index,
                offset: crop.map_or([0; 2], |c| {
                    std::array::from_fn(|a| if a == axis.index() { 0 } else { c[a][0] })
                }),
            },
            Source::Surface { crop } => {
                TexPlace::Surface { level, offset: crop.map_or([0; 2], |c| [c[0][0], c[1][0]]) }
            }
            Source::Static(_) => return None,
        })
    }

    /// Crop hysteresis across ticks, by crop identity.
    #[derive(Debug, Clone, Default)]
    pub struct CropMemory {
        chunks: Chunks,
        prev: HashMap<(Owner, u8, u8, Source), Option<Crop>>,
    }

    impl CropMemory {
        /// Empty memory over the store's chunk extents.
        pub fn new(chunks: Chunks) -> CropMemory {
            CropMemory { chunks, prev: HashMap::new() }
        }
    }

    /// What a view draws and needs.
    #[derive(Debug, Clone, PartialEq)]
    pub struct Plan {
        /// Faces, then free slices (hidden ones included).
        pub planes: Vec<Plane>,
        /// Draw order: faces in `Face::ALL` order, free slices in state order, then the
        /// surface piece.
        pub pieces: Vec<Piece>,
        /// Coarsest volumes (grid 0 and each grid a piece samples), grid order.
        pub volumes: Vec<DataKey>,
        /// Static fields a layer needs.
        pub statics: Vec<DataKey>,
        /// The cut block's box (`[lo, hi]` km) when a face is drawn.
        pub block: Option<[[f64; 3]; 2]>,
        /// The frame of every wave key.
        pub frame: u32,
    }

    /// The plan of a view: culled pieces dropped.
    pub fn plan(
        scene: &SceneInfo,
        state: &ViewState,
        viewport: [u32; 2],
        crops: Option<&mut CropMemory>,
    ) -> Plan {
        plan_with(scene, state, viewport, crops, false)
    }

    /// [`plan`], optionally keeping the culled (off-screen) pieces of planes that have a
    /// visible piece, as the old renderer drew them.
    pub fn plan_with(
        scene: &SceneInfo,
        state: &ViewState,
        viewport: [u32; 2],
        crops: Option<&mut CropMemory>,
        keep_culled: bool,
    ) -> Plan {
        let grid = &scene.grid;
        let camera = &state.camera;
        let cuts = state.block.clamped(grid.shape);
        let (k_lo, k_hi) = (f64::from(cuts[2][0]), f64::from(cuts[2][1]));
        let mut planes = Vec::new();
        let mut pieces = Vec::new();
        let mut surface_piece = None;
        let mut block = None;
        let ctx = Ctx { scene, state, viewport, keep_culled };

        for f in faces::visible_faces(grid, &state.block, camera) {
            let axis = f.face.axis();
            let layer = state.display.face_layer;
            let surface =
                f.face == Face::Top && cuts[2][0] == 0 && state.layers.surface && layer.is_wave();
            let quad = clip_quad(&geom::axis_quad(grid, axis, f.index0 as usize), f.clip);
            let owner = Owner::Face(f.face);
            planes.push(Plane {
                owner,
                axis,
                index0: f.index0,
                outline: quad.corners(),
                hidden: false,
            });
            let (a, b) = if axis == Axis::Z {
                (f64::from(f.index0), f64::from(f.index0))
            } else {
                (k_lo, k_hi)
            };
            let ps =
                ctx.plane_pieces(owner, axis, f.index0, &f.corners, [a, b], quad, layer, surface);
            if !ps.is_empty() {
                block = Some(f.clip);
            }
            if surface {
                surface_piece = ps.into_iter().next();
            } else {
                pieces.extend(ps);
            }
        }

        for (n, s) in state.slices.iter().enumerate().filter(|(_, s)| s.visible) {
            let (axis, index) = s.orientation.axis_index();
            let quad = geom::axis_quad(grid, axis, index as usize);
            let hidden = faces::slice_hidden_by_block(grid, &state.block, camera, &s.orientation);
            let owner = Owner::Slice(n);
            planes.push(Plane { owner, axis, index0: index, outline: quad.corners(), hidden });
            if hidden {
                continue;
            }
            let nk = grid.shape[2].saturating_sub(1) as f64;
            let (a, b) = if axis == Axis::Z { (index as f64, index as f64) } else { (0.0, nk) };
            let corners = quad.corners();
            pieces.extend(ctx.plane_pieces(
                owner,
                axis,
                index,
                &corners,
                [a, b],
                quad,
                s.layer,
                false,
            ));
        }

        // The surface is not drawn under a depth plane at k = 0.
        let depth_at_top = pieces.iter().any(|p| p.axis == Axis::Z && clamp_k(grid, p.index0) == 0);
        if let Some(p) = surface_piece.filter(|_| !depth_at_top) {
            pieces.push(p);
        }

        let mut out = Plan {
            planes,
            pieces,
            volumes: Vec::new(),
            statics: Vec::new(),
            block,
            frame: state.time.frame,
        };
        out.finish(scene, state.display.kind, crops);
        out
    }

    fn clamp_k(grid: &NodeGrid, k: u32) -> u32 {
        k.min(grid.shape[2].saturating_sub(1) as u32)
    }

    struct Ctx<'a> {
        scene: &'a SceneInfo,
        state: &'a ViewState,
        viewport: [u32; 2],
        keep_culled: bool,
    }

    impl Ctx<'_> {
        /// One piece per part the plane's quad crosses (the old renderer's rule), each
        /// with the old planner's level choice on its own corners (`None`: culled).
        #[allow(clippy::too_many_arguments)]
        fn plane_pieces(
            &self,
            owner: Owner,
            axis: Axis,
            index0: u32,
            corners: &[DVec3],
            [k_lo, k_hi]: [f64; 2],
            quad: Quad,
            layer: SliceLayer,
            surface: bool,
        ) -> Vec<Piece> {
            let scene = self.scene;
            let grid = &scene.grid;
            let camera = &self.state.camera;
            let parts = scene.parts();
            let topo = scene.topography.as_deref();
            let z = |k: f64| -(grid.origin_m[2] + k * grid.h_m[2]) / 1000.0;
            let zq = quad
                .corners()
                .iter()
                .fold([f64::MAX, f64::MIN], |a, c| [a[0].min(c.z), a[1].max(c.z)]);
            let index = index0.min(grid.shape[axis.index()].saturating_sub(1) as u32);
            let mut out: Vec<Piece> = Vec::new();
            let mut selected_any = false;
            for part in &parts {
                let g = &scene.grids[usize::from(part.grid)];
                // The old planner: level and visible box on the piece's corners.
                let (a, b) = (part.k_range[0].max(k_lo), part.k_range[1].min(k_hi));
                let inside = if k_lo == k_hi {
                    k_lo > part.k_range[0] - 1e-9 && k_lo <= part.k_range[1] + 1e-9
                } else {
                    a < b
                };
                let mut sel = None;
                if inside && !(k_lo == k_hi && selected_any) {
                    let (zt, zb) = (z(a), z(b));
                    let pc: Vec<DVec3> = corners
                        .iter()
                        .map(|c| DVec3::new(c.x, c.y, c.z.clamp(zb.min(zt), zb.max(zt))))
                        .collect();
                    let level =
                        lod::select_level_shown(camera, self.viewport, &pc, axis, &g.levels, topo);
                    if let Some(level) = level {
                        let level = if surface { level } else { part.level_for(g, level) };
                        sel = Some((level, crop::visible_xy(camera, self.viewport, &pc, topo)));
                        selected_any = true;
                    }
                }
                // The old renderer: the quad cut to the part.
                let piece_quad = if axis == Axis::Z {
                    let k = f64::from(index);
                    let owner_part =
                        parts.iter().find(|p| k > p.k_range[0] - 1e-9 && k <= p.k_range[1] + 1e-9);
                    (owner_part == Some(part)).then_some(quad)
                } else {
                    let [zb, zt] = part.z_range_km(grid, zq[0], zq[1]);
                    if zt - zb <= 1e-12 {
                        None
                    } else if zb <= zq[0] && zt >= zq[1] {
                        Some(quad)
                    } else {
                        Some(clip_quad(&quad, [[-1e30, -1e30, zb], [1e30, 1e30, zt]]))
                    }
                };
                let Some(piece_quad) = piece_quad else { continue };
                let statics = if !surface && axis == Axis::Z && index == 0 && part.grid == 0 {
                    Statics::SurfaceVs
                } else {
                    Statics::Grid(part.grid)
                };
                let pgrid = if surface { 0 } else { part.grid };
                out.push(Piece {
                    owner,
                    axis,
                    index0,
                    part: *part,
                    quad: piece_quad,
                    layer,
                    surface,
                    level: sel.map_or(0, |s| s.0),
                    culled: sel.is_none(),
                    request: None,
                    tex: None,
                    tex_xy: None,
                    fallback: DataKey {
                        grid: pgrid,
                        source: Source::Volume,
                        level: coarsest(scene, pgrid),
                        frame: self.state.time.frame,
                    },
                    statics,
                    blend: None,
                    outline: None,
                    view_xy: sel.and_then(|s| s.1),
                });
            }
            if out.iter().all(|p| p.culled) {
                return Vec::new();
            }
            if !self.keep_culled {
                out.retain(|p| !p.culled);
            }
            if !surface && let Some(first) = out.first_mut() {
                first.outline = Some(quad.corners());
            }
            out
        }
    }

    fn coarsest(scene: &SceneInfo, grid: u8) -> u8 {
        scene.grids[usize::from(grid)].levels.len().saturating_sub(1) as u8
    }

    /// An axis-aligned quad shrunk to an axis-aligned box (svs-render's `clip_quad`).
    fn clip_quad(q: &Quad, b: [[f64; 3]; 2]) -> Quad {
        let (lo, hi) = (DVec3::from_array(b[0]), DVec3::from_array(b[1]));
        let c = |p: DVec3| p.clamp(lo, hi);
        let corner = c(q.corner);
        Quad {
            corner,
            edge_x: c(q.corner + q.edge_x) - corner,
            edge_y: c(q.corner + q.edge_y) - corner,
        }
    }

    /// svs-render's `intersect_xy`.
    fn intersect_xy(a: Option<Xy>, b: Option<Xy>) -> Option<Xy> {
        match (a, b) {
            (Some(a), Some(b)) => Some(std::array::from_fn(|n| {
                [a[n][0].max(b[n][0]), a[n][1].min(b[n][1]).max(a[n][0].max(b[n][0]))]
            })),
            (x, None) | (None, x) => x,
        }
    }

    /// svs-render's `split_quad`: the inside of a crop box (`true`) and up to four strips
    /// around it (`false`), in the order [inside, −x, +x, −y, +y]; empty parts dropped.
    pub fn split_quad(q: &Quad, crop: Option<Xy>) -> Vec<(Quad, bool)> {
        let Some([[x0, x1], [y0, y1]]) = crop else { return vec![(*q, true)] };
        const BIG: f64 = f64::INFINITY;
        let boxes = [
            ([x0, x1], [y0, y1], true),
            ([-BIG, x0], [-BIG, BIG], false),
            ([x1, BIG], [-BIG, BIG], false),
            ([x0, x1], [-BIG, y0], false),
            ([x0, x1], [y1, BIG], false),
        ];
        boxes
            .iter()
            .map(|&([a, b], [c, d], fine)| (clip_quad(q, [[a, c, -BIG], [b, d, BIG]]), fine))
            .filter(|(p, _)| p.edge_x.cross(p.edge_y).length() > 1e-12)
            .collect()
    }

    /// The crop box (km) of a cropped plane or surface request: between the first and
    /// last node of the texture the store returns (svs-render's `crop_xy`).
    fn crop_box(scene: &SceneInfo, key: &DataKey) -> Option<Xy> {
        let (lg, axis, crop) = match key.source {
            Source::Plane { axis, crop: Some(c), .. } => {
                (scene.grids[usize::from(key.grid)].flat_level(&scene.grid, key.level), axis, c)
            }
            Source::Surface { crop: Some(c) } => {
                let [fi, fj, _] = scene
                    .levels
                    .get(usize::from(key.level))
                    .map_or([1u32 << key.level.min(31); 3], |l| l.factors);
                (scene.grid.level_grid([fi, fj, 1]), Axis::Z, c)
            }
            _ => return None,
        };
        let lateral = |a: usize| a != axis.index();
        let offset = |a: usize| if lateral(a) { crop[a][0] } else { 0 };
        let dims = |a: usize| crop[a][1].saturating_sub(crop[a][0]) as usize;
        let shifted_shape = |a: usize| lg.shape[a];
        if (0..2).all(|a| !lateral(a) || (offset(a) == 0 && dims(a) >= shifted_shape(a))) {
            return None;
        }
        let range = |a: usize| {
            let n0 = f64::from(offset(a));
            let n1 = n0 + dims(a).saturating_sub(1) as f64;
            [(lg.origin_m[a] + n0 * lg.h_m[a]) / 1000.0, (lg.origin_m[a] + n1 * lg.h_m[a]) / 1000.0]
        };
        let inf = [f64::NEG_INFINITY, f64::INFINITY];
        Some([if lateral(1) { range(1) } else { inf }, if lateral(0) { range(0) } else { inf }])
    }

    /// The plane request of a piece at `level` (`None` at the grid's coarsest level),
    /// as the old planner's `source_for`.
    fn plane_source(scene: &SceneInfo, p: &Piece, level: u8) -> Option<Source> {
        if level >= coarsest(scene, p.part.grid) {
            return None;
        }
        let g = &scene.grids[usize::from(p.part.grid)];
        let lg = g.flat_level(&scene.grid, level);
        let index = plane_index_at_level(&scene.grid, &lg, p.axis, p.index0 as usize) as u32;
        Some(Source::Plane { axis: p.axis, index, crop: None })
    }

    impl Plan {
        /// Requests, textures, crops, blends, volumes and statics from the pieces'
        /// geometry, parts and levels.
        fn finish(&mut self, scene: &SceneInfo, kind: DisplayKind, crops: Option<&mut CropMemory>) {
            let frame = self.frame;
            for p in &mut self.pieces {
                p.request = if p.culled {
                    None
                } else if p.surface {
                    Some(DataKey {
                        grid: 0,
                        source: Source::Surface { crop: None },
                        level: p.level,
                        frame,
                    })
                } else if matches!(p.layer, SliceLayer::Relief) {
                    None
                } else {
                    plane_source(scene, p, p.level).map(|source| DataKey {
                        grid: p.part.grid,
                        source,
                        level: p.level,
                        frame,
                    })
                };
            }
            if let Some(mem) = crops {
                self.apply_crops(scene, mem);
            }
            // Textures: the finest request of the plane in the piece's grid that its
            // part allows.
            let adopted = |pieces: &[Piece], owner: Owner, part: &Part| -> Option<DataKey> {
                let g = &scene.grids[usize::from(part.grid)];
                pieces
                    .iter()
                    .filter(|q| q.owner == owner && !q.surface && q.part.grid == part.grid)
                    .filter_map(|q| q.request)
                    .filter(|k| part.allows(g, k.level))
                    .min_by_key(|k| k.level)
            };
            let parts = scene.parts();
            let n = self.pieces.len();
            for i in 0..n {
                let p = &self.pieces[i];
                let tex =
                    if p.surface { p.request } else { adopted(&self.pieces, p.owner, &p.part) };
                let g = &scene.grids[usize::from(p.part.grid)];
                let mut blend = None;
                if p.axis != Axis::Z && !p.surface && g.has_slab() {
                    let slab = parts.iter().find(|q| q.grid == p.part.grid && q.slab);
                    let rest = parts.iter().find(|q| q.grid == p.part.grid && !q.slab);
                    let s0 = slab
                        .and_then(|q| adopted(&self.pieces, p.owner, q))
                        .filter(|k| k.level == 0);
                    let r1 = rest.and_then(|q| adopted(&self.pieces, p.owner, q));
                    let zz = |level: u8| {
                        let grid = &scene.grid;
                        let fk = g.levels.get(usize::from(level)).map_or(2, |l| l.factors[2]);
                        let kl = (g.k_offset + g.level0_nk) as f64 - 1.0;
                        let z = |k: f64| -(grid.origin_m[2] + k * grid.h_m[2]) / 1000.0;
                        [z(kl), z(kl + f64::from(fk.max(1)))]
                    };
                    let zf = zz(p.fallback.level);
                    if let Some(s0) = s0 {
                        blend = Some(if p.part.slab {
                            let partner = r1.unwrap_or(p.fallback);
                            Blend {
                                partner,
                                z_km: zz(partner.level),
                                z_fallback_km: zf,
                                primary_is_l0: true,
                                partner_xy: r1.and_then(|k| crop_box(scene, &k)),
                            }
                        } else {
                            Blend {
                                partner: s0,
                                z_km: zz(tex.map_or(p.fallback.level, |k| k.level)),
                                z_fallback_km: zf,
                                primary_is_l0: false,
                                partner_xy: crop_box(scene, &s0),
                            }
                        });
                    }
                }
                let p = &mut self.pieces[i];
                p.tex = tex;
                p.tex_xy = tex.and_then(|k| crop_box(scene, &k));
                p.blend = blend;
            }

            let mut grids: Vec<u8> = vec![0];
            for p in self.pieces.iter().filter(|p| !p.culled) {
                let g = if p.surface { 0 } else { p.part.grid };
                if !grids.contains(&g) {
                    grids.push(g);
                }
            }
            grids.sort();
            self.volumes = grids
                .iter()
                .map(|&g| DataKey {
                    grid: g,
                    source: Source::Volume,
                    level: coarsest(scene, g),
                    frame,
                })
                .collect();
            let shown = || self.pieces.iter().filter(|p| !p.culled);
            let vs_layer =
                |p: &Piece| matches!(p.layer, SliceLayer::Vs | SliceLayer::WaveOverVs { .. });
            let mut fields = Vec::new();
            if shown().any(vs_layer) {
                fields.push(StaticField::Vs);
            }
            let top = |p: &Piece| {
                (if p.surface { 0 } else { p.part.grid }) == 0
                    && (p.surface || p.owner == Owner::Face(Face::Top) && p.index0 == 0)
            };
            if shown().filter(|p| vs_layer(p)).any(top) {
                fields.push(StaticField::SurfaceVs);
            }
            if kind == DisplayKind::PeakMag {
                fields.push(StaticField::PeakMag);
            }
            self.statics = Vec::new();
            for s in fields {
                for v in &self.volumes {
                    if v.grid == 0 || s != StaticField::SurfaceVs {
                        self.statics.push(DataKey {
                            grid: v.grid,
                            source: Source::Static(s),
                            level: v.level,
                            frame: 0,
                        });
                    }
                }
            }
        }

        /// Crops per crop identity (owner, grid, level, uncropped source), over the union
        /// of the visible boxes of the pieces sharing it; a crop is kept while it holds
        /// what the view needs.
        fn apply_crops(&mut self, scene: &SceneInfo, mem: &mut CropMemory) {
            type Id = (Owner, u8, u8, Source);
            let mut ids: Vec<(Id, Option<Xy>)> = Vec::new();
            for p in &self.pieces {
                let Some(k) = p.request else { continue };
                if !matches!(k.source, Source::Plane { .. } | Source::Surface { .. }) {
                    continue;
                }
                let id = (p.owner, k.grid, k.level, crop::uncropped(k.source));
                match ids.iter_mut().find(|e| e.0 == id) {
                    Some(e) => e.1 = crop::union_xy(e.1, p.view_xy),
                    None => ids.push((id, p.view_xy)),
                }
            }
            let mut next = HashMap::new();
            for (id, xy) in ids {
                let (_, grid, level, source) = id;
                let need = crop::crop_for(scene, &mem.chunks, source, grid, level, xy, 0);
                let c = match mem.prev.get(&id) {
                    Some(&Some(old)) if crop::contains(Some(old), need) => Some(old),
                    _ => crop::crop_for(scene, &mem.chunks, source, grid, level, xy, 1),
                };
                next.insert(id, c);
            }
            for p in &mut self.pieces {
                if let Some(k) = &mut p.request
                    && let Some(&c) =
                        next.get(&(p.owner, k.grid, k.level, crop::uncropped(k.source)))
                {
                    let mut s = Some(k.source);
                    crop::set_crop(&mut s, c);
                    k.source = s.expect("set");
                }
            }
            mem.prev = next;
        }

        /// The requests of one frame, most urgent first: coarsest volumes, then plane and
        /// surface textures (draw order), then statics (deduplicated).
        pub fn keys(&self, frame: u32) -> Vec<DataKey> {
            let at = |k: &DataKey| DataKey { frame, ..*k };
            let mut out: Vec<DataKey> = self.volumes.iter().map(at).collect();
            for k in self.pieces.iter().filter_map(|p| p.request) {
                let k = at(&k);
                if !out.contains(&k) {
                    out.push(k);
                }
            }
            out.extend(self.statics.iter().copied());
            out
        }

        /// Each piece one level coarser (decode budget), within what its part allows.
        pub fn coarsened(&self, scene: &SceneInfo, crops: Option<&mut CropMemory>) -> Plan {
            self.with_levels(
                scene,
                &|pc| {
                    let g = &scene.grids[usize::from(pc.part.grid)];
                    let level = lod::coarser(pc.level, g.levels.len());
                    if pc.surface { level } else { pc.part.level_for(g, level) }
                },
                crops,
            )
        }

        /// The plan with each visible piece at `level(piece)` (taken as given), its
        /// requests, crops, textures and blends redone.
        pub fn with_levels(
            &self,
            scene: &SceneInfo,
            level: &dyn Fn(&Piece) -> u8,
            crops: Option<&mut CropMemory>,
        ) -> Plan {
            let mut p = self.clone();
            for pc in p.pieces.iter_mut().filter(|pc| !pc.culled) {
                pc.level = level(pc);
            }
            let peak = Source::Static(StaticField::PeakMag);
            let kind = if self.statics.iter().any(|k| k.source == peak) {
                DisplayKind::PeakMag
            } else {
                DisplayKind::Mag
            };
            p.finish(scene, kind, crops);
            p
        }

        /// The draw list given what is resident: a texture not resident becomes the
        /// coarsest volume (`None` if that is not resident either); a cropped texture
        /// splits its piece into the inside quad plus up to four strips on the coarsest
        /// volume ([inside, −x, +x, −y, +y]); a blend is kept only if its partner is
        /// resident (and, at the slab, the slab's own level-0 texture).
        pub fn resolve(&self, resident: &dyn Fn(&DataKey) -> bool) -> Vec<Piece> {
            let mut out = Vec::new();
            for p in &self.pieces {
                let own = p.tex.filter(|k| resident(k));
                let fb = Some(p.fallback).filter(|k| resident(k));
                let primary = own.or(fb);
                let blend = p.blend.and_then(|b| {
                    let (partner, z_km, xy) = if b.primary_is_l0 {
                        own?;
                        if resident(&b.partner) {
                            (b.partner, b.z_km, b.partner_xy)
                        } else {
                            (fb?, b.z_fallback_km, None)
                        }
                    } else {
                        if !resident(&b.partner) || primary?.level == 0 {
                            return None;
                        }
                        let z = if own.is_some() { b.z_km } else { b.z_fallback_km };
                        (b.partner, z, b.partner_xy)
                    };
                    if b.primary_is_l0 && partner.level == 0 {
                        return None;
                    }
                    Some(Blend { partner, z_km, partner_xy: xy, ..b })
                });
                let crop = intersect_xy(own.and(p.tex_xy), blend.and_then(|b| b.partner_xy));
                let mut first = true;
                for (quad, fine) in split_quad(&p.quad, crop) {
                    let mut q = p.clone();
                    q.quad = quad;
                    q.tex = if fine { primary } else { fb };
                    q.tex_xy = None;
                    q.blend = if fine { blend } else { None };
                    if !first {
                        q.outline = None;
                    }
                    first = false;
                    out.push(q);
                }
            }
            out
        }
    }
}
