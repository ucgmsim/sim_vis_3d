//! The piece model: the plan is the draw list. A view's visible planes (block faces and
//! free slices) become pieces, one per part of the scene (`svs_store::stack`) a plane
//! crosses, each at its selected level with its store request; residency, decode-ahead
//! and presentation read the plan's keys, and [`Plan::resolve`] turns it into the
//! renderer's draw list against what is resident. Pure: no store, clock or GPU.

mod faces;
mod view;

pub use faces::Face;
pub use view::Chunks;

use crate::render::geom::{self, Quad};
use crate::render::{DrawList, DrawPiece, GroupStatics, TexPlace};
use crate::state::{SliceLayer, ViewState};
use glam::DVec3;
use std::collections::HashMap;
use svs_store::{Axis, DisplayKind, GridInfo, NodeGrid, Part, SceneInfo};
use svs_store::{Crop, StaticField};
use view::Xy;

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

impl Source {
    /// The source with its crop replaced (planes and surfaces; others unchanged).
    pub(crate) fn with_crop(self, crop: Option<Crop>) -> Source {
        match self {
            Source::Plane { axis, index, .. } => Source::Plane { axis, index, crop },
            Source::Surface { .. } => Source::Surface { crop },
            other => other,
        }
    }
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

/// What a plane belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Owner {
    /// A block face.
    Face(Face),
    /// A free slice (its index in `ViewState::slices`).
    Slice(usize),
}

/// Stage 1: a plane's geometry only (also the input of hit-testing).
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// The outline as a quad.
    pub(crate) quad: Quad,
    /// Scene k range the plane spans (a depth plane: its own k twice).
    pub(crate) k_range: [f64; 2],
    /// Layer drawn.
    pub(crate) layer: SliceLayer,
    /// The top face drawn from the surface pyramid.
    pub(crate) surface: bool,
    /// A face's block box as a draw clip (`[lo, hi]` km).
    pub(crate) clip: Option<[[f64; 3]; 2]>,
}

/// Which statics (group 0) a piece samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Statics {
    /// Grid `g`'s Vs and peak.
    Grid(u8),
    /// The stored full-resolution surface Vs (a depth plane at k = 0 of grid 0), when
    /// resident; else grid 0's.
    SurfaceVs,
}

/// Stage 2: one visible piece per (plane, part).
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
    /// Selected level, already `Part::level_for`'d.
    pub level: u8,
    /// The store request of this piece's level (`None`: none, sampled from the coarsest
    /// volume: relief, or the grid's coarsest level).
    pub request: Option<DataKey>,
    /// The grid's coarsest volume.
    pub fallback: DataKey,
    /// Group 0 choice.
    pub statics: Statics,
    /// The plane's outline, on its first piece.
    pub outline: Option<[DVec3; 4]>,
    /// Visible world (x, y) box of the piece (crops; `None`: unknown, read whole).
    pub(crate) view_xy: Option<Xy>,
}

impl Owner {
    /// `face:{name}` or `slice:{index}`.
    pub(crate) fn label(&self) -> String {
        match self {
            Owner::Face(f) => format!("face:{}", f.name()),
            Owner::Slice(n) => format!("slice:{n}"),
        }
    }
}

impl Piece {
    /// Its owner's label.
    pub fn label(&self) -> String {
        self.owner.label()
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
    /// The display kind (the peak static is requested for `PeakMag`).
    pub kind: DisplayKind,
}

/// Stage 1 of [`plan`], cheap and independent of the viewport (also the input of
/// hit-testing): the visible faces of the cut block, then the visible free slices (hidden
/// ones included, marked).
pub fn planes(scene: &SceneInfo, state: &ViewState) -> Vec<Plane> {
    let grid = &scene.grid;
    let camera = &state.camera;
    let cuts = state.cut_indices(scene);
    let mut out = Vec::new();
    for f in faces::visible_faces(grid, cuts, camera) {
        let axis = f.face.axis();
        let layer = state.display.face_layer;
        // A face showing Vs (or the wave over Vs) samples the volume at k = 0, since the
        // surface dataset has no Vs.
        let surface =
            f.face == Face::Top && cuts[2][0] == 0 && state.layers.surface && layer.is_wave();
        let quad = geom::axis_quad(grid, axis, f.index0 as usize).clipped(f.clip);
        let k_range = if axis == Axis::Z {
            [f64::from(f.index0); 2]
        } else {
            [f64::from(cuts[2][0]), f64::from(cuts[2][1])]
        };
        out.push(Plane {
            owner: Owner::Face(f.face),
            axis,
            index0: f.index0,
            outline: quad.corners(),
            hidden: false,
            quad,
            k_range,
            layer,
            surface,
            clip: Some(f.clip),
        });
    }
    for (n, s) in state.slices.iter().enumerate().filter(|(_, s)| s.visible) {
        let Some((axis, index)) = s.axis_index(scene) else { continue };
        let quad = geom::axis_quad(grid, axis, index as usize);
        let nk = grid.shape[2].saturating_sub(1) as f64;
        out.push(Plane {
            owner: Owner::Slice(n),
            axis,
            index0: index,
            outline: quad.corners(),
            hidden: faces::slice_hidden_by_block(grid, cuts, camera, axis, index),
            quad,
            k_range: if axis == Axis::Z { [f64::from(index); 2] } else { [0.0, nk] },
            layer: s.layer,
            surface: false,
            clip: None,
        });
    }
    out
}

/// The plan of a view at a viewport (physical px): the [`planes`], their visible pieces
/// culled to the frustum (off-screen pieces dropped), each piece at its selected level.
/// With `crops`, plane and surface requests read only the chunks their view needs (with
/// hysteresis).
pub fn plan(
    scene: &SceneInfo,
    state: &ViewState,
    viewport: [u32; 2],
    crops: Option<&mut CropMemory>,
) -> Plan {
    let grid = &scene.grid;
    let planes = planes(scene, state);
    let mut pieces = Vec::new();
    let mut surface_piece = None;
    let mut block = None;
    let ctx = Ctx { scene, state, viewport };
    for pl in planes.iter().filter(|p| !p.hidden) {
        let ps = ctx.plane_pieces(pl);
        if !ps.is_empty() && pl.clip.is_some() {
            block = pl.clip;
        }
        if pl.surface {
            surface_piece = ps.into_iter().next();
        } else {
            pieces.extend(ps);
        }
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
        frame: state.frame(scene),
        kind: state.display.kind,
    };
    out.finish(scene, crops);
    out
}

fn clamp_k(grid: &NodeGrid, k: u32) -> u32 {
    k.min(grid.shape[2].saturating_sub(1) as u32)
}

struct Ctx<'a> {
    scene: &'a SceneInfo,
    state: &'a ViewState,
    viewport: [u32; 2],
}

impl Ctx<'_> {
    /// One piece per part the plane's quad crosses that is in view, each with its level
    /// chosen on its own corners and clamped to what the part stores.
    fn plane_pieces(&self, pl: &Plane) -> Vec<Piece> {
        let Plane { owner, axis, index0, quad, layer, surface, .. } = *pl;
        let [k_lo, k_hi] = pl.k_range;
        let corners = &pl.outline;
        let scene = self.scene;
        let grid = &scene.grid;
        let camera = &self.state.camera;
        let parts = scene.parts();
        let topo = scene.topography.as_deref();
        let z = |k: f64| grid.z_km(k);
        let zq =
            quad.corners().iter().fold([f64::MAX, f64::MIN], |a, c| [a[0].min(c.z), a[1].max(c.z)]);
        let index = index0.min(grid.shape[axis.index()].saturating_sub(1) as u32);
        let mut out: Vec<Piece> = Vec::new();
        // A horizontal plane (k_lo == k_hi) lies in exactly one part: the first whose
        // (top, bottom] holds it.
        let flat_owner =
            parts.iter().find(|p| k_lo > p.k_range[0] - 1e-9 && k_lo <= p.k_range[1] + 1e-9);
        for part in &parts {
            let g = &scene.grids[usize::from(part.grid)];
            // Level and visible box on the piece's corners (`None`: culled).
            let (a, b) = (part.k_range[0].max(k_lo), part.k_range[1].min(k_hi));
            let inside = if k_lo == k_hi { flat_owner == Some(part) } else { a < b };
            if !inside {
                continue;
            }
            let (zt, zb) = (z(a), z(b));
            let pc: Vec<DVec3> = corners
                .iter()
                .map(|c| DVec3::new(c.x, c.y, c.z.clamp(zb.min(zt), zb.max(zt))))
                .collect();
            let Some((px_km, view_xy)) = view::view_of(camera, self.viewport, &pc, topo) else {
                continue;
            };
            let level = view::level_for_pixel(px_km, camera.exaggeration(), axis, &g.levels);
            // The top face's surface dataset has every level; volume pieces only what
            // their part stores.
            let level = if surface { level } else { part.level_for(g, level) };
            // The quad cut to the part: a depth plane is whole in its one part; vertical
            // pieces meet on the parts' shared boundary depth.
            let piece_quad = if axis == Axis::Z {
                Some(quad)
            } else {
                let [zb, zt] = part.z_range_km(grid, zq[0], zq[1]);
                if zt - zb <= 1e-12 {
                    None
                } else if zb <= zq[0] && zt >= zq[1] {
                    Some(quad)
                } else {
                    Some(quad.clipped([[-1e30, -1e30, zb], [1e30, 1e30, zt]]))
                }
            };
            let Some(piece_quad) = piece_quad else { continue };
            // The one rule for the stored surface Vs: a depth plane at k = 0 of grid 0.
            let statics = if axis == Axis::Z && index == 0 && part.grid == 0 {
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
                level,
                request: None,
                fallback: DataKey {
                    grid: pgrid,
                    source: Source::Volume,
                    level: coarsest(scene, pgrid),
                    frame: self.state.frame(self.scene),
                },
                statics,
                outline: None,
                view_xy,
            });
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

/// The inside of a crop box (`true`) and up to four strips around it (`false`), in the
/// order [inside, −x, +x, −y, +y]; the whole quad, `true`, without a crop. Empty parts are
/// dropped.
pub(crate) fn split_quad(q: &Quad, crop: Option<Xy>) -> Vec<(Quad, bool)> {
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
        .map(|&([a, b], [c, d], fine)| (q.clipped([[a, c, -BIG], [b, d, BIG]]), fine))
        .filter(|(p, _)| p.edge_x.cross(p.edge_y).length() > 1e-12)
        .collect()
}

/// The crop box (km) of a cropped plane or surface request: between the first and last
/// node of the texture the store returns (`None`: uncropped, or not a plane).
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
    if (0..2).all(|a| !lateral(a) || (offset(a) == 0 && dims(a) >= lg.shape[a])) {
        return None;
    }
    // World Y ↔ i, world X ↔ j (`upload::tex_from_world`).
    let range = |a: usize| {
        let n0 = f64::from(offset(a));
        let n1 = n0 + dims(a).saturating_sub(1) as f64;
        [(lg.origin_m[a] + n0 * lg.h_m[a]) / 1000.0, (lg.origin_m[a] + n1 * lg.h_m[a]) / 1000.0]
    };
    let inf = [f64::NEG_INFINITY, f64::INFINITY];
    Some([if lateral(1) { range(1) } else { inf }, if lateral(0) { range(0) } else { inf }])
}

/// The index of the plane of `level_grid` nearest to the level-0 plane `axis` = `index0`
/// of `grid` (rounding as `plane_index`): the plane texture an axis slice at `index0`
/// uses at that level.
pub fn plane_index_at_level(
    grid: &NodeGrid,
    level_grid: &NodeGrid,
    axis: Axis,
    index0: usize,
) -> usize {
    let mut node = [0; 3];
    node[axis.index()] = index0;
    level_grid.plane_index(axis, grid.node_world_km(node).to_array()).unwrap_or(0)
}

/// The plane request of a piece at `level` (`None` at the grid's coarsest level): its
/// axis plane in its grid, the grid's plane nearest the scene plane.
fn plane_source(scene: &SceneInfo, p: &Piece, level: u8) -> Option<Source> {
    if level >= coarsest(scene, p.part.grid) {
        return None;
    }
    let g = &scene.grids[usize::from(p.part.grid)];
    let lg = g.flat_level(&scene.grid, level);
    let index = plane_index_at_level(&scene.grid, &lg, p.axis, p.index0 as usize) as u32;
    Some(Source::Plane { axis: p.axis, index, crop: None })
}

/// Flat z (km) of a slab's last layer and one cell of `level` lower: the blend band of
/// the slab bottom (slices.wgsl).
fn slab_z(scene: &SceneInfo, g: &GridInfo, level: u8) -> [f64; 2] {
    let grid = &scene.grid;
    let fk = g.levels.get(usize::from(level)).map_or(2, |l| l.factors[2]);
    let kl = (g.k_offset + g.level0_nk) as f64 - 1.0;
    let z = |k: f64| grid.z_km(k);
    [z(kl), z(kl + f64::from(fk.max(1)))]
}

/// The level-0 slab peak a piece draws by the wavefield's rule (`peak/mag_level0`,
/// partial in k like the slab's level-0 volume): a piece in its grid's slab at level 0 when
/// the grid's volume starts coarser (`None` otherwise: the grid's coarsest peak).
fn slab_peak(scene: &SceneInfo, p: &Piece) -> Option<DataKey> {
    let g = &scene.grids[usize::from(p.part.grid)];
    let source = Source::Static(StaticField::PeakMag);
    (p.part.slab && p.level == 0 && g.volume_finest_level > 0 && g.level0_nk > 0)
        .then_some(DataKey { grid: p.part.grid, source, level: 0, frame: 0 })
}

impl Plan {
    /// Requests, crops, volumes and statics from the pieces' geometry, parts and levels.
    fn finish(&mut self, scene: &SceneInfo, crops: Option<&mut CropMemory>) {
        let frame = self.frame;
        for p in &mut self.pieces {
            p.request = if p.surface {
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

        let mut grids: Vec<u8> = vec![0];
        for p in &self.pieces {
            if !grids.contains(&p.fallback.grid) {
                grids.push(p.fallback.grid);
            }
        }
        grids.sort();
        self.volumes = grids
            .iter()
            .map(|&g| DataKey { grid: g, source: Source::Volume, level: coarsest(scene, g), frame })
            .collect();
        let vs_layer =
            |p: &&Piece| matches!(p.layer, SliceLayer::Vs | SliceLayer::WaveOverVs { .. });
        let mut fields = Vec::new();
        if self.pieces.iter().any(|p| vs_layer(&p)) {
            fields.push(StaticField::Vs);
        }
        // A piece showing Vs at the uncut top of grid 0 draws the stored full-resolution
        // surface Vs.
        if self.pieces.iter().filter(vs_layer).any(|p| p.statics == Statics::SurfaceVs) {
            fields.push(StaticField::SurfaceVs);
        }
        if self.kind == DisplayKind::PeakMag {
            fields.push(StaticField::PeakMag);
        }
        self.statics = Vec::new();
        for s in fields {
            for v in &self.volumes {
                if v.grid == 0 || s != StaticField::SurfaceVs {
                    let source = Source::Static(s);
                    self.statics.push(DataKey { grid: v.grid, source, level: v.level, frame: 0 });
                }
            }
        }
        // The peak follows the wavefield's level rule: a grid whose slab has a piece at
        // level 0 also requests its level-0 slab peak (after the coarse one, the fallback).
        if self.kind == DisplayKind::PeakMag {
            for k in self.pieces.iter().filter_map(|p| slab_peak(scene, p)) {
                if !self.statics.contains(&k) {
                    self.statics.push(k);
                }
            }
        }
    }

    /// Crops per crop identity (owner, grid, level, uncropped source), over the union of
    /// the visible boxes of the pieces sharing it (one decode for a plane's pieces); a crop
    /// is kept while it holds what the view needs, else it is the needed chunks plus one
    /// chunk of margin.
    fn apply_crops(&mut self, scene: &SceneInfo, mem: &mut CropMemory) {
        type Id = (Owner, u8, u8, Source);
        let mut ids: Vec<(Id, Option<Xy>)> = Vec::new();
        for p in &self.pieces {
            let Some(k) = p.request else { continue };
            let id = (p.owner, k.grid, k.level, k.source.with_crop(None));
            match ids.iter_mut().find(|e| e.0 == id) {
                Some(e) => e.1 = view::union_xy(e.1, p.view_xy),
                None => ids.push((id, p.view_xy)),
            }
        }
        let mut next = HashMap::new();
        for (id, xy) in ids {
            let (_, grid, level, source) = id;
            let need = view::crop_for(scene, &mem.chunks, source, grid, level, xy, 0);
            let c = match mem.prev.get(&id) {
                // A whole plane gives way to a crop (playback then decodes less); a crop
                // is kept while it holds what the view needs.
                Some(&Some(old)) if view::contains(Some(old), need) => Some(old),
                _ => view::crop_for(scene, &mem.chunks, source, grid, level, xy, 1),
            };
            next.insert(id, c);
        }
        for p in &mut self.pieces {
            if let Some(k) = &mut p.request
                && let Some(&c) = next.get(&(p.owner, k.grid, k.level, k.source.with_crop(None)))
            {
                k.source = k.source.with_crop(c);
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

    /// The same plan at another frame (playback advanced after planning).
    pub(crate) fn at_frame(&self, frame: u32) -> Plan {
        let mut p = self.clone();
        let at = |k: &mut DataKey| k.frame = frame;
        p.volumes.iter_mut().for_each(at);
        for pc in &mut p.pieces {
            pc.request.iter_mut().for_each(at);
            at(&mut pc.fallback);
        }
        p.frame = frame;
        p
    }

    /// Each piece one level coarser (decode budget), within what its part allows.
    pub fn coarsened(&self, scene: &SceneInfo, crops: Option<&mut CropMemory>) -> Plan {
        self.with_levels(
            scene,
            &|pc| {
                let g = &scene.grids[usize::from(pc.part.grid)];
                let level = (pc.level + 1).min(g.levels.len().saturating_sub(1) as u8);
                if pc.surface { level } else { pc.part.level_for(g, level) }
            },
            crops,
        )
    }

    /// The plan with each piece at `level(piece)` (taken as given), its requests and crops
    /// redone.
    pub fn with_levels(
        &self,
        scene: &SceneInfo,
        level: &dyn Fn(&Piece) -> u8,
        crops: Option<&mut CropMemory>,
    ) -> Plan {
        let mut p = self.clone();
        for pc in &mut p.pieces {
            pc.level = level(pc);
        }
        p.finish(scene, crops);
        p
    }

    /// The draw list given what is resident (the renderer applies no rules of its own):
    /// - each piece samples the finest resident texture of its plane that its part allows
    ///   (any of the plane's requests in its grid: while finer data arrives, a coarser
    ///   plane already resident is drawn), else its grid's coarsest volume (`None` if that
    ///   is not resident either);
    /// - a cropped texture splits its piece into the inside quad plus up to four strips on
    ///   the coarsest volume ([inside, −x, +x, −y, +y]);
    /// - across a slab's bottom (vertical pieces), the slab's level-0 texture and the rest
    ///   part's texture (or volume) blend when both are resident;
    /// - a depth plane at k = 0 of grid 0 samples the stored surface Vs when resident.
    pub fn resolve(&self, scene: &SceneInfo, resident: &dyn Fn(&DataKey) -> bool) -> DrawList {
        let parts = scene.parts();
        let pick = |owner: Owner, part: &Part| {
            let g = &scene.grids[usize::from(part.grid)];
            (self.pieces.iter())
                .filter(|q| q.owner == owner && !q.surface && q.part.grid == part.grid)
                .filter_map(|q| q.request)
                .filter(|k| part.allows(g, k.level) && resident(k))
                .min_by_key(|k| k.level)
        };
        let stat = |grid: u8, f: StaticField| {
            self.statics.iter().find(|k| k.grid == grid && k.source == Source::Static(f)).copied()
        };
        let group = |grid: u8| GroupStatics {
            grid,
            vs: stat(grid, StaticField::Vs),
            peak: stat(grid, StaticField::PeakMag),
        };
        let mut pieces = Vec::with_capacity(self.pieces.len());
        for p in &self.pieces {
            let fb = Some(p.fallback).filter(|k| resident(k));
            let own =
                if p.surface { p.request.filter(|k| resident(k)) } else { pick(p.owner, &p.part) };
            let primary = own.or(fb);
            let g = &scene.grids[usize::from(p.part.grid)];
            let mut blend = None;
            if p.axis != Axis::Z && !p.surface && g.has_slab() {
                let part =
                    |slab: bool| parts.iter().find(|q| q.grid == p.part.grid && q.slab == slab);
                let s0 = part(true).and_then(|q| pick(p.owner, q)).filter(|k| k.level == 0);
                let r1 = part(false).and_then(|q| pick(p.owner, q)).or(fb);
                if let (Some(s0), Some(r1)) = (s0, r1)
                    && r1.level > 0
                {
                    let zz = slab_z(scene, g, r1.level);
                    // The other piece's texture is the secondary one.
                    blend = Some(if p.part.slab { (r1, zz, true) } else { (s0, zz, false) });
                }
            }
            let crop = view::intersect_xy(
                own.and_then(|k| crop_box(scene, &k)),
                blend.and_then(|b| crop_box(scene, &b.0)),
            );
            let mut statics = match p.statics {
                Statics::SurfaceVs => match stat(0, StaticField::SurfaceVs).filter(|k| resident(k))
                {
                    Some(vs) => GroupStatics { vs: Some(vs), ..group(0) },
                    None => group(0),
                },
                Statics::Grid(g) => group(g),
            };
            if self.kind == DisplayKind::PeakMag {
                // A slab piece at level 0 draws the level-0 slab peak once resident (the
                // coarse peak meanwhile); across the slab bottom the two blend as the wave
                // planes do, the blend partner then being a peak static.
                if let Some(k) = slab_peak(scene, p).filter(|k| resident(k)) {
                    statics.peak = Some(k);
                }
                blend = None;
                if p.axis != Axis::Z && !p.surface && g.has_slab() {
                    let s0 = (self.pieces.iter())
                        .filter(|q| q.owner == p.owner && q.part.grid == p.part.grid)
                        .find_map(|q| slab_peak(scene, q))
                        .filter(|k| resident(k));
                    let r1 = stat(p.part.grid, StaticField::PeakMag).filter(|k| resident(k));
                    if let (Some(s0), Some(r1)) = (s0, r1)
                        && r1.level > 0
                    {
                        let zz = slab_z(scene, g, r1.level);
                        blend = Some(if p.part.slab { (r1, zz, true) } else { (s0, zz, false) });
                    }
                }
            }
            for (n, (quad, fine)) in split_quad(&p.quad, crop).into_iter().enumerate() {
                pieces.push(DrawPiece {
                    axis: p.axis,
                    quad,
                    layer: p.layer,
                    surface: p.surface,
                    statics,
                    tex: if fine { primary } else { fb },
                    // A peak blend partner is a whole static, valid on every strip.
                    blend: if fine || self.kind == DisplayKind::PeakMag { blend } else { None },
                    outline: if n == 0 { p.outline } else { None },
                });
            }
        }
        DrawList { pieces, base: group(0) }
    }
}
