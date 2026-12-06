//! The block view's visible faces: which of the six faces of the cut
//! block point at the camera, their quads, and whether a free slice is hidden inside it.
//!
//! World axes (§3): X east = j, Y north = i, Z up = −k. All positions are true world km;
//! the front-facing test is sign-only, so vertical exaggeration (a positive scale of Z)
//! does not change it.

use crate::camera::{Camera, Projection};
use crate::state::CutSide;
use glam::DVec3;
use svs_store::{Axis, NodeGrid};

/// A face is front-facing when (eye − p)·n exceeds this (km), or for orthographic
/// views when −forward·n exceeds it, so a face seen exactly edge-on (map view, pitch 90°,
/// where cos 90° rounds to 6e-17) is not drawn.
pub(crate) const FRONT_EPS: f64 = 1e-9;

/// One of the six block faces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Face {
    /// i = lo (outward −Y, south).
    ILo,
    /// i = hi (outward +Y, north).
    IHi,
    /// j = lo (outward −X, west).
    JLo,
    /// j = hi (outward +X, east).
    JHi,
    /// k = lo, the top (outward +Z).
    Top,
    /// k = hi, the bottom (outward −Z).
    Bottom,
}

impl Face {
    /// All faces.
    pub const ALL: [Face; 6] =
        [Face::ILo, Face::IHi, Face::JLo, Face::JHi, Face::Top, Face::Bottom];

    /// The face's normal axis.
    pub fn axis(self) -> Axis {
        match self {
            Face::ILo | Face::IHi => Axis::X,
            Face::JLo | Face::JHi => Axis::Y,
            Face::Top | Face::Bottom => Axis::Z,
        }
    }

    /// Whether the face sits at the high end of its axis.
    pub fn is_hi(self) -> bool {
        matches!(self, Face::IHi | Face::JHi | Face::Bottom)
    }

    /// Short name (`Status.frame_stats.levels`).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Face::ILo => "i_lo",
            Face::IHi => "i_hi",
            Face::JLo => "j_lo",
            Face::JHi => "j_hi",
            Face::Top => "top",
            Face::Bottom => "bottom",
        }
    }

    /// Name in the GUI ("north face", ...; grid directions).
    pub fn label(self) -> &'static str {
        match self {
            Face::ILo => "south face",
            Face::IHi => "north face",
            Face::JLo => "west face",
            Face::JHi => "east face",
            Face::Top => "top face",
            Face::Bottom => "bottom face",
        }
    }

    /// The `set_cut` axis and side that move this face.
    pub fn cut(self) -> (Axis, CutSide) {
        (self.axis(), if self.is_hi() { CutSide::Hi } else { CutSide::Lo })
    }

    /// Outward unit normal (world).
    pub fn outward_normal(self) -> DVec3 {
        match self {
            Face::ILo => DVec3::NEG_Y,
            Face::IHi => DVec3::Y,
            Face::JLo => DVec3::NEG_X,
            Face::JHi => DVec3::X,
            Face::Top => DVec3::Z,
            Face::Bottom => DVec3::NEG_Z,
        }
    }
}

/// The cut block: clamped level-0 index ranges and the world box of their nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BlockBox {
    /// `[lo, hi]` per `[i, j, k]`.
    pub(crate) cuts: [[u32; 2]; 3],
    /// World min corner (km).
    pub(crate) lo_km: DVec3,
    /// World max corner (km).
    pub(crate) hi_km: DVec3,
}

impl BlockBox {
    /// The block of level-0 cut indices `cuts` (`[lo, hi]` along `[i, j, k]`, clamped here)
    /// on `grid`. The box runs between node positions (not the cell box), so the faces
    /// close exactly.
    pub(crate) fn of(grid: &NodeGrid, cuts: [[u32; 2]; 3]) -> BlockBox {
        let cuts = [0, 1, 2].map(|a| {
            let hi = cuts[a][1].min(grid.shape[a].saturating_sub(1) as u32);
            [cuts[a][0].min(hi), hi]
        });
        let a = grid.node_world_km(cuts.map(|c| c[0] as usize));
        let b = grid.node_world_km(cuts.map(|c| c[1] as usize));
        BlockBox { cuts, lo_km: a.min(b), hi_km: a.max(b) }
    }

    /// Whether a point is strictly inside the box.
    pub(crate) fn contains(&self, p: DVec3) -> bool {
        p.cmpgt(self.lo_km).all() && p.cmplt(self.hi_km).all()
    }

    /// Whether the block covers the whole grid along `[i, j, k]` axis `a`.
    pub(crate) fn full_along(&self, a: usize, shape: [usize; 3]) -> bool {
        self.cuts[a][0] == 0 && self.cuts[a][1] as usize + 1 >= shape[a]
    }
}

/// A visible block face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FacePlane {
    /// Which face.
    pub face: Face,
    /// Level-0 index along the face's axis.
    pub index0: u32,
    /// The face rectangle (world km), corner order around the edge.
    pub corners: [DVec3; 4],
    /// The block box as a draw clip (`[lo, hi]` world km).
    pub clip: [[f64; 3]; 2],
}

/// The faces of the cut block whose outward normal points at the camera (at most three),
/// in [`Face::ALL`] order. None when the eye is inside the block.
pub fn visible_faces(grid: &NodeGrid, cuts: [[u32; 2]; 3], camera: &Camera) -> Vec<FacePlane> {
    let b = BlockBox::of(grid, cuts);
    let eye = camera.eye_km();
    let (_, _, forward) = camera.basis();
    let ortho = matches!(camera.projection, Projection::Orthographic { .. });
    let (lo, hi) = (b.lo_km, b.hi_km);
    Face::ALL
        .into_iter()
        .filter_map(|face| {
            let n = face.outward_normal();
            let p = if n.x + n.y + n.z > 0.0 { hi } else { lo };
            let facing = if ortho { -forward.dot(n) } else { (eye - p).dot(n) };
            if facing <= FRONT_EPS {
                return None;
            }
            let a = face.axis().index();
            let index0 = b.cuts[a][usize::from(face.is_hi())];
            Some(FacePlane {
                face,
                index0,
                corners: face_corners(face, lo, hi),
                clip: [lo, hi].map(|v| v.to_array()),
            })
        })
        .collect()
}

/// The rectangle of `face` on the box `[lo, hi]`.
fn face_corners(face: Face, lo: DVec3, hi: DVec3) -> [DVec3; 4] {
    let n = face.outward_normal();
    let c = (0..3).find(|&c| n[c] != 0.0).unwrap_or(2);
    let free: Vec<usize> = (0..3).filter(|&k| k != c).collect();
    let corner = |s: bool, t: bool| {
        let mut p = lo;
        p[c] = if n[c] > 0.0 { hi[c] } else { lo[c] };
        p[free[0]] = if s { hi[free[0]] } else { lo[free[0]] };
        p[free[1]] = if t { hi[free[1]] } else { lo[free[1]] };
        p
    };
    [corner(false, false), corner(true, false), corner(true, true), corner(false, true)]
}

/// Whether a free slice lies entirely inside the closed block, so the opaque faces hide it
/// from a camera outside (never requested).
pub fn slice_hidden_by_block(
    grid: &NodeGrid,
    cuts: [[u32; 2]; 3],
    camera: &Camera,
    axis: Axis,
    index: u32,
) -> bool {
    let b = BlockBox::of(grid, cuts);
    let ortho = matches!(camera.projection, Projection::Orthographic { .. });
    if !ortho && b.contains(camera.eye_km()) {
        return false;
    }
    let a = axis.index();
    let index = index.min(grid.shape[a].saturating_sub(1) as u32);
    (b.cuts[a][0]..=b.cuts[a][1]).contains(&index)
        && (0..3).filter(|&c| c != a).all(|c| b.full_along(c, grid.shape))
}
