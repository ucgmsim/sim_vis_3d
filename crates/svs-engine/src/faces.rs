//! The block view's visible faces (DESIGN.md §27.8): which of the six faces of the cut
//! block point at the camera, their quads, and whether a free slice is hidden inside it.
//!
//! World axes (§3): X east = j, Y north = i, Z up = −k. All positions are true world km;
//! the front-facing test is sign-only, so vertical exaggeration (a positive scale of Z)
//! does not change it.

use glam::DVec3;
use svs_core::{Axis, Camera, NodeGrid, Projection};
use svs_session::{BlockState, Orientation};

/// Render ids of block faces: `FACE_ID_BASE + face index` (free slices keep their own ids,
/// which the reducer hands out from 1).
pub const FACE_ID_BASE: u32 = 0xFFFF_FF00;

/// R5: a face is front-facing when (eye − p)·n exceeds this (km), or for orthographic
/// views when −forward·n exceeds it, so a face seen exactly edge-on (map view, pitch 90°,
/// where cos 90° rounds to 6e-17) is not drawn.
pub const FRONT_EPS: f64 = 1e-9;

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
    pub fn name(self) -> &'static str {
        match self {
            Face::ILo => "i_lo",
            Face::IHi => "i_hi",
            Face::JLo => "j_lo",
            Face::JHi => "j_hi",
            Face::Top => "top",
            Face::Bottom => "bottom",
        }
    }

    /// The id the face is drawn under.
    pub fn render_id(self) -> u32 {
        FACE_ID_BASE + self as u32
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
pub struct BlockBox {
    /// `[lo, hi]` per `[i, j, k]`.
    pub cuts: [[u32; 2]; 3],
    /// World min corner (km).
    pub lo_km: DVec3,
    /// World max corner (km).
    pub hi_km: DVec3,
}

impl BlockBox {
    /// The block of `block` on `grid`. R5: the box runs between node positions (not the
    /// cell box), so the faces close exactly.
    pub fn of(grid: &NodeGrid, block: &BlockState) -> BlockBox {
        let cuts = block.clamped(grid.shape);
        let a = grid.node_world_km(cuts.map(|c| c[0] as usize));
        let b = grid.node_world_km(cuts.map(|c| c[1] as usize));
        BlockBox { cuts, lo_km: a.min(b), hi_km: a.max(b) }
    }

    /// Whether a point is strictly inside the box.
    pub fn contains(&self, p: DVec3) -> bool {
        p.cmpgt(self.lo_km).all() && p.cmplt(self.hi_km).all()
    }

    /// Whether the block covers the whole grid along `[i, j, k]` axis `a`.
    pub fn full_along(&self, a: usize, shape: [usize; 3]) -> bool {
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
pub fn visible_faces(grid: &NodeGrid, block: &BlockState, camera: &Camera) -> Vec<FacePlane> {
    let b = BlockBox::of(grid, block);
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
    // The face lies at the box's extreme along n.
    let at = |v: f64, l: f64, h: f64| {
        if v > 0.0 {
            h
        } else if v < 0.0 {
            l
        } else {
            f64::NAN
        }
    };
    let fixed = DVec3::new(at(n.x, lo.x, hi.x), at(n.y, lo.y, hi.y), at(n.z, lo.z, hi.z));
    let pick = |u: [bool; 3]| {
        DVec3::new(
            if fixed.x.is_nan() { if u[0] { hi.x } else { lo.x } } else { fixed.x },
            if fixed.y.is_nan() { if u[1] { hi.y } else { lo.y } } else { fixed.y },
            if fixed.z.is_nan() { if u[2] { hi.z } else { lo.z } } else { fixed.z },
        )
    };
    // Two free axes: walk (0,0) → (1,0) → (1,1) → (0,1) over them.
    let free: Vec<usize> = (0..3).filter(|&c| n[c] == 0.0).collect();
    let corner = |s: bool, t: bool| {
        let mut u = [false; 3];
        u[free[0]] = s;
        u[free[1]] = t;
        pick(u)
    };
    [corner(false, false), corner(true, false), corner(true, true), corner(false, true)]
}

/// Whether a free slice lies entirely inside the closed block, so the opaque faces hide it
/// from a camera outside (§27.8: never requested). Oblique slices are never hidden (R5).
pub fn slice_hidden_by_block(
    grid: &NodeGrid,
    block: &BlockState,
    camera: &Camera,
    orientation: &Orientation,
) -> bool {
    let b = BlockBox::of(grid, block);
    let ortho = matches!(camera.projection, Projection::Orthographic { .. });
    if !ortho && b.contains(camera.eye_km()) {
        return false;
    }
    let (a, index) = match *orientation {
        Orientation::EastWest { i } => (0, i),
        Orientation::NorthSouth { j } => (1, j),
        Orientation::Depth { k } => (2, k),
        Orientation::Oblique { .. } => return false,
    };
    let index = index.min(grid.shape[a].saturating_sub(1) as u32);
    (b.cuts[a][0]..=b.cuts[a][1]).contains(&index)
        && (0..3).filter(|&c| c != a).all(|c| b.full_along(c, grid.shape))
}
