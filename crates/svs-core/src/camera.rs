//! Orbit camera, view/projection matrices and rays, in f64 (DESIGN.md §12.1, §15.7).
//!
//! The same matrices drive the shader (cast to f32) and CPU picking (f64). Vertical
//! exaggeration scales world Z in the view only; it never changes API positions, and
//! picking undoes it before snapping (§13.4).

use glam::{DMat4, DVec3, DVec4};
use serde::{Deserialize, Serialize};

/// The session camera (§12.1). Lives here rather than in svs-session because the camera
/// maths below needs it and svs-core cannot depend on the session; svs-session re-exports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Camera {
    /// Orbit centre, world km.
    pub target_km: [f64; 3],
    /// Eye azimuth from the target, degrees clockwise from world +Y.
    pub yaw_deg: f64,
    /// Eye elevation, degrees, −89..=89.
    pub pitch_deg: f64,
    /// Eye distance from the target, km.
    pub distance_km: f64,
    /// Projection.
    pub projection: Projection,
    /// View-only vertical exaggeration (default 1).
    pub vertical_exaggeration: f64,
}

/// R0 default: eye azimuth from the south-west (§12.1 "from the south-west").
pub const DEFAULT_YAW_DEG: f64 = 225.0;
/// Default pitch (§12.1).
pub const DEFAULT_PITCH_DEG: f64 = 35.0;
/// R0 default: eye distance with no scene (`ViewState::initial` frames the domain).
pub const DEFAULT_DISTANCE_KM: f64 = 50.0;
/// R0 default: perspective vertical field of view (design silent).
pub const DEFAULT_FOV_Y_DEG: f64 = 30.0;
/// Default vertical exaggeration (§12.1).
pub const DEFAULT_VERTICAL_EXAGGERATION: f64 = 1.0;

impl Default for Camera {
    /// R0: the design gives the initial camera only relative to the domain ("framing the
    /// domain from the south-west at pitch 35°", computed by `ViewState::initial`). With no
    /// scene: target at the origin and the `DEFAULT_*` constants above.
    fn default() -> Self {
        Camera {
            target_km: [0.0, 0.0, 0.0],
            yaw_deg: DEFAULT_YAW_DEG,
            pitch_deg: DEFAULT_PITCH_DEG,
            distance_km: DEFAULT_DISTANCE_KM,
            projection: Projection::default(),
            vertical_exaggeration: DEFAULT_VERTICAL_EXAGGERATION,
        }
    }
}

/// Camera projection (§12.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Projection {
    /// Perspective with a vertical field of view.
    Perspective {
        /// Vertical field of view, degrees.
        fov_y_deg: f64,
    },
    /// Orthographic with a fixed view height.
    Orthographic {
        /// Height of the view, km.
        height_km: f64,
    },
}

impl Default for Projection {
    /// R0: [`DEFAULT_FOV_Y_DEG`] (design silent).
    fn default() -> Self {
        Projection::Perspective { fov_y_deg: DEFAULT_FOV_Y_DEG }
    }
}

/// A ray in world km (direction need not be normalised).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Origin, world km.
    pub origin_km: DVec3,
    /// Direction.
    pub dir: DVec3,
}

/// View and projection matrices of a camera for a viewport (f64; the shader gets f32).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraMatrices {
    /// World (km, exaggerated Z) to view.
    pub view: DMat4,
    /// View to clip (wgpu depth range 0..1).
    pub proj: DMat4,
    /// `proj * view`.
    pub view_proj: DMat4,
    /// Eye position, world km (exaggerated frame; [`Camera::eye_km`] is the true one).
    pub eye_km: DVec3,
}

/// R4: perspective near plane as a fraction of `distance_km` (design silent). Together
/// with [`FAR_FACTOR`] and [`MIN_FAR_KM`] this keeps Depth32Float resolution below a few
/// metres anywhere in a framed domain.
pub const NEAR_FRACTION: f64 = 0.01;
/// R4: the far plane is `max(FAR_FACTOR · distance_km, MIN_FAR_KM)` (perspective), and the
/// orthographic depth range is ± that around the eye.
pub const FAR_FACTOR: f64 = 100.0;
/// R4: smallest far plane (km), so a camera zoomed close in still sees across the domain.
pub const MIN_FAR_KM: f64 = 2000.0;

/// R4 pixel convention (design silent), used by [`Camera::project`] and
/// [`Camera::ray_through_pixel`] alike: x right, y down, in physical pixels, with **integer
/// values at pixel centres** (the centre of the top-left pixel is (0, 0); pixel (i, j)
/// covers [i − ½, i + ½) × [j − ½, j + ½)). So `floor(project(p) + 0.5)` is the pixel a
/// point lands on, and `ray_through_pixel([i, j])` passes through that pixel's centre.
///
/// Vertical exaggeration `e` acts on world Z in the view only: the camera orbits its target
/// in the *exaggerated frame* (X, Y, e·Z). [`CameraMatrices`] work in that frame; every
/// other method takes and returns true world km.
impl Camera {
    /// The exaggeration factor actually used: `vertical_exaggeration` if positive and
    /// finite, else 1.
    pub fn exaggeration(&self) -> f64 {
        let e = self.vertical_exaggeration;
        if e.is_finite() && e > 0.0 { e } else { 1.0 }
    }

    /// Unit vector from the target towards the eye (exaggerated frame):
    /// (sin yaw cos pitch, cos yaw cos pitch, sin pitch).
    fn to_eye(&self) -> DVec3 {
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        let (sp, cp) = self.pitch_deg.to_radians().sin_cos();
        DVec3::new(sy * cp, cy * cp, sp)
    }

    /// Camera basis (right, up, forward) in the exaggerated frame. `right` is horizontal,
    /// (−cos yaw, sin yaw, 0), so the basis stays defined at pitch ±90° (a top-down view
    /// with yaw 180° has east to the right and north up).
    pub fn basis(&self) -> (DVec3, DVec3, DVec3) {
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        let forward = -self.to_eye();
        let right = DVec3::new(-cy, sy, 0.0);
        let up = right.cross(forward);
        (right, up, forward)
    }

    fn target_exaggerated(&self) -> DVec3 {
        let [x, y, z] = self.target_km;
        DVec3::new(x, y, z * self.exaggeration())
    }

    fn eye_exaggerated(&self) -> DVec3 {
        self.target_exaggerated() + self.distance_km * self.to_eye()
    }

    /// Eye position in true world km (exaggeration undone). For a perspective camera this
    /// is the origin of every pick ray.
    pub fn eye_km(&self) -> DVec3 {
        let e = self.eye_exaggerated();
        DVec3::new(e.x, e.y, e.z / self.exaggeration())
    }

    /// (near, far) of the projection in view-space distance along `forward` (km).
    /// Perspective: (0.01 d, max(100 d, 2000 km)); orthographic: symmetric about the eye.
    pub fn clip_planes(&self) -> (f64, f64) {
        let d = self.distance_km.abs().max(1e-9);
        let far = (FAR_FACTOR * d).max(MIN_FAR_KM);
        match self.projection {
            Projection::Perspective { .. } => (NEAR_FRACTION * d, far),
            Projection::Orthographic { .. } => (-far, far),
        }
    }

    /// Half the view's (width, height) at unit distance (perspective: tan(fov/2)·(aspect,
    /// 1)) or in km (orthographic: height/2·(aspect, 1)).
    fn half_extent(&self, size: [u32; 2]) -> (f64, f64) {
        let aspect = f64::from(size[0].max(1)) / f64::from(size[1].max(1));
        let half_h = match self.projection {
            Projection::Perspective { fov_y_deg } => (0.5 * fov_y_deg.to_radians()).tan(),
            Projection::Orthographic { height_km } => 0.5 * height_km,
        };
        (aspect * half_h, half_h)
    }

    /// Matrices for a viewport of `size` physical pixels (right-handed view looking down
    /// −z; clip depth 0..1 as wgpu expects). Input points are in the exaggerated frame.
    pub fn matrices(&self, size: [u32; 2]) -> CameraMatrices {
        let (r, u, f) = self.basis();
        let eye = self.eye_exaggerated();
        let view = DMat4::from_cols(
            DVec4::new(r.x, u.x, -f.x, 0.0),
            DVec4::new(r.y, u.y, -f.y, 0.0),
            DVec4::new(r.z, u.z, -f.z, 0.0),
            DVec4::new(-r.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        );
        let (near, far) = self.clip_planes();
        let (hw, hh) = self.half_extent(size);
        let proj = match self.projection {
            Projection::Perspective { .. } => {
                // x_c = x/hw, y_c = y/hh, z_c = (far z + near far)/(near − far), w_c = −z.
                let a = far / (near - far);
                let b = near * far / (near - far);
                DMat4::from_cols(
                    DVec4::new(1.0 / hw, 0.0, 0.0, 0.0),
                    DVec4::new(0.0, 1.0 / hh, 0.0, 0.0),
                    DVec4::new(0.0, 0.0, a, -1.0),
                    DVec4::new(0.0, 0.0, b, 0.0),
                )
            }
            Projection::Orthographic { .. } => {
                // z_c = (z + near)/(near − far): −near → 0, −far → 1.
                let a = 1.0 / (near - far);
                DMat4::from_cols(
                    DVec4::new(1.0 / hw, 0.0, 0.0, 0.0),
                    DVec4::new(0.0, 1.0 / hh, 0.0, 0.0),
                    DVec4::new(0.0, 0.0, a, 0.0),
                    DVec4::new(0.0, 0.0, near * a, 1.0),
                )
            }
        };
        CameraMatrices { view, proj, view_proj: proj * view, eye_km: eye }
    }

    /// The ray through the centre of pixel `px` (x right, y down, origin top-left), in
    /// world km with vertical exaggeration undone. Integer `px` are pixel centres (see the
    /// pixel convention above). Perspective rays start at the eye; orthographic rays start
    /// on the near plane and run along the view direction. The direction is not unit
    /// length once exaggeration is undone.
    pub fn ray_through_pixel(&self, size: [u32; 2], px: [f64; 2]) -> Ray {
        let (r, u, f) = self.basis();
        let w = f64::from(size[0].max(1));
        let h = f64::from(size[1].max(1));
        let nx = 2.0 * (px[0] + 0.5) / w - 1.0;
        let ny = 1.0 - 2.0 * (px[1] + 0.5) / h;
        let (hw, hh) = self.half_extent(size);
        let eye = self.eye_exaggerated();
        let (origin, dir) = match self.projection {
            Projection::Perspective { .. } => (eye, r * (nx * hw) + u * (ny * hh) + f),
            Projection::Orthographic { .. } => {
                let (near, _) = self.clip_planes();
                (eye + r * (nx * hw) + u * (ny * hh) + f * near, f)
            }
        };
        let e = self.exaggeration();
        Ray {
            origin_km: DVec3::new(origin.x, origin.y, origin.z / e),
            dir: DVec3::new(dir.x, dir.y, dir.z / e),
        }
    }

    /// Pixel position of a world point (true km), and whether it is in front of the camera
    /// (between the clip planes) and inside the viewport (`GET /project`, §13.2). Same
    /// pixel convention as [`Self::ray_through_pixel`].
    pub fn project(&self, size: [u32; 2], world_km: [f64; 3]) -> ([f64; 2], bool) {
        let m = self.matrices(size);
        let [x, y, z] = world_km;
        let clip = m.view_proj * DVec4::new(x, y, z * self.exaggeration(), 1.0);
        let w = f64::from(size[0].max(1));
        let h = f64::from(size[1].max(1));
        let ndc = clip.truncate() / clip.w;
        let px = [(ndc.x + 1.0) * 0.5 * w - 0.5, (1.0 - ndc.y) * 0.5 * h - 0.5];
        let in_front = clip.w > 0.0 && (0.0..=1.0).contains(&ndc.z);
        let inside = (-0.5..w - 0.5).contains(&px[0]) && (-0.5..h - 0.5).contains(&px[1]);
        (px, in_front && inside)
    }
}
