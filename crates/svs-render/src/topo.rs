//! WP-TOPO: drawing a curvilinear store's relief.
//!
//! Every slice, face and the free surface becomes a height-field mesh (`slices.wgsl`
//! generates the vertices from `vertex_index` and displaces them by
//! [`svs_core::Topography`]'s model from an elevation texture and a layer-profile
//! texture); texture coordinates are still taken from the flat index-space position, so
//! the wavefield and Vs drape unchanged. Lines, markers and the rupture are displaced on
//! the CPU with the same model.
//!
//! TOPO: one mesh lattice per draw, not per face. Every axis-aligned quad is cut into
//! `ceil(extent / (h·step))` cells per world axis, where `step` (a power of two, level-0
//! cells) is the smallest that keeps the larger horizontal side ≤ [`MAX_SEGMENTS`]; the
//! lattice coordinates are exact at the ends and run min → max on every face, so faces
//! that share an edge (the top face and a side face) compute bit-identical vertices
//! there and meet with no cracks. This replaces the brief's "face's selected level of
//! detail": the elevation grid is small (401 × 451 on RCH), so level-0 resolution capped at
//! 512 per side costs < 2 M vertices a frame, and per-face resolutions would crack.
//!
//! WP-TOPO2: the step is also chosen per frame from the screen ([`TopoGpu::step_for_view`]:
//! cells of 2–4 px at the nearest point of the displaced domain box), still one lattice
//! for every face of the frame.

use crate::{GpuContext, geom};
use glam::DVec3;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use svs_core::{Axis, Camera, NodeGrid, Projection, Sw4Georef, Topography};
use wgpu::util::DeviceExt;

/// Mesh cap per side (segments).
pub const MAX_SEGMENTS: u32 = 512;
/// WP-TOPO2: target screen size of a horizontal mesh cell (pixels): cells are kept at
/// most this big, so the mesh is never finer than one vertex per two pixels by more than
/// a factor of two.
pub const MESH_PX_PER_CELL: f64 = 4.0;
/// Vertical segments cap (vertical faces follow the layer profile).
pub const MAX_VERTICAL_SEGMENTS: u32 = 256;

/// Shader flags (`slices.wgsl` `TOPO_*`).
pub(crate) const FLAG_ON: u32 = 1;
pub(crate) const FLAG_SHADE: u32 = 2;
pub(crate) const FLAG_LATTICE: u32 = 4;
pub(crate) const FLAG_FLIP_U: u32 = 8;
pub(crate) const FLAG_FLIP_V: u32 = 16;

/// The relief on the GPU.
pub(crate) struct TopoGpu {
    pub topo: Arc<Topography>,
    /// R32Float 2D texture (x = j, y = i) of level [`Self::level`], the only one sampled.
    pub elevation: wgpu::TextureView,
    /// R32Float nk × 2: d(k), w(k).
    pub profile: wgpu::TextureView,
    /// Light direction (world, unit).
    pub light: DVec3,
    /// Mesh step (level-0 cells, power of two) and the elevation level it samples.
    pub step: u32,
    pub level: usize,
    /// WP-TOPO2: the horizontal mesh step of the frame being drawn (a power of two ≥
    /// `step`), from the screen: see [`TopoGpu::set_frame_step`].
    pub frame_step: AtomicU32,
    /// The displaced node grid's bounding box (true km).
    pub bounds: (DVec3, DVec3),
}

fn r32_texture(
    gpu: &GpuContext,
    label: &str,
    w: usize,
    h: usize,
    data: &[f32],
) -> wgpu::TextureView {
    gpu.device
        .create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w as u32,
                    height: h as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(data),
        )
        .create_view(&Default::default())
}

/// A 1 × 1 R32Float texture (bound when there is no relief).
pub(crate) fn dummy_r32(gpu: &GpuContext) -> wgpu::TextureView {
    r32_texture(gpu, "svs dummy r32", 1, 1, &[0.0])
}

impl TopoGpu {
    pub fn new(gpu: &GpuContext, topo: Arc<Topography>, georef: &Sw4Georef) -> TopoGpu {
        let nk = topo.layer_depth_m.len();
        let mut prof = topo.layer_depth_m.clone();
        prof.extend_from_slice(&topo.layer_weight);
        let profile = r32_texture(gpu, "svs layer profile", nk, 2, &prof);
        let [ni, nj, _] = topo.grid.shape;
        let mut step = 1u32;
        let mut level = 0usize;
        while ni.max(nj).saturating_sub(1).div_ceil(step as usize) > MAX_SEGMENTS as usize
            && level + 1 < topo.levels.len()
        {
            step *= 2;
            level += 1;
        }
        // WP-L1: only the level the mesh samples is uploaded (the level-0 grid alone is
        // 20 MB of R32 at production scale).
        let l = &topo.levels[level];
        let elevation = r32_texture(gpu, "svs elevation", l.shape[1], l.shape[0], &l.elevation_m);
        let bounds = displaced_bounds(&topo, &topo.grid);
        TopoGpu {
            light: Topography::light_world(georef),
            topo,
            elevation,
            profile,
            step,
            level,
            frame_step: AtomicU32::new(step),
            bounds,
        }
    }

    /// WP-TOPO2: the horizontal mesh step for a view (level-0 cells, a power of two ≥
    /// `step`): the coarsest whose cells still span at most [`MESH_PX_PER_CELL`] pixels at
    /// the nearest point of the displaced domain box, i.e. never finer than one vertex per
    /// two pixels where it matters. One step per frame for every face, so faces sharing an
    /// edge still share its vertices (no cracks). The nearest point of a box is one of its
    /// corners (view depth is linear); a box reaching the eye keeps `step`.
    pub fn step_for_view(&self, camera: &Camera, size: [u32; 2]) -> u32 {
        let h = f64::from(size[1].max(1));
        let px_km = match camera.projection {
            Projection::Orthographic { height_km } => height_km / h,
            Projection::Perspective { fov_y_deg } => {
                let m = camera.matrices(size);
                let (_, _, forward) = camera.basis();
                let ve = camera.exaggeration();
                let (lo, hi) = self.bounds;
                let mut w = f64::MAX;
                for c in 0..8 {
                    let p = DVec3::new(
                        if c & 1 == 0 { lo.x } else { hi.x },
                        if c & 2 == 0 { lo.y } else { hi.y },
                        (if c & 4 == 0 { lo.z } else { hi.z }) * ve,
                    );
                    w = w.min((p - m.eye_km).dot(forward));
                }
                if w <= 0.0 {
                    return self.step;
                }
                2.0 * w * (0.5 * fov_y_deg.to_radians()).tan() / h
            }
        };
        let g = &self.topo.grid;
        let cell_km = g.h_m[0].min(g.h_m[1]) / 1000.0;
        let mut s = self.step;
        // Double while the doubled cell still spans at most MESH_PX_PER_CELL pixels.
        while cell_km * f64::from(s * 2) <= MESH_PX_PER_CELL * px_km && s < 1 << 16 {
            s *= 2;
        }
        s
    }

    /// Sets the frame's mesh step ([`Self::step_for_view`]).
    pub fn set_frame_step(&self, camera: &Camera, size: [u32; 2]) {
        self.frame_step.store(self.step_for_view(camera, size), Ordering::Relaxed);
    }

    /// Cells of the mesh lattice along world component `c` over `len_km`.
    fn segments(&self, c: usize, len_km: f64) -> u32 {
        let g = &self.topo.grid;
        // World X ↔ j, Y ↔ i, Z ↔ k.
        let (h, step, cap) = match c {
            0 => (g.h_m[1], self.frame_step.load(Ordering::Relaxed), MAX_SEGMENTS),
            1 => (g.h_m[0], self.frame_step.load(Ordering::Relaxed), MAX_SEGMENTS),
            _ => (g.h_m[2], 1, MAX_VERTICAL_SEGMENTS),
        };
        let cells = len_km.abs() * 1000.0 / (h * f64::from(step));
        ((cells - 1e-6).ceil().max(1.0) as u32).min(cap)
    }

    /// Mesh uniforms of a quad: (segments, flags, lattice axes, lattice ends, fixed value).
    /// `axis` is the quad's normal axis (None: oblique); `shade` hill-shades it.
    pub fn mesh(&self, quad: &geom::Quad, axis: Option<Axis>, shade: f32) -> MeshParams {
        let comp = |v: DVec3| {
            let a = v.abs();
            if a.x >= a.y && a.x >= a.z {
                0
            } else if a.y >= a.z {
                1
            } else {
                2
            }
        };
        // WP-TOPO2: no hill shade on ground without relief (an all-flat elevation grid draws
        // exactly the unshaded colours, like a flat store).
        let [emin, emax] = self.topo.elevation_range_m();
        let shade_flag =
            if axis == Some(Axis::Z) && shade > 0.0 && emax - emin > 1e-3 { FLAG_SHADE } else { 0 };
        match axis {
            Some(_) => {
                let (cu, cv) = (comp(quad.edge_x), comp(quad.edge_y));
                let fixed = 3 - cu - cv;
                let a = quad.corner;
                let (bu, bv) = (quad.corner + quad.edge_x, quad.corner + quad.edge_y);
                let (nu, nv) =
                    (self.segments(cu, quad.edge_x[cu]), self.segments(cv, quad.edge_y[cv]));
                let mut flags = FLAG_ON | FLAG_LATTICE | shade_flag;
                if bu[cu] < a[cu] {
                    flags |= FLAG_FLIP_U;
                }
                if bv[cv] < a[cv] {
                    flags |= FLAG_FLIP_V;
                }
                MeshParams {
                    segments: [nu, nv],
                    flags,
                    axes: [cu as u32, cv as u32, fixed as u32, 0],
                    ab: [
                        a[cu].min(bu[cu]) as f32,
                        a[cu].max(bu[cu]) as f32,
                        a[cv].min(bv[cv]) as f32,
                        a[cv].max(bv[cv]) as f32,
                    ],
                    fixed: a[fixed] as f32,
                }
            }
            None => {
                let n = self
                    .segments(0, quad.edge_x.length())
                    .max(self.segments(0, quad.edge_y.length()))
                    .max(self.segments(2, quad.edge_x.z.abs().max(quad.edge_y.z.abs())));
                MeshParams {
                    segments: [n, n],
                    flags: FLAG_ON,
                    axes: [0; 4],
                    ab: [0.0; 4],
                    fixed: 0.0,
                }
            }
        }
    }

    /// The topo uniform rows: origin + mean elevation, spacing + nk, elevation level.
    pub fn rows(&self, shade: f32) -> [[f32; 4]; 4] {
        let t = &self.topo;
        let g = &t.grid;
        let l = &t.levels[self.level];
        [
            [
                g.origin_m[0] as f32,
                g.origin_m[1] as f32,
                g.origin_m[2] as f32,
                t.mean_elevation_m() as f32,
            ],
            [g.h_m[0] as f32, g.h_m[1] as f32, g.h_m[2] as f32, t.layer_depth_m.len() as f32],
            [l.factor as f32, l.shape[0] as f32, l.shape[1] as f32, 0.0],
            [self.light.x as f32, self.light.y as f32, self.light.z as f32, shade],
        ]
    }

    /// A polyline (world km, flat) subdivided on the mesh lattice and displaced.
    pub fn displace_segment(&self, a: DVec3, b: DVec3) -> Vec<DVec3> {
        let d = b - a;
        let n = [0, 1, 2].map(|c| if d[c].abs() > 1e-12 { self.segments(c, d[c]) } else { 1 });
        let n = n.into_iter().max().unwrap_or(1).max(1);
        (0..=n)
            .map(|i| {
                let p = if i == n { b } else { a + d * (f64::from(i) / f64::from(n)) };
                self.topo.displace_km_at(self.level, p)
            })
            .collect()
    }
}

/// Mesh uniforms of one draw.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MeshParams {
    pub segments: [u32; 2],
    pub flags: u32,
    pub axes: [u32; 4],
    pub ab: [f32; 4],
    pub fixed: f32,
}

/// The rupture's vertices lifted to the local free surface (see
/// [`Topography::source_lift_km`]).
pub(crate) fn lift_points(topo: &Topography, pts: &[[f32; 3]]) -> Vec<[f32; 3]> {
    pts.iter()
        .map(|p| {
            let q = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
            [p[0], p[1], (q.z + topo.source_lift_km(q)) as f32]
        })
        .collect()
}

/// The displaced node grid's world bounding box (km, true scale), for ray marching: the
/// cell box with the top raised by the highest ground and the bottom by the model.
pub fn displaced_bounds(topo: &Topography, grid: &NodeGrid) -> (DVec3, DVec3) {
    let (lo, hi) = geom::cell_box_km(grid);
    let [emin, emax] = topo.elevation_range_m();
    let mut zlo = f64::MAX;
    let mut zhi = f64::MIN;
    let nk = topo.layer_depth_m.len();
    for z in [lo.z, hi.z] {
        let fk = (-z * 1000.0 - grid.origin_m[2]) / grid.h_m[2];
        let kc = fk.clamp(0.0, (nk - 1) as f64);
        let (d, w) = topo.profile(kc);
        for e in [emin, emax] {
            let depth = d - (e - topo.mean_elevation_m()) * w;
            let zz = z - (depth - grid.origin_m[2] - kc * grid.h_m[2]) / 1000.0;
            zlo = zlo.min(zz);
            zhi = zhi.max(zz);
        }
    }
    let pad = 0.01;
    (DVec3::new(lo.x, lo.y, zlo - pad), DVec3::new(hi.x, hi.y, zhi + pad))
}
